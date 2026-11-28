"""Minimal cached T5 inference compatible with PyTorch Android Lite 1.13.1.

Implements the equations of the original T5 (Raffel et al., JMLR2020) and UER's
Chinese T5-small. Pretrained tensors retain their Hugging Face T5 names through
the explicit loader below. This module has no Transformers/runtime dependency.
Only non-gated ReLU T5 with tied input/output embeddings is supported.
"""
import math
from typing import List, Tuple
import torch
from torch import nn


class T5RmsNorm(nn.Module):
    def __init__(self, width, epsilon):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.epsilon = float(epsilon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(-1, keepdim=True)
        return self.weight * (x * torch.rsqrt(variance + self.epsilon))


class T5MobileAttention(nn.Module):
    def __init__(self, width, heads, key_width, buckets, max_distance, relative=False, bidirectional=True):
        super().__init__()
        self.heads, self.key_width = heads, key_width
        self.buckets, self.max_distance = buckets, max_distance
        self.bidirectional = bidirectional
        self.q = nn.Linear(width, heads * key_width, bias=False)
        self.k = nn.Linear(width, heads * key_width, bias=False)
        self.v = nn.Linear(width, heads * key_width, bias=False)
        self.o = nn.Linear(heads * key_width, width, bias=False)
        self.relative_attention_bias = nn.Embedding(buckets, heads) if relative else None

    def shape(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), x.size(1), self.heads, self.key_width).transpose(1, 2)

    def position_bias(self, query_length: int, key_length: int, query_offset: int, device: torch.device) -> torch.Tensor:
        query = torch.arange(query_offset, query_offset + query_length, device=device).unsqueeze(1)
        key = torch.arange(key_length, device=device).unsqueeze(0)
        relative = key - query
        bucket = torch.zeros_like(relative)
        buckets = self.buckets
        if self.bidirectional:
            buckets = buckets // 2
            bucket = bucket + relative.gt(0).to(torch.long) * buckets
            distance = relative.abs()
        else:
            distance = -torch.minimum(relative, torch.zeros_like(relative))
        exact = buckets // 2
        large = exact + (torch.log(distance.float().clamp(min=1) / exact) /
                         math.log(self.max_distance / exact) * (buckets - exact)).to(torch.long)
        large = torch.minimum(large, torch.full_like(large, buckets-1))
        bucket = bucket + torch.where(distance < exact, distance, large)
        if self.relative_attention_bias is None:
            raise RuntimeError("Relative bias only exists in the first T5 block")
        return self.relative_attention_bias(bucket).permute(2, 0, 1).unsqueeze(0)

    def attend(self, query_hidden: torch.Tensor, key: torch.Tensor, value: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        query = self.shape(self.q(query_hidden))
        scores = torch.matmul(query, key.transpose(-1, -2)) + bias
        probabilities = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
        output = torch.matmul(probabilities, value).transpose(1, 2).contiguous()
        return self.o(output.view(output.size(0), output.size(1), self.heads * self.key_width))


class T5MobileBlock(nn.Module):
    def __init__(self, config, first=False, decoder=False):
        super().__init__()
        width, heads, key_width = config["d_model"], config["num_heads"], config["d_kv"]
        args = (width, heads, key_width, config["relative_attention_num_buckets"], config.get("relative_attention_max_distance", 128))
        self.self_attention = T5MobileAttention(*args, relative=first, bidirectional=not decoder)
        self.cross_attention = T5MobileAttention(*args) if decoder else None
        self.self_norm = T5RmsNorm(width, config["layer_norm_epsilon"])
        self.cross_norm = T5RmsNorm(width, config["layer_norm_epsilon"]) if decoder else None
        self.ff_norm = T5RmsNorm(width, config["layer_norm_epsilon"])
        self.wi = nn.Linear(width, config["d_ff"], bias=False)
        self.wo = nn.Linear(config["d_ff"], width, bias=False)

    def feed_forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + self.wo(torch.relu(self.wi(self.ff_norm(hidden))))

    def encoder_forward(self, hidden: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        normalized = self.self_norm(hidden)
        key = self.self_attention.shape(self.self_attention.k(normalized))
        value = self.self_attention.shape(self.self_attention.v(normalized))
        hidden = hidden + self.self_attention.attend(normalized, key, value, bias)
        return self.feed_forward(hidden)

    def cross_keys(self, memory: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.cross_attention is None:
            raise RuntimeError("Encoder block has no cross attention")
        return (self.cross_attention.shape(self.cross_attention.k(memory)),
                self.cross_attention.shape(self.cross_attention.v(memory)))

    def decoder_forward(self, hidden: torch.Tensor, bias: torch.Tensor, cross_bias: torch.Tensor,
                        old_key: torch.Tensor, old_value: torch.Tensor,
                        cross_key: torch.Tensor, cross_value: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        normalized = self.self_norm(hidden)
        key = torch.cat([old_key, self.self_attention.shape(self.self_attention.k(normalized))], dim=2)
        value = torch.cat([old_value, self.self_attention.shape(self.self_attention.v(normalized))], dim=2)
        hidden = hidden + self.self_attention.attend(normalized, key, value, bias)
        if self.cross_attention is None or self.cross_norm is None:
            raise RuntimeError("Decoder block needs cross attention")
        hidden = hidden + self.cross_attention.attend(self.cross_norm(hidden), cross_key, cross_value, cross_bias)
        return self.feed_forward(hidden), key, value


class T5MobileStack(nn.Module):
    def __init__(self, config, decoder=False):
        super().__init__()
        layers = config.get("num_decoder_layers", config["num_layers"]) if decoder else config["num_layers"]
        self.layers = nn.ModuleList([T5MobileBlock(config, first=i == 0, decoder=decoder) for i in range(layers)])
        self.final_norm = T5RmsNorm(config["d_model"], config["layer_norm_epsilon"])


class MobileChineseT5(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.get("feed_forward_proj", "relu") == "relu"
        assert config.get("tie_word_embeddings", True)
        self.shared = nn.Embedding(config["vocab_size"], config["d_model"])
        self.encoder = T5MobileStack(config)
        self.decoder = T5MobileStack(config, decoder=True)
        self.lm_head = nn.Linear(config["d_model"], config["vocab_size"], bias=False)
        self.lm_head.weight = self.shared.weight
        self.output_scale = float(config["d_model"] ** -0.5)
        self.start_id = int(config.get("decoder_start_token_id", 101))
        self.eos_id = int(config.get("eos_token_id", 102))
        self.max_target_tokens = int(config.get("max_target_tokens", 96))
        self.beam_width = int(config.get("beam_width", 1))
        self.heads, self.key_width = config["num_heads"], config["d_kv"]
        self.register_buffer("suppressed_ids", torch.tensor(config.get("suppressed_token_ids", [0,100,101,103]), dtype=torch.long))

    @torch.jit.ignore
    def load_hf_state(self, state):
        with torch.no_grad():
            self.shared.weight.copy_(state["shared.weight"])
            for side, stack in [("encoder", self.encoder), ("decoder", self.decoder)]:
                for i, layer in enumerate(stack.layers):
                    prefix = f"{side}.block.{i}.layer."
                    layer.self_norm.weight.copy_(state[prefix + "0.layer_norm.weight"])
                    for name in ["q", "k", "v", "o"]:
                        getattr(layer.self_attention, name).weight.copy_(state[prefix + "0.SelfAttention." + name + ".weight"])
                    if i == 0:
                        layer.self_attention.relative_attention_bias.weight.copy_(state[prefix + "0.SelfAttention.relative_attention_bias.weight"])
                    ff_index = "1." if side == "encoder" else "2."
                    layer.ff_norm.weight.copy_(state[prefix + ff_index + "layer_norm.weight"])
                    layer.wi.weight.copy_(state[prefix + ff_index + "DenseReluDense.wi.weight"])
                    layer.wo.weight.copy_(state[prefix + ff_index + "DenseReluDense.wo.weight"])
                    if side == "decoder":
                        layer.cross_norm.weight.copy_(state[prefix + "1.layer_norm.weight"])
                        for name in ["q", "k", "v", "o"]:
                            getattr(layer.cross_attention, name).weight.copy_(state[prefix + "1.EncDecAttention." + name + ".weight"])
                stack.final_norm.weight.copy_(state[f"{side}.final_layer_norm.weight"])

    @torch.jit.export
    def encode(self, source: torch.Tensor) -> torch.Tensor:
        hidden = self.shared(source)
        bias = self.encoder.layers[0].self_attention.position_bias(source.size(1), source.size(1), 0, source.device)
        bias = bias + source.eq(0).unsqueeze(1).unsqueeze(1).to(hidden.dtype) * -10000.0
        for layer in self.encoder.layers:
            hidden = layer.encoder_forward(hidden, bias)
        return self.encoder.final_norm(hidden)

    def initialize_cache(self, memory: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        keys = torch.jit.annotate(List[torch.Tensor], [])
        values = torch.jit.annotate(List[torch.Tensor], [])
        cross_keys = torch.jit.annotate(List[torch.Tensor], [])
        cross_values = torch.jit.annotate(List[torch.Tensor], [])
        for layer in self.decoder.layers:
            keys.append(memory.new_zeros((memory.size(0), self.heads, 0, self.key_width)))
            values.append(memory.new_zeros((memory.size(0), self.heads, 0, self.key_width)))
            cross_key, cross_value = layer.cross_keys(memory)
            cross_keys.append(cross_key); cross_values.append(cross_value)
        return keys, values, cross_keys, cross_values

    def step(self, token: torch.Tensor, source_mask: torch.Tensor, keys: List[torch.Tensor], values: List[torch.Tensor],
             cross_keys: List[torch.Tensor], cross_values: List[torch.Tensor], position: int) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        hidden = self.shared(token.unsqueeze(1))
        bias = self.decoder.layers[0].self_attention.position_bias(1, position + 1, position, token.device)
        cross_bias = (~source_mask).unsqueeze(1).unsqueeze(1).to(hidden.dtype) * -10000.0
        new_keys = torch.jit.annotate(List[torch.Tensor], [])
        new_values = torch.jit.annotate(List[torch.Tensor], [])
        for index, layer in enumerate(self.decoder.layers):
            hidden, key, value = layer.decoder_forward(hidden, bias, cross_bias, keys[index], values[index], cross_keys[index], cross_values[index])
            new_keys.append(key); new_values.append(value)
        hidden = self.decoder.final_norm(hidden) * self.output_scale
        return self.lm_head(hidden).squeeze(1), new_keys, new_values

    @torch.jit.export
    def forward_logits(self, source: torch.Tensor, decoder_ids: torch.Tensor) -> torch.Tensor:
        memory = self.encode(source)
        keys, values, cross_keys, cross_values = self.initialize_cache(memory)
        outputs = torch.jit.annotate(List[torch.Tensor], [])
        for index in range(decoder_ids.size(1)):
            logits, keys, values = self.step(decoder_ids[:,index], source.ne(0), keys, values, cross_keys, cross_values, index)
            outputs.append(logits)
        return torch.stack(outputs, dim=1)

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        if self.beam_width > 1:
            return self.generate_beam(source)
        memory = self.encode(source)
        keys, values, cross_keys, cross_values = self.initialize_cache(memory)
        previous = torch.full((source.size(0),), self.start_id, dtype=torch.long, device=source.device)
        finished = torch.zeros(source.size(0), dtype=torch.bool, device=source.device)
        outputs = torch.jit.annotate(List[torch.Tensor], [])
        for index in range(self.max_target_tokens):
            logits, keys, values = self.step(previous, source.ne(0), keys, values, cross_keys, cross_values, index)
            logits = logits.index_fill(1, self.suppressed_ids, -10000.0)
            token = logits.argmax(-1)
            token = torch.where(finished, torch.full_like(token, self.eos_id), token)
            outputs.append(token)
            finished = finished | token.eq(self.eos_id)
            previous = token
            if bool(torch.all(finished)):
                break
        return torch.stack(outputs, dim=1)

    @torch.jit.export
    def generate_beam(self, source: torch.Tensor) -> torch.Tensor:
        width = self.beam_width
        assert source.size(0) == 1 and 2 <= width <= 8
        memory = self.encode(source).expand(width, -1, -1)
        source_mask = source.ne(0).expand(width, -1)
        keys, values, cross_keys, cross_values = self.initialize_cache(memory)
        previous = torch.full((width,), self.start_id, dtype=torch.long, device=source.device)
        scores = torch.full((width,), -10000., dtype=memory.dtype, device=source.device)
        scores[0] = 0.
        finished = torch.zeros(width, dtype=torch.bool, device=source.device)
        lengths = torch.zeros(width, dtype=torch.long, device=source.device)
        sequences = torch.zeros((width, 0), dtype=torch.long, device=source.device)
        for position in range(self.max_target_tokens):
            logits, keys, values = self.step(previous, source_mask, keys, values, cross_keys, cross_values, position)
            logits = logits.index_fill(1, self.suppressed_ids, -10000.)
            log_probs = torch.log_softmax(logits, dim=-1)
            log_probs = torch.where(finished.unsqueeze(1), torch.full_like(log_probs, -10000.), log_probs)
            log_probs[:, self.eos_id] = torch.where(finished, torch.zeros_like(scores), log_probs[:, self.eos_id])
            scores, flat = torch.topk((scores.unsqueeze(1) + log_probs).reshape(-1), width)
            parents = torch.div(flat, logits.size(1), rounding_mode="floor")
            previous = flat.remainder(logits.size(1))
            reordered_keys = torch.jit.annotate(List[torch.Tensor], [])
            reordered_values = torch.jit.annotate(List[torch.Tensor], [])
            for key in keys:
                reordered_keys.append(key.index_select(0, parents))
            for value in values:
                reordered_values.append(value.index_select(0, parents))
            keys, values = reordered_keys, reordered_values
            old_finished = finished.index_select(0, parents)
            lengths = torch.where(old_finished, lengths.index_select(0, parents), torch.full_like(lengths, position+1))
            finished = old_finished | previous.eq(self.eos_id)
            sequences = torch.cat([sequences.index_select(0, parents), previous.unsqueeze(1)], dim=1)
            if bool(torch.all(finished)):
                break
        ranked = scores / ((5. + lengths.to(scores.dtype))/6.).pow(.6)
        if bool(torch.any(finished)):
            ranked = ranked.masked_fill(~finished, -10000.)
        best = int(ranked.argmax())
        return sequences[best:best+1, :int(lengths[best])]
