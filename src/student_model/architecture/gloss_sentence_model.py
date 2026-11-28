"""Compact, scriptable gloss-to-Chinese attention model and its training-only vocabularies."""
from collections import Counter
from typing import Dict, List, Tuple

import torch
from torch import nn


class SentenceVocabulary:
    SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]

    def __init__(self, tokens, source_characters=False):
        self.tokens = self.SPECIALS + [t for t in dict.fromkeys(tokens) if t not in self.SPECIALS]
        self.indices = {token: index for index, token in enumerate(self.tokens)}
        self.source_characters = source_characters

    def encode_gloss(self, text, max_tokens=None):
        max_tokens = max_tokens or (128 if self.source_characters else 64)
        pieces = text.split()
        if self.source_characters:
            pieces = [c for i, word in enumerate(pieces) for c in (["<sep>"] if i else []) + list(word)]
        return [self.indices.get(t, 3) for t in pieces[:max_tokens - 1]] + [2]

    def encode_text(self, text, max_tokens=64):
        return [1] + [self.indices.get(c, 3) for c in text[:max_tokens - 2]] + [2]

    def decode_characters(self, ids):
        result = []
        for index in ids:
            index = int(index)
            if index == 2:
                break
            if 4 <= index < len(self.tokens):
                result.append(self.tokens[index])
        return "".join(result)


def prepare_sentence_pairs(annotations, source_characters=False):
    train = [m for m in annotations.values() if m["split"] == "train"]
    source_counts = Counter(t for m in train for t in m["gloss"].split())
    target_counts = Counter(c for m in train for c in "".join(m["char"].split()))
    source = SentenceVocabulary([t for t, _ in source_counts.most_common()])
    target = SentenceVocabulary([t for t, _ in target_counts.most_common()])
    if source_characters:
        characters = Counter(target_counts)
        characters.update(c for m in train for word in m["gloss"].split() for c in word)
        shared = ["<sep>"] + [c for c, _ in characters.most_common()]
        source = SentenceVocabulary(shared, source_characters=True)
        target = SentenceVocabulary(shared)
    pairs = {"train": [], "dev": [], "test": []}
    for sample_id in sorted(annotations):
        m = annotations[sample_id]
        text = "".join(m["char"].split())
        pairs[m["split"]].append({
            "sample_id": sample_id, "gloss": " ".join(m["gloss"].split()), "text": text,
            "source_ids": source.encode_gloss(m["gloss"]), "target_ids": target.encode_text(text),
        })
    return source, target, pairs


class GlossSentenceModel(nn.Module):
    def __init__(self, source_vocab_size: int, target_vocab_size: int,
                 embedding_dim: int = 192, hidden_dim: int = 256, dropout: float = 0.15,
                 copy_attention: bool = False):
        super().__init__()
        dropout = float(dropout)
        self.source_embedding = nn.Embedding(source_vocab_size, embedding_dim, padding_idx=0)
        self.target_embedding = nn.Embedding(target_vocab_size, embedding_dim, padding_idx=0)
        self.copy_attention = copy_attention
        self.mobile_compatible = False
        if copy_attention:
            assert source_vocab_size == target_vocab_size
            self.source_embedding.weight = self.target_embedding.weight
        self.encoder = nn.GRU(embedding_dim, hidden_dim, num_layers=2, batch_first=True,
                              bidirectional=True, dropout=dropout)
        self.initial_state = nn.Linear(hidden_dim * 2, hidden_dim)
        self.memory_keys = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.energy = nn.Linear(hidden_dim, 1, bias=False)
        self.decoder = nn.GRUCell(embedding_dim + hidden_dim * 2, hidden_dim)
        self.output_mixing = nn.Linear(hidden_dim * 3, embedding_dim)
        self.output = nn.Linear(embedding_dim, target_vocab_size)
        self.output.weight = self.target_embedding.weight
        self.copy_gate = nn.Linear(hidden_dim * 3 + embedding_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def encode(self, source: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = source.ne(0)
        lengths = mask.sum(1).clamp(min=1)
        embedded = self.dropout(self.source_embedding(source))
        if self.mobile_compatible:
            # Android runs one unpadded utterance. Avoid PackedSequence operators in Lite.
            memory, _ = self.encoder(embedded)
        else:
            packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
            encoded, _ = self.encoder(packed)
            memory, _ = nn.utils.rnn.pad_packed_sequence(encoded, batch_first=True, total_length=source.size(1))
        memory = self.dropout(memory)
        mean = (memory * mask.unsqueeze(-1)).sum(1) / lengths.unsqueeze(-1).to(memory.dtype)
        hidden = torch.tanh(self.initial_state(mean))
        return memory, self.memory_keys(memory), mask, hidden

    def step(self, previous: torch.Tensor, hidden: torch.Tensor, memory: torch.Tensor,
             keys: torch.Tensor, mask: torch.Tensor, source: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.energy(torch.tanh(keys + self.query(hidden).unsqueeze(1))).squeeze(-1)
        attention_mask = mask & source.ne(4) if self.copy_attention else mask
        scores = scores.masked_fill(~attention_mask, -10000.0)
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), memory).squeeze(1)
        embedded = self.dropout(self.target_embedding(previous))
        hidden = self.decoder(torch.cat([embedded, context], dim=-1), hidden)
        mixed = self.dropout(torch.tanh(self.output_mixing(torch.cat([hidden, context], dim=-1))))
        logits = self.output(mixed)
        if self.copy_attention:
            generation = torch.softmax(logits, dim=-1)
            copying = torch.zeros_like(generation).scatter_add(1, source, weights)
            gate = torch.sigmoid(self.copy_gate(torch.cat([hidden, context, embedded], dim=-1)))
            logits = (gate * generation + (1.0 - gate) * copying).clamp(min=1e-8).log()
        return logits, hidden

    def forward(self, source: torch.Tensor, previous_tokens: torch.Tensor) -> torch.Tensor:
        memory, keys, mask, hidden = self.encode(source)
        outputs = torch.jit.annotate(List[torch.Tensor], [])
        for index in range(previous_tokens.size(1)):
            logits, hidden = self.step(previous_tokens[:, index], hidden, memory, keys, mask, source)
            outputs.append(logits)
        return torch.stack(outputs, dim=1)

    @torch.jit.export
    def generate(self, source: torch.Tensor, max_length: int = 64) -> torch.Tensor:
        memory, keys, mask, hidden = self.encode(source)
        previous = torch.ones(source.size(0), dtype=torch.long, device=source.device)
        finished = torch.zeros(source.size(0), dtype=torch.bool, device=source.device)
        outputs = torch.jit.annotate(List[torch.Tensor], [])
        for _ in range(max_length):
            logits, hidden = self.step(previous, hidden, memory, keys, mask, source)
            logits[:, 0] = -10000.0
            logits[:, 1] = -10000.0
            logits[:, 3] = -10000.0
            if self.copy_attention:
                logits[:, 4] = -10000.0
            next_token = logits.argmax(-1)
            next_token = torch.where(finished, torch.zeros_like(next_token), next_token)
            outputs.append(next_token)
            finished = finished | next_token.eq(2)
            previous = next_token
            if bool(torch.all(finished)):
                break
        return torch.stack(outputs, dim=1)

    @torch.jit.export
    def generate_beam(self, source: torch.Tensor, max_length: int = 64, beam_width: int = 4) -> torch.Tensor:
        if beam_width == 1:
            return self.generate(source, max_length)
        assert source.size(0) == 1 and 2 <= beam_width <= 8
        memory, keys, mask, hidden = self.encode(source)
        memory = memory.expand(beam_width, -1, -1)
        keys = keys.expand(beam_width, -1, -1)
        mask = mask.expand(beam_width, -1)
        source = source.expand(beam_width, -1)
        hidden = hidden.expand(beam_width, -1).contiguous()
        previous = torch.ones(beam_width, dtype=torch.long, device=source.device)
        scores = torch.full((beam_width,), -10000.0, dtype=memory.dtype, device=source.device)
        scores[0] = 0.0
        finished = torch.zeros(beam_width, dtype=torch.bool, device=source.device)
        lengths = torch.zeros(beam_width, dtype=torch.long, device=source.device)
        sequences = torch.zeros((beam_width, 0), dtype=torch.long, device=source.device)
        for index in range(max_length):
            logits, hidden = self.step(previous, hidden, memory, keys, mask, source)
            logits[:, 0] = -10000.0
            logits[:, 1] = -10000.0
            logits[:, 3] = -10000.0
            if self.copy_attention:
                logits[:, 4] = -10000.0
            log_probs = torch.log_softmax(logits, dim=-1)
            log_probs = torch.where(finished.unsqueeze(1), torch.full_like(log_probs, -10000.0), log_probs)
            log_probs[:, 2] = torch.where(finished, torch.zeros_like(scores), log_probs[:, 2])
            candidates = scores.unsqueeze(1) + log_probs
            scores, flat = torch.topk(candidates.reshape(-1), beam_width)
            parents = torch.div(flat, logits.size(1), rounding_mode="floor")
            previous = flat.remainder(logits.size(1))
            hidden = hidden.index_select(0, parents)
            old_finished = finished.index_select(0, parents)
            lengths = torch.where(old_finished, lengths.index_select(0, parents), torch.full_like(lengths, index + 1))
            finished = old_finished | previous.eq(2)
            sequences = torch.cat([sequences.index_select(0, parents), previous.unsqueeze(1)], dim=1)
            if bool(torch.all(finished)):
                break
        ranked = scores / ((5.0 + lengths.to(scores.dtype)) / 6.0).pow(0.6)
        if bool(torch.any(finished)):
            ranked = ranked.masked_fill(~finished, -10000.0)
        best = int(ranked.argmax())
        return sequences[best:best + 1, :int(lengths[best])]


class ScriptedSentenceGenerator(nn.Module):
    """A single bounded forward call for the Android Lite interpreter."""
    def __init__(self, model: GlossSentenceModel, max_length: int = 64, beam_width: int = 1):
        super().__init__()
        self.model = model
        self.max_length = max_length
        self.beam_width = beam_width

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        return self.model.generate_beam(source, self.max_length, self.beam_width)
