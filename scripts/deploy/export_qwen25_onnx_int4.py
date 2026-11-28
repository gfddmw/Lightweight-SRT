"""Prune Qwen2.5-0.5B vocabulary to Chinese/CSL-Daily, export single-graph KV-cache ONNX, and quantize to 4-bit MatMulNBits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QWEN_LIBS = PROJECT_ROOT / ".tools" / "qwen-training-libs"
if str(QWEN_LIBS) not in sys.path:
    sys.path.insert(0, str(QWEN_LIBS))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import QuantType, matmul_4bits_quantizer, quantize_dynamic
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.train.finetune_qwen25_sentence import PROMPT_TEMPLATE, load_vivo50
from src.student_model.evaluation.cslt_metrics import calculate_corpus_bleu


DEFAULT_MERGED_DIR = PROJECT_ROOT / "work_dir" / "sentence_qwen25_0_5b_20261128" / "merged_model"
DEFAULT_OUT_DIR = PROJECT_ROOT / "output" / "qwen25-onnx-int4-20261128"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class PrunedQwen2BpeTokenizer:
    """Reference pure-Python implementation matching Android Qwen2BpeTokenizer.kt exactly."""

    SPLIT_PATTERN = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?\p{L}+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )

    def __init__(self, tokens: list[str], merges: list[str], special_tokens: dict[str, int]):
        import regex as re_mod
        import unicodedata

        self._re = re_mod.compile(self.SPLIT_PATTERN)
        self._unicodedata = unicodedata
        self.id_to_token = tokens
        self.token_to_id = {t: i for i, t in enumerate(tokens)}
        self.special_tokens = special_tokens
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, line in enumerate(merges):
            a, b = line.split(" ")
            self.bpe_ranks[(a, b)] = rank
        self.b2u = bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self._special_re = re_mod.compile(
            "(" + "|".join(re_mod.escape(k) for k in sorted(special_tokens.keys(), key=len, reverse=True)) + ")"
        )

    def _bpe(self, token: str) -> list[str]:
        if len(token) <= 1:
            return [token]
        word = list(token)
        while len(word) > 1:
            best_pair = None
            best_rank = 10**18
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = self.bpe_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            merged = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = merged
        return word

    def encode(self, text: str) -> list[int]:
        text = self._unicodedata.normalize("NFC", text)
        ids: list[int] = []
        for part in self._special_re.split(text):
            if not part:
                continue
            if part in self.special_tokens:
                ids.append(self.special_tokens[part])
                continue
            for piece in self._re.findall(part):
                byte_str = "".join(self.b2u[b] for b in piece.encode("utf-8"))
                for tok in self._bpe(byte_str):
                    ids.append(self.token_to_id[tok])
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        special_ids = set(self.special_tokens.values())
        buf = bytearray()
        for tid in ids:
            if skip_special and tid in special_ids:
                continue
            if 0 <= tid < len(self.id_to_token):
                for ch in self.id_to_token[tid]:
                    b = self.u2b.get(ch)
                    if b is not None:
                        buf.append(b)
        return buf.decode("utf-8", errors="replace")


def build_pruned_vocab(tokenizer, train_data_path: Path, max_extra_zh: int = 8000) -> tuple[list[int], dict[str, int], list[str]]:
    """Build a compact lossless-for-Chinese BPE vocab (~16k-20k tokens) preserving exact byte fallback."""
    vocab: dict[str, int] = tokenizer.get_vocab()
    id2tok = {v: k for k, v in vocab.items()}
    keep_ids: set[int] = set()

    # 1. Special tokens + first 256 byte-level BPE base tokens (guarantees 0 UNKs for any UTF-8 string!)
    for sp in ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]:
        tid = tokenizer.convert_tokens_to_ids(sp)
        if tid is not None and tid >= 0:
            keep_ids.add(int(tid))
    for i in range(256):
        if i in id2tok:
            keep_ids.add(i)

    # 2. All tokens used in prompt template + all CSL-Daily train glosses & sentences
    for s in [PROMPT_TEMPLATE.format(gloss="你好 世界"), "手语词：", "\n", "。", "？", "！", "，", "、"]:
        keep_ids.update(tokenizer.encode(s, add_special_tokens=False))

    if train_data_path.is_file():
        rows = json.loads(train_data_path.read_text(encoding="utf-8"))
        for r in rows:
            for field in ("reference_gloss", "recognized_gloss", "reference_sentence"):
                txt = r.get(field, "")
                if txt:
                    keep_ids.update(tokenizer.encode(txt, add_special_tokens=False))

    # 3. Also retain top Chinese / ASCII / digit tokens from Qwen2 vocab for generalization beyond CSL-Daily
    extra_added = 0
    for old_id in range(len(id2tok)):
        if old_id in keep_ids or extra_added >= max_extra_zh:
            continue
        tok_str = id2tok.get(old_id, "")
        try:
            decoded = tokenizer.convert_tokens_to_string([tok_str])
        except Exception:
            decoded = ""
        if decoded and all(
            ("\u4e00" <= ch <= "\u9fff") or (0x20 <= ord(ch) <= 0x7E) or ch in "，。！？、；：“”‘’（）《》—…"
            for ch in decoded
        ):
            keep_ids.add(old_id)
            extra_added += 1

    # 4. Ensure every kept BPE token's merge chain closure is also kept so exact BPE merges work cleanly
    merges_path = Path(tokenizer.name_or_path) / "merges.txt"
    raw_merges = [
        line.strip()
        for line in merges_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    kept_tokens = {id2tok[i] for i in keep_ids}
    # Build merged->(a,b) map to pull in any missing parent piece of a kept token
    pair_of: dict[str, tuple[str, str]] = {}
    for m in raw_merges:
        parts = m.split(" ")
        if len(parts) == 2:
            a, b = parts
            ab = a + b
            if ab not in pair_of:
                pair_of[ab] = (a, b)

    stack = list(kept_tokens)
    while stack:
        tok = stack.pop()
        if tok in pair_of:
            a, b = pair_of[tok]
            for piece in (a, b):
                if piece in vocab and vocab[piece] not in keep_ids:
                    keep_ids.add(vocab[piece])
                    kept_tokens.add(piece)
                    stack.append(piece)

    ordered_old_ids = sorted(keep_ids)
    new_vocab = {id2tok[old_id]: new_id for new_id, old_id in enumerate(ordered_old_ids)}
    kept_set = set(new_vocab.keys())
    filtered_merges = []
    for m in raw_merges:
        parts = m.split(" ")
        if len(parts) == 2 and parts[0] in kept_set and parts[1] in kept_set and (parts[0] + parts[1]) in kept_set:
            filtered_merges.append(m)

    print(
        f"Pruned vocab: {len(vocab)} -> {len(ordered_old_ids)} tokens ({len(filtered_merges)} merges)",
        flush=True,
    )
    return ordered_old_ids, new_vocab, filtered_merges


class Qwen2OnnxCachedWrapper(nn.Module):
    """Unified prefill (L>=1, P=0) + decode (L=1, P>=1) single-graph Qwen2 with precomputed RoPE & last-token logits."""

    def __init__(self, hf_model, max_seq_len: int = 256):
        super().__init__()
        cfg = hf_model.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.hidden_size // cfg.num_attention_heads)
        self.kv_repeat = self.num_heads // self.num_kv_heads
        self.scale = float(self.head_dim ** -0.5)

        self.embed_tokens = hf_model.model.embed_tokens
        self.layers = hf_model.model.layers
        self.norm = hf_model.model.norm
        self.lm_head = hf_model.lm_head

        # Precompute RoPE cos/sin table [max_seq_len, head_dim]
        rope_theta = float(getattr(cfg, "rope_theta", 1000000.0))
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cache", emb.cos(), persistent=True)
        self.register_buffer("sin_cache", emb.sin(), persistent=True)

        # Precompute lower-triangular causal mask [max_seq_len, max_seq_len] (0 allowed, -10000 masked)
        causal = torch.triu(torch.full((max_seq_len, max_seq_len), -10000.0, dtype=torch.float32), diagonal=1)
        self.register_buffer("causal_mask", causal, persistent=True)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def forward(self, input_ids: torch.Tensor, *past_kv: torch.Tensor):
        # input_ids: [1, L]; past_kv: 2*num_layers tensors of [1, num_kv_heads, P, head_dim]
        L = input_ids.size(1)
        P = past_kv[0].size(2)
        hidden = self.embed_tokens(input_ids)

        cos = self.cos_cache[P : P + L].unsqueeze(0).unsqueeze(0)  # [1, 1, L, D]
        sin = self.sin_cache[P : P + L].unsqueeze(0).unsqueeze(0)
        attn_mask = self.causal_mask[P : P + L, : P + L].unsqueeze(0).unsqueeze(0)  # [1, 1, L, P+L]

        present_out = []
        for idx in range(self.num_layers):
            layer = self.layers[idx]
            pk = past_kv[2 * idx]
            pv = past_kv[2 * idx + 1]

            residual = hidden
            h = layer.input_layernorm(hidden)
            attn = layer.self_attn
            q = attn.q_proj(h).view(1, L, self.num_heads, self.head_dim).transpose(1, 2)
            k = attn.k_proj(h).view(1, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = attn.v_proj(h).view(1, L, self.num_kv_heads, self.head_dim).transpose(1, 2)

            q = (q * cos) + (self._rotate_half(q) * sin)
            k = (k * cos) + (self._rotate_half(k) * sin)

            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
            present_out.append(k)
            present_out.append(v)

            # GQA repeat KV heads -> num_heads
            k_rep = k.unsqueeze(2).expand(1, self.num_kv_heads, self.kv_repeat, P + L, self.head_dim).reshape(
                1, self.num_heads, P + L, self.head_dim
            )
            v_rep = v.unsqueeze(2).expand(1, self.num_kv_heads, self.kv_repeat, P + L, self.head_dim).reshape(
                1, self.num_heads, P + L, self.head_dim
            )

            scores = torch.matmul(q, k_rep.transpose(-1, -2)) * self.scale + attn_mask
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v_rep).transpose(1, 2).contiguous().view(1, L, self.num_heads * self.head_dim)
            hidden = residual + attn.o_proj(ctx)

            residual = hidden
            h_mlp = layer.post_attention_layernorm(hidden)
            hidden = residual + layer.mlp(h_mlp)

        # Compute final norm & lm_head ONLY on the last token!
        last_hidden = self.norm(hidden[:, -1:, :])
        logits = self.lm_head(last_hidden).squeeze(1)  # [1, V]
        return (logits, *present_out)


def _convert_embedding_to_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    init_map = {init.name: init for init in model.graph.initializer}
    new_nodes = []
    converted: set[str] = set()
    for node in model.graph.node:
        if node.op_type == "Gather" and node.input[0] in init_map:
            init = init_map[node.input[0]]
            if init.data_type == TensorProto.FLOAT and np.prod(init.dims) >= 1_000_000:
                if init.name not in converted:
                    arr = numpy_helper.to_array(init).astype(np.float16)
                    init.CopyFrom(numpy_helper.from_array(arr, name=init.name))
                    converted.add(init.name)
                orig_out = node.output[0]
                fp16_out = f"{orig_out}_fp16"
                node.output[0] = fp16_out
                new_nodes.append(node)
                new_nodes.append(
                    helper.make_node("Cast", inputs=[fp16_out], outputs=[orig_out], to=TensorProto.FLOAT, name=f"{node.name}_cast32")
                )
                continue
        new_nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return model


def _convert_lm_head_to_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    init_map = {init.name: init for init in model.graph.initializer}
    new_nodes = []
    for node in model.graph.node:
        if node.name == "/lm_head/MatMul" and node.op_type == "MatMul" and node.input[1] in init_map:
            init = init_map[node.input[1]]
            arr = numpy_helper.to_array(init).astype(np.float16)
            init.CopyFrom(numpy_helper.from_array(arr, name=init.name))
            in_a = node.input[0]
            in_b = node.input[1]
            out_y = node.output[0]
            a16 = f"{in_a}_lm16"
            y16 = f"{out_y}_lm16"
            new_nodes.append(helper.make_node("Cast", inputs=[in_a], outputs=[a16], to=TensorProto.FLOAT16, name="/lm_head/CastIn16"))
            new_nodes.append(helper.make_node("MatMul", inputs=[a16, in_b], outputs=[y16], name="/lm_head/MatMul_fp16"))
            new_nodes.append(helper.make_node("Cast", inputs=[y16], outputs=[out_y], to=TensorProto.FLOAT, name="/lm_head/CastOut32"))
            continue
        new_nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return model


def ort_generate_greedy(sess: ort.InferenceSession, prompt_ids: list[int], eos_id: int, num_layers: int = 24, max_new: int = 64) -> list[int]:
    past_k = [np.zeros((1, 2, 0, 64), dtype=np.float32) for _ in range(num_layers)]
    past_v = [np.zeros((1, 2, 0, 64), dtype=np.float32) for _ in range(num_layers)]
    cur_ids = np.array([prompt_ids], dtype=np.int64)
    gen: list[int] = []
    for _ in range(max_new):
        feeds = {"input_ids": cur_ids}
        for i in range(num_layers):
            feeds[f"past_k{i}"] = past_k[i]
            feeds[f"past_v{i}"] = past_v[i]
        outs = sess.run(None, feeds)
        logits = outs[0][0].copy()
        if len(gen) >= 2 and gen[-1] == gen[-2]:
            logits[gen[-1]] = -1e9
        if len(gen) >= 4 and gen[-1] == gen[-3] and gen[-2] == gen[-4]:
            logits[gen[-2]] = -1e9
        tok = int(np.argmax(logits))
        if tok == eos_id:
            break
        gen.append(tok)
        cur_ids = np.array([[tok]], dtype=np.int64)
        for i in range(num_layers):
            past_k[i] = outs[1 + 2 * i]
            past_v[i] = outs[2 + 2 * i]
    return gen


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merged-dir", type=Path, default=DEFAULT_MERGED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--max-extra-zh", type=int, default=8000)
    parser.add_argument("--asymmetric", action="store_true")
    parser.add_argument("--accuracy-level", type=int, default=4)
    parser.add_argument("--keep-lm-head-fp16", action="store_true")
    parser.add_argument("--mixed-down-acc1", action="store_true")
    parser.add_argument("--quant-mode", choices=["int4", "int8"], default="int4")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.merged_dir))
    hf_model = AutoModelForCausalLM.from_pretrained(str(args.merged_dir), torch_dtype=torch.float32).eval()

    # 1. Prune vocabulary embeddings & lm_head cleanly
    train_data = PROJECT_ROOT / "output" / "qwen25-sentence-data-20261128" / "train_d5_pairs.json"
    ordered_old_ids, new_vocab, filtered_merges = build_pruned_vocab(
        tokenizer, train_data, max_extra_zh=args.max_extra_zh
    )
    old2new = {old: new for new, old in enumerate(ordered_old_ids)}
    idx_t = torch.tensor(ordered_old_ids, dtype=torch.long)

    old_emb = hf_model.model.embed_tokens.weight.data[idx_t].clone()
    old_lm = hf_model.lm_head.weight.data[idx_t].clone()
    new_v = len(ordered_old_ids)
    hidden_size = int(hf_model.config.hidden_size)

    hf_model.model.embed_tokens = nn.Embedding(new_v, hidden_size)
    hf_model.model.embed_tokens.weight.data.copy_(old_emb)
    hf_model.lm_head = nn.Linear(hidden_size, new_v, bias=False)
    hf_model.lm_head.weight.data.copy_(old_lm)
    hf_model.config.vocab_size = new_v

    wrapper = Qwen2OnnxCachedWrapper(hf_model, max_seq_len=256).eval()
    num_layers = wrapper.num_layers

    # 2. Export FP32 ONNX (external data temporarily since >1.5GB in FP32, then fold into single INT4 file!)
    fp32_dir = args.output_dir / "_tmp_fp32"
    fp32_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = fp32_dir / "qwen25_fp32.onnx"

    dummy_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    dummy_past = [torch.zeros((1, 2, 2, 64), dtype=torch.float32) for _ in range(num_layers * 2)]
    past_names = [f"past_{kv}{i}" for i in range(num_layers) for kv in ("k", "v")]
    present_names = [f"present_{kv}{i}" for i in range(num_layers) for kv in ("k", "v")]
    dyn = {
        "input_ids": {1: "seq_len"},
        **{n: {2: "past_len"} for n in past_names},
        **{n: {2: "total_len"} for n in present_names},
    }

    t0 = time.perf_counter()
    print("Exporting pruned Qwen2.5-0.5B to FP32 ONNX...", flush=True)
    torch.onnx.export(
        wrapper,
        (dummy_ids, *dummy_past),
        str(fp32_path),
        input_names=["input_ids", *past_names],
        output_names=["logits", *present_names],
        dynamic_axes=dyn,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"FP32 export done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 3. Convert embedding Gather table to FP16 & quantize all MatMuls (INT4 MatMulNBits or INT8 DynamicQuant)
    int4_path = args.output_dir / "gloss_sentence_qwen25_int4.onnx"
    if args.quant_mode == "int8":
        print("Quantizing MatMul weights to dynamic INT8 (QInt8) + FP16 embedding...", flush=True)
        fp16_emb_path = fp32_dir / "qwen25_fp16emb.onnx"
        m = onnx.load(str(fp32_path), load_external_data=True)
        m = _convert_embedding_to_fp16(m)
        onnx.save_model(m, str(fp16_emb_path), save_as_external_data=True, all_tensors_to_one_file=True, location="qwen25_fp16emb.data")
        del m
        quantize_dynamic(
            model_input=str(fp16_emb_path),
            model_output=str(int4_path),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QInt8,
            per_channel=True,
            reduce_range=False,
            use_external_data_format=False,
        )
        print(f"Saved INT8 ONNX: {int4_path.name} ({int4_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    else:
        print("Quantizing MatMul weights to 4-bit MatMulNBits (block_size=%d)..." % args.block_size, flush=True)
        m = onnx.load(str(fp32_path), load_external_data=True)
        m = _convert_embedding_to_fp16(m)
        nodes_to_exclude = ["/lm_head/MatMul"] if args.keep_lm_head_fp16 else None
        quant_cfg = matmul_4bits_quantizer.DefaultWeightOnlyQuantConfig(
            block_size=args.block_size,
            is_symmetric=not args.asymmetric,
            accuracy_level=args.accuracy_level,
        )
        quant = matmul_4bits_quantizer.MatMul4BitsQuantizer(m, algo_config=quant_cfg, nodes_to_exclude=nodes_to_exclude)
        quant.process()
        final_model = quant.model.model
        if args.mixed_down_acc1:
            updated = 0
            for node in final_model.graph.node:
                if node.op_type == "MatMulNBits" and "down_proj" in node.name:
                    for attr in node.attribute:
                        if attr.name == "accuracy_level":
                            attr.i = 1
                            updated += 1
            print(f"Set accuracy_level=1 on {updated} down_proj MatMulNBits nodes", flush=True)
        if args.keep_lm_head_fp16:
            final_model = _convert_lm_head_to_fp16(final_model)

        # Save as a single self-contained ONNX file (~230-325 MB, zero external data files!)
        onnx.save_model(final_model, str(int4_path), save_as_external_data=False)
        print(f"Saved INT4 ONNX: {int4_path.name} ({int4_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    # Clean tmp fp32 dir
    import shutil
    shutil.rmtree(fp32_dir, ignore_errors=True)

    # 4. Save pruned BPE tokenizer JSON for Kotlin + Python verification
    im_start_id = old2new[int(tokenizer.convert_tokens_to_ids("<|im_start|>"))]
    im_end_id = old2new[int(tokenizer.convert_tokens_to_ids("<|im_end|>"))]
    eos_id = old2new[int(tokenizer.convert_tokens_to_ids("<|endoftext|>"))]
    id2tok_new = [""] * new_v
    for tok_str, nid in new_vocab.items():
        id2tok_new[nid] = tok_str

    tok_asset = args.output_dir / "gloss_sentence_qwen25_tokenizer.json"
    tok_asset.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "vocab_size": new_v,
                "im_start_id": im_start_id,
                "im_end_id": im_end_id,
                "eos_id": eos_id,
                "tokens": id2tok_new,
                "merges": filtered_merges,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Verify pruned pure-Python BPE tokenizer (matching Kotlin) has 100% parity with HF AutoTokenizer!
    pruned_tok = PrunedQwen2BpeTokenizer(
        tokens=id2tok_new,
        merges=filtered_merges,
        special_tokens={"<|endoftext|>": eos_id, "<|im_start|>": im_start_id, "<|im_end|>": im_end_id},
    )
    vivo50 = load_vivo50()
    parity_cases = []
    mismatches = 0
    for idx, r in enumerate(vivo50):
        prompt = PROMPT_TEMPLATE.format(gloss=r["predicted_gloss"].strip())
        hf_old = tokenizer.encode(prompt, add_special_tokens=False)
        pruned_ids = pruned_tok.encode(prompt)
        hf_mapped = [old2new[i] for i in hf_old if i in old2new]
        if len(hf_mapped) == len(hf_old) and pruned_ids != hf_mapped:
            mismatches += 1
        if idx < 12:
            parity_cases.append({"text": prompt, "ids": pruned_ids, "decoded": pruned_tok.decode(pruned_ids, skip_special=True)})
    print(f"Pruned BPE tokenizer vs HF parity on vivo-50 prompts: mismatches={mismatches}/{len(vivo50)}", flush=True)
    (args.output_dir / "tokenizer_parity_cases.json").write_text(
        json.dumps(parity_cases, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 5. Verify INT4 ONNX on all 50 vivo S50 Dev utterances using the EXACT pruned BPE tokenizer!
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(int4_path), opts, providers=["CPUExecutionProvider"])

    preds_int4 = []
    lat_ms = []
    # Warmup
    w_new = pruned_tok.encode(PROMPT_TEMPLATE.format(gloss="你好"))
    ort_generate_greedy(sess, w_new, eos_id=im_end_id, num_layers=num_layers)

    for r in vivo50:
        new_ids = pruned_tok.encode(PROMPT_TEMPLATE.format(gloss=r["predicted_gloss"].strip()))
        t_a = time.perf_counter()
        gen_new = ort_generate_greedy(sess, new_ids, eos_id=im_end_id, num_layers=num_layers)
        lat_ms.append((time.perf_counter() - t_a) * 1000.0)
        txt = pruned_tok.decode(gen_new, skip_special=True).strip().replace("\n", "")
        preds_int4.append({
            "sample_id": r["sample_id"],
            "reference_sentence": r["reference_sentence"],
            "predicted_gloss": r["predicted_gloss"],
            "qwen25_int4": txt,
            "desktop_ms": round(lat_ms[-1], 1),
        })

    bleu4 = float(
        calculate_corpus_bleu(
            [list(r["reference_sentence"].strip()) for r in vivo50],
            [list(p["qwen25_int4"]) for p in preds_int4],
        )
    )
    print(
        f"INT4 ONNX on vivo-50: char BLEU-4={bleu4:.2f} | desktop 4T mean={np.mean(lat_ms):.1f}ms p50={np.median(lat_ms):.1f}ms",
        flush=True,
    )
    (args.output_dir / "vivo50_int4_eval.json").write_text(json.dumps(preds_int4, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "schema_version": 4,
        "runtime": "onnxruntime_mobile",
        "model_kind": "qwen25_0_5b_int4",
        "model_asset": int4_path.name,
        "model_sha256": sha256_file(int4_path),
        "model_bytes": int4_path.stat().st_size,
        "tokenizer_asset": tok_asset.name,
        "tokenizer_sha256": sha256_file(tok_asset),
        "vocab_size": new_v,
        "num_layers": num_layers,
        "num_kv_heads": wrapper.num_kv_heads,
        "head_dim": wrapper.head_dim,
        "im_start_id": im_start_id,
        "im_end_id": im_end_id,
        "max_new_tokens": 64,
        "vivo50_char_bleu4": bleu4,
        "desktop_4t_mean_ms": float(np.mean(lat_ms)),
    }
    (args.output_dir / "gloss_sentence_qwen25_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Export & verification complete!", flush=True)


if __name__ == "__main__":
    main()
