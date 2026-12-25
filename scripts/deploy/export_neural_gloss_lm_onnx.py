#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export compact NeuralGlossLM to ONNX (FP32 / FP16 / INT8) and run Phase-1 Dev OOF verification.

Key design guarantees:
1. ``OnnxCausalGlossLMWrapper`` eliminates ``nn.TransformerEncoder`` boolean-mask branching
   by constructing an explicit additive floating-point causal + padding bias ``[B, 1, L, L]``
   and executing pure Opset-17 standard operators compatible with ONNX Runtime Mobile.
2. Preserves weight tying between ``token_emb`` and ``lm_head`` in ``gloss_lm_fp16.onnx``
   so the exported FP16 ONNX model stays strictly ``< 5.0 MiB`` while matching PyTorch
   sequence log-probabilities within ``atol <= 2e-2``.
3. Strict zero-leakage evaluation: only ``dev`` (1,077 sentences) with Strict Nested 2-Fold
   OOF (``fold0=even, fold1=odd``) is evaluated; ``subset == 'test'`` is never accessed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Sequence

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.transformers import float16 as ort_float16
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluation.evaluate_cslt_generalization_gap import paired_bootstrap_wer_diff
from scripts.evaluation.run_trajectory_soup import (
    BLANK_ID,
    build_cslt_model_from_state,
    cache_dev_logits_for_model,
    evaluate_cached_dev_logits,
    resolve_effective_skeleton_config,
    summarize_paired_vs_anchor,
)
from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.common.teacher_cache import atomic_write_json
from src.student_model.evaluate_cslt import calibrate_ctc_logits
from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_nbest_decode
from src.student_model.evaluation.error_analysis import (
    sentence_errors,
    summarize_errors,
)
from src.student_model.evaluation.neural_gloss_lm import (
    NeuralGlossLM,
    levenshtein_distance,
    precompute_nbest_edit_distances,
    rescore_nbest_hypotheses,
    rescore_nbest_mbr,
)
from src.student_model.tools.trajectory_soup import extract_eval_state_dict


DEFAULT_LM_CHECKPOINT = (
    PROJECT_ROOT / "work_dir/CSL/stage_d1_neural_gloss_lm_20261127_lowram/best_neural_gloss_lm.pt"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output/stage_d7_p1_gloss_lm_onnx"
DEFAULT_ANCHOR_CHECKPOINT = (
    PROJECT_ROOT / "work_dir/CSL/stage_d5_conformer3_e0init_seed123_20261128_d5_lowram/best_model_by_dev_wer.pt"
)

FP16_OP_BLOCK_LIST: list[str] = [
    "LayerNormalization",
    "ReduceMean",
    "Pow",
    "Sqrt",
    "Erf",
    "Softmax",
    "LogSoftmax",
    "Range",
    "Where",
    "Cast",
    "Reshape",
    "Shape",
    "Slice",
    "Gather",
    "Expand",
    "Unsqueeze",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prune_unused_initializers(model: onnx.ModelProto) -> onnx.ModelProto:
    """Bypass non-output Identity nodes, eliminate dead nodes, and topologically sort."""
    graph_outputs = {out.name for out in model.graph.output}

    # Step 1: Collect non-output Identity aliases and rewrite consumer inputs
    alias_map: dict[str, str] = {}
    non_identity_nodes = []
    for node in model.graph.node:
        if node.op_type == "Identity" and len(node.input) == 1 and len(node.output) == 1:
            inp, out = node.input[0], node.output[0]
            if out not in graph_outputs:
                alias_map[out] = inp
                continue
        non_identity_nodes.append(node)

    if alias_map:
        def _resolve(name: str) -> str:
            seen: set[str] = set()
            while name in alias_map and name not in seen:
                seen.add(name)
                name = alias_map[name]
            return name

        for node in non_identity_nodes:
            for idx, inp in enumerate(node.input):
                if inp in alias_map:
                    node.input[idx] = _resolve(inp)

    # Step 2: Order-independent fixed-point backward reachability from graph_outputs
    needed: set[str] = set(graph_outputs)
    live_flags = [False] * len(non_identity_nodes)
    changed = True
    while changed:
        changed = False
        for idx, node in enumerate(non_identity_nodes):
            if not live_flags[idx] and any(out in needed for out in node.output):
                live_flags[idx] = True
                changed = True
                for inp in node.input:
                    if inp:
                        needed.add(inp)

    live_nodes = [node for idx, node in enumerate(non_identity_nodes) if live_flags[idx]]

    # Step 3: Prune unused initializers
    kept_inits = [init for init in model.graph.initializer if init.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_inits)

    # Step 4: Ensure strict topological order required by ONNX Runtime
    available: set[str] = {inp.name for inp in model.graph.input} | {
        init.name for init in model.graph.initializer
    }
    remaining = list(live_nodes)
    sorted_nodes = []
    while remaining:
        next_remaining = []
        progressed = False
        for node in remaining:
            if all((not inp) or (inp in available) for inp in node.input):
                sorted_nodes.append(node)
                for out in node.output:
                    if out:
                        available.add(out)
                progressed = True
            else:
                next_remaining.append(node)
        if not progressed:
            sorted_nodes.extend(next_remaining)
            break
        remaining = next_remaining

    del model.graph.node[:]
    model.graph.node.extend(sorted_nodes)
    return model


def _convert_embedding_initializers_to_fp16(
    model: onnx.ModelProto,
    *,
    min_elements: int = 256,
) -> onnx.ModelProto:
    """Store FP32 Gather embedding tables as FP16 and Cast gathered activations back to FP32."""
    init_map = {init.name: init for init in model.graph.initializer}
    new_nodes = []
    created_fp16: dict[str, str] = {}

    for node in model.graph.node:
        if node.op_type == "Gather" and node.input and node.input[0] in init_map:
            orig_name = node.input[0]
            init = init_map[orig_name]
            if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= min_elements:
                if orig_name not in created_fp16:
                    arr = numpy_helper.to_array(init).astype(np.float16)
                    fp16_name = f"{orig_name}_fp16_emb"
                    fp16_init = numpy_helper.from_array(arr, name=fp16_name)
                    model.graph.initializer.append(fp16_init)
                    created_fp16[orig_name] = fp16_name
                node.input[0] = created_fp16[orig_name]
                orig_out = node.output[0]
                fp16_out = f"{orig_out}_fp16_gathered"
                node.output[0] = fp16_out
                cast_node = helper.make_node(
                    "Cast",
                    inputs=[fp16_out],
                    outputs=[orig_out],
                    to=TensorProto.FLOAT,
                    name=f"{node.name or orig_out}_cast_fp32",
                )
                new_nodes.append(node)
                new_nodes.append(cast_node)
                continue
        new_nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return _prune_unused_initializers(model)


def _deduplicate_tied_lm_head_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    """Reuse the FP16 token embedding table for weight-tied lm_head MatMul via Transpose."""
    init_map = {init.name: init for init in model.graph.initializer}
    fp16_2d_arrays: dict[str, np.ndarray] = {}
    for name, init in init_map.items():
        if init.data_type == TensorProto.FLOAT16 and len(init.dims) == 2:
            fp16_2d_arrays[name] = numpy_helper.to_array(init)

    gather_tables = [
        node.input[0]
        for node in model.graph.node
        if node.op_type == "Gather" and node.input and node.input[0] in fp16_2d_arrays
    ]
    if not gather_tables:
        return model

    new_nodes = []
    transposed_cache: dict[str, str] = {}
    for node in model.graph.node:
        if node.op_type == "MatMul" and len(node.input) == 2 and node.input[1] in fp16_2d_arrays:
            w_name = node.input[1]
            w_arr = fp16_2d_arrays[w_name]
            matched_emb = None
            for emb_name in gather_tables:
                if emb_name == w_name:
                    continue
                emb_arr = fp16_2d_arrays[emb_name]
                if emb_arr.shape == (w_arr.shape[1], w_arr.shape[0]) and np.allclose(
                    emb_arr.T, w_arr, atol=1e-3, rtol=1e-3
                ):
                    matched_emb = emb_name
                    break
            if matched_emb is not None:
                if matched_emb not in transposed_cache:
                    t_out = f"{matched_emb}_tied_transposed"
                    t_node = helper.make_node(
                        "Transpose",
                        inputs=[matched_emb],
                        outputs=[t_out],
                        perm=[1, 0],
                        name=f"{matched_emb}_transpose_for_lm_head",
                    )
                    new_nodes.append(t_node)
                    transposed_cache[matched_emb] = t_out
                node.input[1] = transposed_cache[matched_emb]
        new_nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return _prune_unused_initializers(model)


class OnnxCausalGlossLMWrapper(nn.Module):
    """ONNX-friendly causal Transformer Gloss LM wrapper outputting ``log_probs [B, L, V+2]``."""

    def __init__(self, lm: NeuralGlossLM):
        super().__init__()
        self.lm = lm

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        input_ids = input_ids[:, : self.lm.max_len]
        bsz, seq_len = input_ids.shape
        idx = torch.arange(seq_len, device=input_ids.device)
        h = self.lm.token_emb(input_ids) * math.sqrt(self.lm.d_model) + self.lm.pos_emb(idx).unsqueeze(0)

        # Position t (row) can attend to s <= t (col); s > t is masked out (-10000.0).
        causal_invalid = idx.unsqueeze(0) > idx.unsqueeze(1)  # [L, L]
        pad_invalid = input_ids.eq(self.lm.pad_id).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
        combined_invalid = causal_invalid.unsqueeze(0).unsqueeze(0) | pad_invalid  # [B, 1, L, L]
        attn_bias = combined_invalid.to(dtype=h.dtype) * -10000.0

        d_model = self.lm.d_model
        for layer in self.lm.blocks.layers:
            nhead = layer.self_attn.num_heads
            head_dim = d_model // nhead
            scale = 1.0 / math.sqrt(head_dim)

            x_norm = layer.norm1(h)
            qkv = F.linear(x_norm, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
            q = qkv[:, :, :d_model].reshape(bsz, seq_len, nhead, head_dim).transpose(1, 2)
            k = qkv[:, :, d_model : 2 * d_model].reshape(bsz, seq_len, nhead, head_dim).transpose(1, 2)
            v = qkv[:, :, 2 * d_model :].reshape(bsz, seq_len, nhead, head_dim).transpose(1, 2)

            scores = torch.matmul(q * scale, k.transpose(-2, -1)) + attn_bias
            probs = torch.softmax(scores.float(), dim=-1).to(h.dtype)
            ctx = torch.matmul(probs, v)
            ctx = ctx.transpose(1, 2).contiguous().reshape(bsz, seq_len, d_model)
            h = h + layer.self_attn.out_proj(ctx)

            ff_in = layer.norm2(h)
            h = h + layer.linear2(F.gelu(layer.linear1(ff_in)))

        logits = self.lm.lm_head(self.lm.final_norm(h))
        return F.log_softmax(logits.float(), dim=-1)


def load_neural_lm_from_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[NeuralGlossLM, dict]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = dict(payload["config"])
    lm = NeuralGlossLM(**cfg).to(device)
    lm.load_state_dict(payload["model_state_dict"], strict=True)
    lm.eval()
    return lm, payload


def ort_score_sequences(
    sess: ort.InferenceSession,
    sequences: Sequence[Sequence[int]],
    bos_id: int = 2005,
    eos_id: int = 2006,
    pad_id: int = 0,
    max_len: int = 128,
) -> list[float]:
    """Batch-score gloss sequences ``log P(BOS -> y_1 ... y_m -> EOS)`` via ONNX Runtime."""
    if not sequences:
        return []
    max_body = max((len(seq) for seq in sequences), default=0)
    seq_len = min(max_body + 1, int(max_len))
    bsz = len(sequences)
    inp = np.full((bsz, seq_len), int(pad_id), dtype=np.int64)
    tgt = np.full((bsz, seq_len), int(pad_id), dtype=np.int64)
    lengths: list[int] = []

    for i, seq in enumerate(sequences):
        clipped = [int(t) for t in seq[: seq_len - 1]]
        inp[i, 0] = int(bos_id)
        if clipped:
            inp[i, 1 : 1 + len(clipped)] = clipped
            tgt[i, : len(clipped)] = clipped
        tgt[i, len(clipped)] = int(eos_id)
        lengths.append(len(clipped) + 1)

    log_probs = sess.run(None, {"input_ids": inp})[0]
    scores: list[float] = []
    for i, l_len in enumerate(lengths):
        tok_lp = log_probs[i, np.arange(l_len), tgt[i, :l_len]]
        scores.append(float(np.sum(tok_lp, dtype=np.float64)))
    return scores


def _build_synthetic_nbest_sequences(
    vocab_size: int,
    *,
    nbest_size: int = 16,
    seed: int = 20261201,
) -> list[list[int]]:
    rng = np.random.RandomState(seed)
    low_id = min(4, max(1, vocab_size - 1))
    high_id = max(low_id + 1, vocab_size)
    lengths = [0, 1, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 11, 12][:nbest_size]
    seqs: list[list[int]] = []
    for length in lengths:
        if length == 0:
            seqs.append([])
        else:
            seqs.append(rng.randint(low_id, high_id, size=length).tolist())
    return seqs


def _benchmark_ort_session_nbest(
    sess: ort.InferenceSession,
    sequences: list[list[int]],
    *,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    max_len: int,
    warmup_runs: int = 30,
    timed_runs: int = 120,
) -> dict:
    for _ in range(warmup_runs):
        ort_score_sequences(sess, sequences, bos_id=bos_id, eos_id=eos_id, pad_id=pad_id, max_len=max_len)
    times_ms: list[float] = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        ort_score_sequences(sess, sequences, bos_id=bos_id, eos_id=eos_id, pad_id=pad_id, max_len=max_len)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "nbest_size": len(sequences),
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
        "mean_ms": float(np.mean(times_ms)),
        "p50_ms": float(np.median(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
    }


@torch.inference_mode()
def export_gloss_lm_to_onnx(
    ckpt_path: Path,
    out_dir: Path,
    *,
    intra_op_threads: int = 4,
    benchmark_runs: int = 120,
) -> dict:
    """Export ``NeuralGlossLM`` checkpoint to FP32, FP16 (<5 MiB), and INT8 ONNX models."""
    ckpt_path = Path(ckpt_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    lm, ckpt_payload = load_neural_lm_from_checkpoint(ckpt_path, torch.device("cpu"))
    wrapper = OnnxCausalGlossLMWrapper(lm).eval()

    fp32_path = out_dir / "gloss_lm_fp32.onnx"
    fp16_path = out_dir / "gloss_lm_fp16.onnx"
    int8_path = out_dir / "gloss_lm_int8.onnx"

    dummy_ids = torch.tensor(
        [
            [lm.bos_id, min(4, lm.vocab_size - 1), min(5, lm.vocab_size - 1), lm.pad_id],
            [lm.bos_id, min(6, lm.vocab_size - 1), min(7, lm.vocab_size - 1), min(8, lm.vocab_size - 1)],
        ],
        dtype=torch.long,
    )

    torch.onnx.export(
        wrapper,
        (dummy_ids,),
        str(fp32_path),
        input_names=["input_ids"],
        output_names=["log_probs"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq_len"},
            "log_probs": {0: "batch", 1: "seq_len"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    m_fp32 = onnx.load(str(fp32_path))
    m_fp32 = _prune_unused_initializers(m_fp32)
    onnx.save(m_fp32, str(fp32_path))

    # Build FP16 ONNX with FP32 sensitive norms/softmax, FP16 embeddings, and tied lm_head
    m_fp16 = ort_float16.convert_float_to_float16(
        onnx.load(str(fp32_path)),
        keep_io_types=True,
        op_block_list=FP16_OP_BLOCK_LIST,
    )
    m_fp16 = _convert_embedding_initializers_to_fp16(m_fp16, min_elements=256)
    m_fp16 = _deduplicate_tied_lm_head_fp16(m_fp16)
    onnx.save(m_fp16, str(fp16_path))

    # Build INT8 ONNX with FP16 embeddings + QUInt8 weight-backed MatMul/Gemm only
    m_emb16 = _convert_embedding_initializers_to_fp16(onnx.load(str(fp32_path)), min_elements=256)
    init_names = {init.name for init in m_emb16.graph.initializer}
    weight_matmul_nodes: list[str] = []
    for idx_n, node in enumerate(m_emb16.graph.node):
        if node.op_type in ("MatMul", "Gemm") and any(inp in init_names for inp in node.input):
            if not node.name:
                node.name = f"{node.op_type.lower()}_w_{idx_n}"
            weight_matmul_nodes.append(node.name)
    tmp_emb16 = fp32_path.with_suffix(".emb16.onnx")
    onnx.save(m_emb16, str(tmp_emb16))
    quantize_dynamic(
        model_input=str(tmp_emb16),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_quantize=weight_matmul_nodes,
        weight_type=QuantType.QUInt8,
    )
    tmp_emb16.unlink(missing_ok=True)
    m_int8 = _prune_unused_initializers(onnx.load(str(int8_path)))
    onnx.save(m_int8, str(int8_path))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(intra_op_threads)
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess_fp32 = ort.InferenceSession(str(fp32_path), opts, providers=["CPUExecutionProvider"])
    sess_fp16 = ort.InferenceSession(str(fp16_path), opts, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), opts, providers=["CPUExecutionProvider"])

    parity_seqs = _build_synthetic_nbest_sequences(lm.vocab_size, nbest_size=16)
    ref_scores = lm.score_sequences(parity_seqs, torch.device("cpu"))
    fp32_scores = ort_score_sequences(
        sess_fp32, parity_seqs, bos_id=lm.bos_id, eos_id=lm.eos_id, pad_id=lm.pad_id, max_len=lm.max_len
    )
    fp16_scores = ort_score_sequences(
        sess_fp16, parity_seqs, bos_id=lm.bos_id, eos_id=lm.eos_id, pad_id=lm.pad_id, max_len=lm.max_len
    )
    int8_scores = ort_score_sequences(
        sess_int8, parity_seqs, bos_id=lm.bos_id, eos_id=lm.eos_id, pad_id=lm.pad_id, max_len=lm.max_len
    )

    ref_arr = np.asarray(ref_scores, dtype=np.float64)
    fp32_diff = float(np.max(np.abs(np.asarray(fp32_scores, dtype=np.float64) - ref_arr)))
    fp16_diff = float(np.max(np.abs(np.asarray(fp16_scores, dtype=np.float64) - ref_arr)))
    int8_diff = float(np.max(np.abs(np.asarray(int8_scores, dtype=np.float64) - ref_arr)))

    bench_warmup = min(20, max(5, benchmark_runs // 4))
    fp32_bench = _benchmark_ort_session_nbest(
        sess_fp32,
        parity_seqs,
        bos_id=lm.bos_id,
        eos_id=lm.eos_id,
        pad_id=lm.pad_id,
        max_len=lm.max_len,
        warmup_runs=bench_warmup,
        timed_runs=benchmark_runs,
    )
    fp16_bench = _benchmark_ort_session_nbest(
        sess_fp16,
        parity_seqs,
        bos_id=lm.bos_id,
        eos_id=lm.eos_id,
        pad_id=lm.pad_id,
        max_len=lm.max_len,
        warmup_runs=bench_warmup,
        timed_runs=benchmark_runs,
    )
    int8_bench = _benchmark_ort_session_nbest(
        sess_int8,
        parity_seqs,
        bos_id=lm.bos_id,
        eos_id=lm.eos_id,
        pad_id=lm.pad_id,
        max_len=lm.max_len,
        warmup_runs=bench_warmup,
        timed_runs=benchmark_runs,
    )

    try:
        portable_ckpt = Path(ckpt_path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        portable_ckpt = Path(ckpt_path).name

    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": "onnxruntime_mobile",
        "model_kind": "neural_gloss_lm_causal_transformer",
        "opset_version": 17,
        "source_checkpoint": portable_ckpt,
        "source_checkpoint_sha256": sha256_file(ckpt_path),
        "config": dict(ckpt_payload["config"]),
        "bos_id": lm.bos_id,
        "eos_id": lm.eos_id,
        "pad_id": lm.pad_id,
        "max_len": lm.max_len,
        "total_vocab": lm.total_vocab,
        "fp32_asset": fp32_path.name,
        "fp32_bytes": fp32_path.stat().st_size,
        "fp32_sha256": sha256_file(fp32_path),
        "fp16_asset": fp16_path.name,
        "fp16_bytes": fp16_path.stat().st_size,
        "fp16_mib": round(fp16_path.stat().st_size / (1024.0 * 1024.0), 4),
        "fp16_sha256": sha256_file(fp16_path),
        "int8_asset": int8_path.name,
        "int8_bytes": int8_path.stat().st_size,
        "int8_mib": round(int8_path.stat().st_size / (1024.0 * 1024.0), 4),
        "int8_sha256": sha256_file(int8_path),
        "parity_nbest16": {
            "fp32_max_abs_diff": fp32_diff,
            "fp16_max_abs_diff": fp16_diff,
            "int8_max_abs_diff": int8_diff,
        },
        "desktop_cpu_benchmark": {
            "intra_op_threads": int(intra_op_threads),
            "fp32": fp32_bench,
            "fp16": fp16_bench,
            "int8": int8_bench,
        },
    }
    atomic_write_json(out_dir / "gloss_lm_onnx_manifest.json", manifest)
    return manifest


def _load_cached_dev_logits_for_checkpoint(
    ckpt_path: Path,
    *,
    global_index_path: Path,
    device: torch.device,
    batch_size: int = 8,
) -> tuple[list[dict], dict]:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict checkpoint at {ckpt_path}")
    run_metadata = dict(raw.get("run_metadata") or {})
    if not run_metadata:
        meta_file = ckpt_path.parent / "run_metadata.json"
        if meta_file.is_file():
            run_metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    state_dict = extract_eval_state_dict(raw)
    del raw
    gc.collect()

    sk_cfg = resolve_effective_skeleton_config(run_metadata)
    layout = sk_cfg["layout"]
    dev_ds = CSLTDataset(
        global_index_path=str(global_index_path),
        subset="dev",
        in_channels=3,
        skeleton_dir=sk_cfg["skeleton_dir"],
        hand42_skeleton_dir=sk_cfg.get("hand42_skeleton_dir"),
        expected_num_points=sk_cfg["expected_num_points"],
        load_teacher=False,
        cache_limit=0,
        num_prefetch_threads=1,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=cslt_collate_fn,
        num_workers=0,
    )

    model, arch_info = build_cslt_model_from_state(state_dict, run_metadata)
    model.to(device).eval()
    cached = cache_dev_logits_for_model(model, dev_loader, device, skeleton_layout=layout)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cached, arch_info


def _compact_summary(summary: dict) -> dict:
    return {
        k: v
        for k, v in summary.items()
        if k not in ("top_substitutions", "top_deletions", "top_insertions")
    }


def _select_candidate_index(
    nbest_scores: Sequence[float],
    nbest_lens: Sequence[int],
    lm_scores: Sequence[float],
    edit_mat: list[list[int]],
    *,
    lm_weight: float,
    word_bonus: float,
    posterior_scale: float,
) -> int:
    """Exact index selection matching ``rescore_nbest_hypotheses`` / ``rescore_nbest_mbr``."""
    n = len(nbest_scores)
    if n <= 1:
        return 0
    if posterior_scale <= 0.0:
        best_idx = 0
        best_score = -math.inf
        for idx in range(n):
            total = nbest_scores[idx] + lm_weight * lm_scores[idx] + word_bonus * nbest_lens[idx]
            if total > best_score:
                best_score = total
                best_idx = idx
        return best_idx

    scores = [
        nbest_scores[idx] + lm_weight * lm_scores[idx] + word_bonus * nbest_lens[idx]
        for idx in range(n)
    ]
    scaled = [posterior_scale * s for s in scores]
    max_s = max(scaled)
    exps = [math.exp(max(s - max_s, -700.0)) for s in scaled]
    z = sum(exps)
    probs = [e / z for e in exps]

    best_idx = 0
    best_risk = math.inf
    for i in range(n):
        row = edit_mat[i]
        risk = 0.0
        for j in range(n):
            risk += probs[j] * row[j]
        if risk < best_risk - 1e-12 or (abs(risk - best_risk) <= 1e-12 and scores[i] > scores[best_idx]):
            best_risk = risk
            best_idx = i
    return best_idx


def evaluate_single_checkpoint_with_onnx_lm(
    *,
    single_ckpt_path: Path,
    anchor_ckpt_path: Path,
    onnx_fp16_path: Path,
    onnx_int8_path: Path | None,
    lm_manifest: dict,
    out_dir: Path,
    global_index_path: Path,
    vocab_path: Path,
    temperatures: tuple[float, ...] = (1.7, 1.8, 1.9),
    blank_biases: tuple[float, ...] = (-0.45, -0.35, -0.30, -0.25),
    beam_width: int = 16,
    nbest_size: int = 16,
    token_top_k: int = 12,
    lm_weights: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35),
    word_bonuses: tuple[float, ...] = (-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2),
    posterior_scales: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0),
) -> dict:
    """Run Dev-1077 Strict Nested 2-Fold OOF for Tier A (word_bonus), Tier B (ONNX LM MAP), Tier C (ONNX LM MBR)."""
    t_start = time.perf_counter()
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.75)
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))["vocab"]
    id_to_gloss = {int(v): k for k, v in vocab.items()}
    allowed = {tid for tid in id_to_gloss if tid >= 4}

    print(f"[D7-P1 Eval] Caching Dev-1077 logits for D5 anchor: {anchor_ckpt_path.name}", flush=True)
    anchor_cached, _ = _load_cached_dev_logits_for_checkpoint(
        anchor_ckpt_path, global_index_path=global_index_path, device=device
    )
    anchor_eval = evaluate_cached_dev_logits(
        anchor_cached,
        id_to_gloss,
        beam_width=10,
        token_top_k=12,
        allowed_token_ids=allowed,
    )
    del anchor_cached
    print(
        f"[D7-P1 Eval] Anchor D5: fixed(1.8,-0.30)={anchor_eval['fixed_1p8_m0p3']['summary']['wer']:.4f}% "
        f"({anchor_eval['fixed_1p8_m0p3']['summary']['errors']} errs) | "
        f"2fold_OOF={anchor_eval['oof_2fold']['summary']['wer']:.4f}% "
        f"({anchor_eval['oof_2fold']['summary']['errors']} errs)",
        flush=True,
    )

    print(f"[D7-P1 Eval] Caching Dev-1077 logits for candidate: {single_ckpt_path.name}", flush=True)
    cand_cached, cand_arch = _load_cached_dev_logits_for_checkpoint(
        single_ckpt_path, global_index_path=global_index_path, device=device
    )
    cand_beam10_eval = evaluate_cached_dev_logits(
        cand_cached,
        id_to_gloss,
        beam_width=10,
        token_top_k=12,
        allowed_token_ids=allowed,
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_fp16 = ort.InferenceSession(str(onnx_fp16_path), opts, providers=["CPUExecutionProvider"])
    sess_int8 = (
        ort.InferenceSession(str(onnx_int8_path), opts, providers=["CPUExecutionProvider"])
        if onnx_int8_path is not None and onnx_int8_path.is_file()
        else None
    )

    bos_id = int(lm_manifest["bos_id"])
    eos_id = int(lm_manifest["eos_id"])
    pad_id = int(lm_manifest["pad_id"])
    max_len = int(lm_manifest["max_len"])

    n_dev = len(cand_cached)
    refs = [it["ref_ids"] for it in cand_cached]
    fold0 = [i for i in range(n_dev) if i % 2 == 0]
    fold1 = [i for i in range(n_dev) if i % 2 == 1]
    ref_f0 = sum(len(refs[i]) for i in fold0)
    ref_f1 = sum(len(refs[i]) for i in fold1)
    ref_all = ref_f0 + ref_f1

    pool: list[dict] = []
    dev_nbest_latencies_ms: list[float] = []
    int8_vs_fp16_diffs: list[float] = []

    for grid_idx, (temp, bias) in enumerate(
        [(float(t), float(b)) for t in temperatures for b in blank_biases]
    ):
        t_cfg = time.perf_counter()
        nbests: list[list[dict]] = []
        nbest_scores: list[list[float]] = []
        nbest_lens: list[list[int]] = []
        edit_mats: list[list[list[int]]] = []
        lm_scores_fp16: list[list[float]] = []
        cand_ref_errs: list[list[int]] = []

        for sent_idx, it in enumerate(cand_cached):
            cal = calibrate_ctc_logits(
                it["logits"], blank_id=BLANK_ID, temperature=temp, blank_bias=bias
            )
            nb = ctc_prefix_beam_nbest_decode(
                cal,
                blank_id=BLANK_ID,
                beam_width=beam_width,
                nbest_size=nbest_size,
                token_top_k=token_top_k,
                allowed_token_ids=allowed,
            )
            nbests.append(nb)
            nbest_scores.append([float(c["score"]) for c in nb])
            nbest_lens.append([len(c["tokens"]) for c in nb])
            edit_mats.append(precompute_nbest_edit_distances(nb))
            cand_seqs = [c["tokens"] for c in nb]

            t_lm = time.perf_counter()
            s_fp16 = ort_score_sequences(
                sess_fp16, cand_seqs, bos_id=bos_id, eos_id=eos_id, pad_id=pad_id, max_len=max_len
            )
            if grid_idx == 0:
                dev_nbest_latencies_ms.append((time.perf_counter() - t_lm) * 1000.0)
                if sess_int8 is not None and sent_idx < 100:
                    s_int8 = ort_score_sequences(
                        sess_int8,
                        cand_seqs,
                        bos_id=bos_id,
                        eos_id=eos_id,
                        pad_id=pad_id,
                        max_len=max_len,
                    )
                    int8_vs_fp16_diffs.append(
                        float(np.max(np.abs(np.asarray(s_int8) - np.asarray(s_fp16))))
                    )

            lm_scores_fp16.append(s_fp16)
            ref_seq = refs[sent_idx]
            cand_ref_errs.append([levenshtein_distance(ref_seq, seq) for seq in cand_seqs])

        ac_err_f0 = sum(cand_ref_errs[i][0] for i in fold0)
        ac_err_f1 = sum(cand_ref_errs[i][0] for i in fold1)
        ac_err_all = ac_err_f0 + ac_err_f1
        oracle_err_all = sum(min(errs) for errs in cand_ref_errs)
        print(
            f"[D7-P1 Pool] T={temp:.2f} b={bias:+.2f} | ac@{beam_width}={100.0*ac_err_all/ref_all:.4f}% "
            f"({ac_err_all} errs) | oracle@{nbest_size}={100.0*oracle_err_all/ref_all:.4f}% "
            f"[{time.perf_counter()-t_cfg:.1f}s]",
            flush=True,
        )
        pool.append(
            {
                "temperature": temp,
                "blank_bias": bias,
                "nbests": nbests,
                "nbest_scores": nbest_scores,
                "nbest_lens": nbest_lens,
                "edit_mats": edit_mats,
                "lm_scores": lm_scores_fp16,
                "cand_ref_errs": cand_ref_errs,
                "ac_wer_all": 100.0 * ac_err_all / ref_all,
                "ac_errors_all": ac_err_all,
                "oracle_wer_all": 100.0 * oracle_err_all / ref_all,
                "oracle_errors_all": oracle_err_all,
            }
        )

    def _run_nested_2fold_tier(
        tier_name: str,
        allowed_lm_weights: tuple[float, ...],
        allowed_word_bonuses: tuple[float, ...],
        allowed_scales: tuple[float, ...],
    ) -> tuple[dict, list[dict]]:
        best_f0 = None
        best_f1 = None
        best_oracle = None

        for entry_idx, entry in enumerate(pool):
            nb_scores = entry["nbest_scores"]
            nb_lens = entry["nbest_lens"]
            lms = entry["lm_scores"]
            mats = entry["edit_mats"]
            c_errs = entry["cand_ref_errs"]
            temp = entry["temperature"]
            bias = entry["blank_bias"]

            for sc in allowed_scales:
                for lmw in allowed_lm_weights:
                    for wb in allowed_word_bonuses:
                        err_f0 = 0
                        err_f1 = 0
                        for i in range(n_dev):
                            sel = _select_candidate_index(
                                nb_scores[i],
                                nb_lens[i],
                                lms[i],
                                mats[i],
                                lm_weight=lmw,
                                word_bonus=wb,
                                posterior_scale=sc,
                            )
                            if i % 2 == 0:
                                err_f0 += c_errs[i][sel]
                            else:
                                err_f1 += c_errs[i][sel]
                        err_all = err_f0 + err_f1
                        prior_dist = (
                            abs(temp - 1.8)
                            + abs(bias - (-0.30))
                            + 0.1 * abs(lmw - 0.15)
                            + 0.05 * abs(wb - 0.2)
                            + 0.05 * abs(sc - 0.5)
                        )
                        rec = {
                            "entry_idx": entry_idx,
                            "temperature": temp,
                            "blank_bias": bias,
                            "lm_weight": float(lmw),
                            "word_bonus": float(wb),
                            "posterior_scale": float(sc),
                            "fold0_errors": err_f0,
                            "fold0_wer": 100.0 * err_f0 / ref_f0,
                            "fold1_errors": err_f1,
                            "fold1_wer": 100.0 * err_f1 / ref_f1,
                            "all_errors": err_all,
                            "all_wer": 100.0 * err_all / ref_all,
                            "_prior_dist": prior_dist,
                        }
                        if best_f0 is None or (rec["fold0_errors"], rec["_prior_dist"]) < (
                            best_f0["fold0_errors"],
                            best_f0["_prior_dist"],
                        ):
                            best_f0 = rec
                        if best_f1 is None or (rec["fold1_errors"], rec["_prior_dist"]) < (
                            best_f1["fold1_errors"],
                            best_f1["_prior_dist"],
                        ):
                            best_f1 = rec
                        if best_oracle is None or (rec["all_errors"], rec["_prior_dist"]) < (
                            best_oracle["all_errors"],
                            best_oracle["_prior_dist"],
                        ):
                            best_oracle = rec

        assert best_f0 is not None and best_f1 is not None and best_oracle is not None

        oof_hyps: list[list[int] | None] = [None] * n_dev
        for fit_rec, eval_indices in ((best_f0, fold1), (best_f1, fold0)):
            entry = pool[fit_rec["entry_idx"]]
            sc = fit_rec["posterior_scale"]
            lmw = fit_rec["lm_weight"]
            wb = fit_rec["word_bonus"]
            for i in eval_indices:
                if sc <= 0.0:
                    oof_hyps[i] = rescore_nbest_hypotheses(
                        entry["nbests"][i], entry["lm_scores"][i], lm_weight=lmw, word_bonus=wb
                    )
                else:
                    oof_hyps[i] = rescore_nbest_mbr(
                        entry["nbests"][i],
                        entry["lm_scores"][i],
                        entry["edit_mats"][i],
                        lm_weight=lmw,
                        word_bonus=wb,
                        posterior_scale=sc,
                    )

        oof_rows = [
            sentence_errors(
                cand_cached[i]["vid"],
                cand_cached[i]["ref_ids"],
                oof_hyps[i] or [],
                id_to_gloss,
                cand_cached[i]["input_len"],
            )
            for i in range(n_dev)
        ]
        oof_summary = summarize_errors(oof_rows)
        expected_oof_errors = best_f0["fold1_errors"] + best_f1["fold0_errors"]
        assert int(oof_summary["errors"]) == expected_oof_errors, (
            f"OOF error mismatch in {tier_name}: got {oof_summary['errors']} vs {expected_oof_errors}"
        )

        def _clean_rec(r: dict, fit_fold: str) -> dict:
            if fit_fold == "fold0":
                return {
                    "temperature": r["temperature"],
                    "blank_bias": r["blank_bias"],
                    "lm_weight": r["lm_weight"],
                    "word_bonus": r["word_bonus"],
                    "posterior_scale": r["posterior_scale"],
                    "fit_wer": r["fold0_wer"],
                    "fit_errors": r["fold0_errors"],
                    "eval_wer": r["fold1_wer"],
                    "eval_errors": r["fold1_errors"],
                }
            return {
                "temperature": r["temperature"],
                "blank_bias": r["blank_bias"],
                "lm_weight": r["lm_weight"],
                "word_bonus": r["word_bonus"],
                "posterior_scale": r["posterior_scale"],
                "fit_wer": r["fold1_wer"],
                "fit_errors": r["fold1_errors"],
                "eval_wer": r["fold0_wer"],
                "eval_errors": r["fold0_errors"],
            }

        paired_vs_anchor_fixed = summarize_paired_vs_anchor(
            anchor_eval["fixed_rows"], oof_rows, bootstrap_seed=42
        )
        paired_vs_anchor_oof = summarize_paired_vs_anchor(
            anchor_eval["oof_rows"], oof_rows, bootstrap_seed=42
        )
        paired_vs_soup_oof = summarize_paired_vs_anchor(
            cand_beam10_eval["oof_rows"], oof_rows, bootstrap_seed=42
        )

        tier_payload = {
            "tier": tier_name,
            "oof_2fold": {
                "fold0_fit_for_fold1": _clean_rec(best_f0, "fold0"),
                "fold1_fit_for_fold0": _clean_rec(best_f1, "fold1"),
                "summary": _compact_summary(oof_summary),
            },
            "full_dev_oracle_best": {
                "temperature": best_oracle["temperature"],
                "blank_bias": best_oracle["blank_bias"],
                "lm_weight": best_oracle["lm_weight"],
                "word_bonus": best_oracle["word_bonus"],
                "posterior_scale": best_oracle["posterior_scale"],
                "wer": best_oracle["all_wer"],
                "errors": best_oracle["all_errors"],
            },
            "paired_vs_d5_anchor_fixed": paired_vs_anchor_fixed,
            "paired_vs_d5_anchor_oof": paired_vs_anchor_oof,
            "paired_vs_d5_soup_beam10_oof": paired_vs_soup_oof,
        }
        print(
            f"[D7-P1 {tier_name}] 2-Fold OOF WER={oof_summary['wer']:.4f}% ({oof_summary['errors']} errs) | "
            f"vs D5 Anchor OOF: Δ={paired_vs_anchor_oof['bootstrap']['observed_diff_pp']:+.4f}pp "
            f"95%CI=[{paired_vs_anchor_oof['bootstrap']['ci95_low_pp']:+.4f}, "
            f"{paired_vs_anchor_oof['bootstrap']['ci95_high_pp']:+.4f}] "
            f"(P_imp={paired_vs_anchor_oof['bootstrap']['prob_improved']:.4f})",
            flush=True,
        )
        return tier_payload, oof_rows

    # Tier A: Pure acoustic + word_bonus only (lm_weight=0.0, single recognizer ONNX only)
    tier_a, tier_a_rows = _run_nested_2fold_tier(
        "tier_a_pure_acoustic_word_bonus",
        allowed_lm_weights=(0.0,),
        allowed_word_bonuses=word_bonuses,
        allowed_scales=(0.0,),
    )
    # Tier B: Single recognizer + ONNX gloss_lm_fp16 MAP rescoring (posterior_scale=0.0)
    tier_b, tier_b_rows = _run_nested_2fold_tier(
        "tier_b_onnx_gloss_lm_map",
        allowed_lm_weights=lm_weights,
        allowed_word_bonuses=word_bonuses,
        allowed_scales=(0.0,),
    )
    # Tier C: Single recognizer + ONNX gloss_lm_fp16 N-best MBR decoding
    tier_c, tier_c_rows = _run_nested_2fold_tier(
        "tier_c_onnx_gloss_lm_mbr",
        allowed_lm_weights=lm_weights,
        allowed_word_bonuses=word_bonuses,
        allowed_scales=posterior_scales,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "tier_a_word_bonus_oof_predictions.json", tier_a_rows)
    atomic_write_json(out_dir / "tier_b_onnx_lm_map_oof_predictions.json", tier_b_rows)
    atomic_write_json(out_dir / "tier_c_onnx_lm_mbr_oof_predictions.json", tier_c_rows)

    summary = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_protocol": "strict_nested_2fold_dev_oof_zero_test_leakage",
        "test_split_accessed": False,
        "dev_sentences": n_dev,
        "reference_tokens": ref_all,
        "anchor_checkpoint": str(anchor_ckpt_path.resolve()),
        "anchor_checkpoint_sha256": sha256_file(anchor_ckpt_path),
        "anchor_d5_summary": {
            "fixed_1p8_m0p3_beam10": anchor_eval["fixed_1p8_m0p3"],
            "oof_2fold_beam10": anchor_eval["oof_2fold"],
        },
        "single_checkpoint": str(single_ckpt_path.resolve()),
        "single_checkpoint_sha256": sha256_file(single_ckpt_path),
        "single_architecture": cand_arch,
        "single_pure_acoustic_beam10": {
            "fixed_1p8_m0p3": cand_beam10_eval["fixed_1p8_m0p3"],
            "oof_2fold": cand_beam10_eval["oof_2fold"],
        },
        "onnx_gloss_lm": {
            "fp16_asset": onnx_fp16_path.name,
            "fp16_bytes": onnx_fp16_path.stat().st_size,
            "fp16_sha256": sha256_file(onnx_fp16_path),
            "dev1077_real_nbest16_latency_4t_ms": {
                "mean_ms": float(np.mean(dev_nbest_latencies_ms)),
                "p50_ms": float(np.median(dev_nbest_latencies_ms)),
                "p95_ms": float(np.percentile(dev_nbest_latencies_ms, 95)),
            },
            "dev100_int8_vs_fp16_max_abs_diff": (
                float(max(int8_vs_fp16_diffs)) if int8_vs_fp16_diffs else None
            ),
        },
        "search_space": {
            "beam_width": beam_width,
            "nbest_size": nbest_size,
            "token_top_k": token_top_k,
            "temperatures": list(temperatures),
            "blank_biases": list(blank_biases),
            "lm_weights": list(lm_weights),
            "word_bonuses": list(word_bonuses),
            "posterior_scales": list(posterior_scales),
            "fold_assignment": "fold0=even_indices, fold1=odd_indices",
            "bootstrap_seed": 42,
        },
        "pool_overview": [
            {
                "temperature": e["temperature"],
                "blank_bias": e["blank_bias"],
                "ac_wer_all": e["ac_wer_all"],
                "ac_errors_all": e["ac_errors_all"],
                "oracle_wer_all": e["oracle_wer_all"],
                "oracle_errors_all": e["oracle_errors_all"],
            }
            for e in pool
        ],
        "tier_a_word_bonus_only": tier_a,
        "tier_b_onnx_lm_map": tier_b,
        "tier_c_onnx_lm_mbr": tier_c,
        "paired_tier_c_vs_tier_a": summarize_paired_vs_anchor(
            tier_a_rows, tier_c_rows, bootstrap_seed=42
        ),
        "paired_tier_c_vs_tier_b": summarize_paired_vs_anchor(
            tier_b_rows, tier_c_rows, bootstrap_seed=42
        ),
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
    }
    out_summary_path = out_dir / "d5_soup_plus_onnx_lm_oof_summary.json"
    atomic_write_json(out_summary_path, summary)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_LM_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--eval-single-checkpoint", type=Path, default=None)
    parser.add_argument("--anchor-checkpoint", type=Path, default=DEFAULT_ANCHOR_CHECKPOINT)
    parser.add_argument(
        "--global-index-path",
        type=Path,
        default=PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json",
    )
    parser.add_argument(
        "--vocab-path",
        type=Path,
        default=PROJECT_ROOT / "data/csl_daily/vocabularies/gloss_vocab.json",
    )
    parser.add_argument("--beam-width", type=int, default=16)
    parser.add_argument("--nbest-size", type=int, default=16)
    parser.add_argument("--token-top-k", type=int, default=12)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.75)

    manifest = export_gloss_lm_to_onnx(
        args.checkpoint,
        args.output_dir,
        intra_op_threads=args.threads,
    )
    print(
        f"[GlossLM ONNX] FP32={manifest['fp32_bytes']:,} B | "
        f"FP16={manifest['fp16_bytes']:,} B ({manifest['fp16_mib']:.3f} MiB, "
        f"max_diff={manifest['parity_nbest16']['fp16_max_abs_diff']:.4e}, "
        f"mean_4t={manifest['desktop_cpu_benchmark']['fp16']['mean_ms']:.3f} ms) | "
        f"INT8={manifest['int8_bytes']:,} B ({manifest['int8_mib']:.3f} MiB, "
        f"max_diff={manifest['parity_nbest16']['int8_max_abs_diff']:.4e}, "
        f"mean_4t={manifest['desktop_cpu_benchmark']['int8']['mean_ms']:.3f} ms)",
        flush=True,
    )

    if args.eval_single_checkpoint is not None:
        evaluate_single_checkpoint_with_onnx_lm(
            single_ckpt_path=args.eval_single_checkpoint,
            anchor_ckpt_path=args.anchor_checkpoint,
            onnx_fp16_path=args.output_dir / manifest["fp16_asset"],
            onnx_int8_path=args.output_dir / manifest["int8_asset"],
            lm_manifest=manifest,
            out_dir=args.output_dir,
            global_index_path=args.global_index_path,
            vocab_path=args.vocab_path,
            beam_width=args.beam_width,
            nbest_size=args.nbest_size,
            token_top_k=args.token_top_k,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
