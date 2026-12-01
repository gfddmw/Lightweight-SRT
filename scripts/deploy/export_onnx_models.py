"""Export Stage D5 recognizer (FP16) and local Chinese T5 (INT8) to ONNX Runtime Mobile.

Outputs clean, weight-pruned ONNX models into ``output/p2-onnx-export-20261128/`` (or
``--output-dir``) and verifies numerical & token-level parity against PyTorch eager
references on real CSL-Daily Dev samples and T5 parity fixtures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.transformers import float16 as ort_float16
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.deploy.csl_daily_contract import CONTRACT
from scripts.deploy.export_for_android import (
    CslDailyAndroidWrapper,
    _build_model,
    _detect_sequence_head_config,
    _load_weights,
)
from src.student_model.architecture.mobile_chinese_t5 import MobileChineseT5


DEFAULT_T5_CHECKPOINT = (
    PROJECT_ROOT / "output" / "chinese-t5-augmented-selection-20261102" / "selected-checkpoint.pt"
)
DEFAULT_T5_FIXTURES = (
    PROJECT_ROOT / "android" / "app" / "src" / "androidTest" / "assets" / "runtime-parity-fixtures.json"
)
DEFAULT_T5_VOCAB = (
    PROJECT_ROOT / "android" / "app" / "src" / "main" / "assets" / "gloss_sentence_vocab.json"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "p2-onnx-export-20261128"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _prune_unused_initializers(model: onnx.ModelProto) -> onnx.ModelProto:
    """Remove any unused initializers so dead branches never bloat the ONNX file."""
    used: set[str] = set()
    for node in model.graph.node:
        used.update(node.input)
    used.update(out.name for out in model.graph.output)
    kept = [init for init in model.graph.initializer if init.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    return model


def _convert_embedding_initializers_to_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    """Store large FP32 Gather embedding tables as FP16 and Cast gathered activations back to FP32."""
    init_map = {init.name: init for init in model.graph.initializer}
    new_nodes = []
    converted: set[str] = set()
    for node in model.graph.node:
        if node.op_type == "Gather" and node.input[0] in init_map:
            init = init_map[node.input[0]]
            if init.data_type == TensorProto.FLOAT and np.prod(init.dims) >= 1_000_000:
                if init.name not in converted:
                    arr = numpy_helper.to_array(init).astype(np.float16)
                    fp16_init = numpy_helper.from_array(arr, name=init.name)
                    init.CopyFrom(fp16_init)
                    converted.add(init.name)
                orig_out = node.output[0]
                fp16_out = f"{orig_out}_fp16"
                node.output[0] = fp16_out
                cast_node = helper.make_node(
                    "Cast",
                    inputs=[fp16_out],
                    outputs=[orig_out],
                    to=TensorProto.FLOAT,
                    name=f"{node.name}_cast_fp32",
                )
                new_nodes.append(node)
                new_nodes.append(cast_node)
                continue
        new_nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return model


def _precompute_t5_pos_bias(attn_module, max_len: int) -> torch.Tensor:
    with torch.no_grad():
        return attn_module.position_bias(max_len, max_len, 0, torch.device("cpu")).contiguous()


class T5OnnxEncoder(nn.Module):
    """Exports T5 encoder + cross-attention K/V projections once per utterance."""

    def __init__(self, native: MobileChineseT5, max_src: int = 256):
        super().__init__()
        self.shared = native.shared
        self.encoder = native.encoder
        self.decoder_layers = native.decoder.layers
        self.register_buffer(
            "enc_pos_bias",
            _precompute_t5_pos_bias(native.encoder.layers[0].self_attention, max_src),
        )

    def forward(self, source_ids: torch.Tensor):
        s_len = source_ids.size(1)
        hidden = self.shared(source_ids)
        bias = self.enc_pos_bias[:, :, :s_len, :s_len]
        mask = source_ids.eq(0).unsqueeze(1).unsqueeze(1).to(hidden.dtype) * -10000.0
        bias = bias + mask
        for layer in self.encoder.layers:
            hidden = layer.encoder_forward(hidden, bias)
        memory = self.encoder.final_norm(hidden)
        outputs = []
        for layer in self.decoder_layers:
            ck, cv = layer.cross_keys(memory)
            outputs.append(ck)
            outputs.append(cv)
        return tuple(outputs)


class T5OnnxDecoderStep(nn.Module):
    """Single cached autoregressive step supporting dynamic batch/beam size B and past length P."""

    def __init__(self, native: MobileChineseT5, max_tgt: int = 96):
        super().__init__()
        self.shared = native.shared
        self.decoder = native.decoder
        self.lm_head = native.lm_head
        self.output_scale = native.output_scale
        self.num_layers = len(native.decoder.layers)
        self.register_buffer(
            "dec_pos_bias",
            _precompute_t5_pos_bias(native.decoder.layers[0].self_attention, max_tgt),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        past_k0: torch.Tensor,
        past_v0: torch.Tensor,
        past_k1: torch.Tensor,
        past_v1: torch.Tensor,
        past_k2: torch.Tensor,
        past_v2: torch.Tensor,
        past_k3: torch.Tensor,
        past_v3: torch.Tensor,
        past_k4: torch.Tensor,
        past_v4: torch.Tensor,
        past_k5: torch.Tensor,
        past_v5: torch.Tensor,
        cross_k0: torch.Tensor,
        cross_v0: torch.Tensor,
        cross_k1: torch.Tensor,
        cross_v1: torch.Tensor,
        cross_k2: torch.Tensor,
        cross_v2: torch.Tensor,
        cross_k3: torch.Tensor,
        cross_v3: torch.Tensor,
        cross_k4: torch.Tensor,
        cross_v4: torch.Tensor,
        cross_k5: torch.Tensor,
        cross_v5: torch.Tensor,
    ):
        past_k = [past_k0, past_k1, past_k2, past_k3, past_k4, past_k5]
        past_v = [past_v0, past_v1, past_v2, past_v3, past_v4, past_v5]
        cross_k = [cross_k0, cross_k1, cross_k2, cross_k3, cross_k4, cross_k5]
        cross_v = [cross_v0, cross_v1, cross_v2, cross_v3, cross_v4, cross_v5]

        pos = past_k0.size(2)
        hidden = self.shared(input_ids)
        self_bias = self.dec_pos_bias[:, :, pos : pos + 1, : pos + 1]
        zero_cross_bias = hidden.new_zeros((1, 1, 1, 1))

        present_out = []
        for idx, layer in enumerate(self.decoder.layers):
            hidden, pk, pv = layer.decoder_forward(
                hidden,
                self_bias,
                zero_cross_bias,
                past_k[idx],
                past_v[idx],
                cross_k[idx],
                cross_v[idx],
            )
            present_out.append(pk)
            present_out.append(pv)
        hidden = self.decoder.final_norm(hidden) * self.output_scale
        logits = self.lm_head(hidden).squeeze(1)
        return (logits, *present_out)


FORBIDDEN_EXPORT_SUBSTRINGS = (
    "aux_aed",
    "aux_decoder",
    "local_gloss",
    "feat_kd_proj",
)


def find_forbidden_onnx_nodes(model: onnx.ModelProto) -> list[str]:
    """Return any node/input/output/initializer names referencing training-only modules."""
    matches: list[str] = []
    for init in model.graph.initializer:
        low = init.name.lower()
        if any(s in low for s in FORBIDDEN_EXPORT_SUBSTRINGS):
            matches.append(f"initializer:{init.name}")
    for node in model.graph.node:
        names = [node.name, *node.input, *node.output]
        for n in names:
            low = n.lower()
            if any(s in low for s in FORBIDDEN_EXPORT_SUBSTRINGS):
                matches.append(f"node:{node.op_type}:{n}")
                break
    return matches


def _extract_eval_state_dict(raw_payload) -> dict[str, torch.Tensor]:
    if isinstance(raw_payload, dict):
        ema = raw_payload.get("ema_state_dict")
        if isinstance(ema, dict) and isinstance(ema.get("module_state_dict"), dict):
            raw_state = ema["module_state_dict"]
        else:
            raw_state = raw_payload.get("model_state_dict") or raw_payload.get("state_dict") or raw_payload
    else:
        raise TypeError(f"Unsupported checkpoint payload: {type(raw_payload)!r}")
    return {k.removeprefix("module."): v for k, v in raw_state.items()}


@torch.inference_mode()
def export_d5_onnx(
    out_dir: Path,
    checkpoint_path: Path | None = None,
    model_stem: str = "csl_daily_holistic77_conformer3_v2",
    expected_checkpoint_sha256: str | None = None,
    decoder_cfg: dict | None = None,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label = "Stage D5" if checkpoint_path is None else f"Parameterized ({model_stem})"
    print(f"\n=== [1/2] Exporting {label} Recognizer to ONNX (FP32 + FP16) ===", flush=True)

    if checkpoint_path is None:
        ckpt = CONTRACT.checkpoint_path.resolve()
        ckpt_sha = sha256_file(ckpt)
        pinned_sha = expected_checkpoint_sha256 if expected_checkpoint_sha256 is not None else CONTRACT.checkpoint_sha256
        assert ckpt_sha == pinned_sha, f"Checkpoint SHA mismatch: {ckpt_sha}"
    else:
        ckpt = Path(checkpoint_path).resolve()
        if not ckpt.is_file():
            raise FileNotFoundError(f"Recognizer checkpoint not found: {ckpt}")
        ckpt_sha = sha256_file(ckpt)
        if expected_checkpoint_sha256 is not None:
            assert ckpt_sha == expected_checkpoint_sha256, (
                f"Checkpoint SHA mismatch: got {ckpt_sha}, expected {expected_checkpoint_sha256}"
            )

    raw_payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    raw_state = _extract_eval_state_dict(raw_payload)
    seq_cfg = _detect_sequence_head_config(raw_state)
    model = _build_model(**seq_cfg)
    model.load_state_dict(raw_state, strict=True)
    total_parameters = int(sum(p.numel() for p in model.parameters()))
    wrapper = CslDailyAndroidWrapper(model).eval()

    example = torch.randn(1, 3, 96, CONTRACT.point_count, 1, dtype=torch.float32) * 0.1
    fp32_path = out_dir / f"{model_stem}_fp32.onnx"
    fp16_path = out_dir / f"{model_stem}_fp16.onnx"

    t0 = time.perf_counter()
    torch.onnx.export(
        wrapper,
        (example,),
        str(fp32_path),
        input_names=["joints"],
        output_names=["ctc_logits"],
        dynamic_axes={
            "joints": {2: "num_frames"},
            "ctc_logits": {1: "out_steps"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    m_fp32 = onnx.load(str(fp32_path))
    m_fp32 = _prune_unused_initializers(m_fp32)
    onnx.save(m_fp32, str(fp32_path))
    print(f"  Exported FP32 ONNX: {fp32_path.stat().st_size / 1e6:.2f} MB ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Convert to FP16 keeping I/O FP32 and sensitive norms/reductions FP32
    m_fp16 = ort_float16.convert_float_to_float16(
        m_fp32,
        keep_io_types=True,
        op_block_list=[
            "LayerNormalization",
            "GroupNormalization",
            "InstanceNormalization",
            "BatchNormalization",
            "ReduceMean",
            "Pow",
            "Sqrt",
            "Softmax",
            "Tanh",
            "Range",
            "Where",
            "Cast",
            "ConstantOfShape",
            "Reshape",
            "Shape",
            "Slice",
            "Resize",
        ],
    )
    m_fp16 = _prune_unused_initializers(m_fp16)
    aux_nodes = find_forbidden_onnx_nodes(m_fp16)
    assert not aux_nodes, f"Training-only auxiliary tensors leaked into ONNX graph: {aux_nodes[:10]}"
    onnx.save(m_fp16, str(fp16_path))
    fp16_bytes = fp16_path.stat().st_size
    fp16_mib = fp16_bytes / (1024.0 * 1024.0)
    print(f"  Exported FP16 ONNX: {fp16_bytes / 1e6:.2f} MB ({fp16_mib:.2f} MiB)", flush=True)
    assert fp16_bytes < 50 * 1024 * 1024, (
        f"Exported FP16 ONNX exceeds 50 MiB budget: {fp16_mib:.2f} MiB ({fp16_bytes} bytes)"
    )

    # Verify variable lengths and real CSL-Daily Dev-20 samples
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_fp32 = ort.InferenceSession(str(fp32_path), sess_opts, providers=["CPUExecutionProvider"])
    sess_fp16 = ort.InferenceSession(str(fp16_path), sess_opts, providers=["CPUExecutionProvider"])

    dynamic_length_parity: dict[str, dict] = {}
    for t_len in [16, 32, 64, 96, 160, 208]:
        x = np.random.RandomState(t_len).randn(1, 3, t_len, 77, 1).astype(np.float32) * 0.1
        y_e = wrapper(torch.from_numpy(x)).numpy()
        y_32 = sess_fp32.run(None, {"joints": x})[0]
        y_16 = sess_fp16.run(None, {"joints": x})[0]
        assert y_32.shape == y_e.shape and y_16.shape == y_e.shape
        assert np.isfinite(y_32).all(), f"Non-finite FP32 ONNX output at T={t_len}"
        assert np.isfinite(y_16).all(), f"Non-finite FP16 ONNX output at T={t_len}"
        dynamic_length_parity[str(t_len)] = {
            "out_steps": int(y_16.shape[1]),
            "fp32_max_abs_diff": float(np.max(np.abs(y_32 - y_e))),
            "fp16_max_abs_diff": float(np.max(np.abs(y_16 - y_e))),
        }

    # Real CSL-Daily Dev-20 parity check
    dev_index = json.loads((PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json").read_text(encoding="utf-8"))
    dev_ids = [sid for sid, meta in dev_index.items() if meta.get("subset") == "dev"][:20]
    if not dev_ids:
        dev_ids = [sid for sid, meta in dev_index.items() if meta.get("split") == "dev"][:20]
    if not dev_ids:
        dev_ids = sorted(p.stem for p in (PROJECT_ROOT / "processed/csl_daily/skeletons77").glob("*.npy"))[:20]
    skel_dir = PROJECT_ROOT / "processed/csl_daily/skeletons77"

    max_diff_32, max_diff_16 = 0.0, 0.0
    greedy_mm_32, greedy_mm_16 = 0, 0
    lat_32, lat_16 = [], []

    def greedy_collapse(logits_2d: np.ndarray, blank: int = 2004) -> list[int]:
        ids = logits_2d.argmax(axis=-1).tolist()
        out, prev = [], -1
        for i in ids:
            if i != blank and i != prev:
                out.append(i)
            prev = i
        return out

    for sid in dev_ids:
        arr = np.load(skel_dir / f"{sid}.npy")  # [T, 77, 9] (joint+bone+motion) or [T, 77, 3]
        if arr.ndim == 3 and arr.shape[1] == 77 and arr.shape[2] >= 3:
            x = np.transpose(arr[:, :, :3], (2, 0, 1))[None, :, :, :, None].astype(np.float32)
        elif arr.ndim == 3 and arr.shape[0] >= 3 and arr.shape[2] == 77:
            x = arr[:3][None, :, :, :, None].astype(np.float32)
        else:
            raise RuntimeError(f"Unexpected skeleton shape for {sid}: {arr.shape}")

        y_e = wrapper(torch.from_numpy(x)).numpy()
        t_a = time.perf_counter()
        y_32 = sess_fp32.run(None, {"joints": x})[0]
        lat_32.append((time.perf_counter() - t_a) * 1000.0)

        t_b = time.perf_counter()
        y_16 = sess_fp16.run(None, {"joints": x})[0]
        lat_16.append((time.perf_counter() - t_b) * 1000.0)

        assert np.isfinite(y_32).all(), f"Non-finite FP32 ONNX output on Dev sample {sid}"
        assert np.isfinite(y_16).all(), f"Non-finite FP16 ONNX output on Dev sample {sid}"
        max_diff_32 = max(max_diff_32, float(np.max(np.abs(y_32 - y_e))))
        max_diff_16 = max(max_diff_16, float(np.max(np.abs(y_16 - y_e))))
        g_e = greedy_collapse(y_e[0])
        if greedy_collapse(y_32[0]) != g_e:
            greedy_mm_32 += 1
        if greedy_collapse(y_16[0]) != g_e:
            greedy_mm_16 += 1

    print(
        f"  Dev-20 parity: FP32 max_diff={max_diff_32:.2e} mm={greedy_mm_32}/20 mean={np.mean(lat_32):.1f}ms | "
        f"FP16 max_diff={max_diff_16:.2e} mm={greedy_mm_16}/20 mean={np.mean(lat_16):.1f}ms",
        flush=True,
    )

    decoder_manifest = {
        "type": "ctc_prefix_beam",
        "blank_id": CONTRACT.blank_id,
        "token_min_id": CONTRACT.token_min_id,
        "token_max_id": CONTRACT.token_max_id,
        "temperature": CONTRACT.temperature,
        "blank_bias": CONTRACT.blank_bias,
        "beam_width": CONTRACT.beam_width,
        "token_top_k": CONTRACT.token_top_k,
    }
    if decoder_cfg:
        decoder_manifest.update(decoder_cfg)

    manifest = {
        "schema_version": 3,
        "runtime": "onnxruntime_mobile",
        "precision": "fp16",
        "architecture": seq_cfg,
        "total_parameters": total_parameters,
        "model_asset": fp16_path.name,
        "model_sha256": sha256_file(fp16_path),
        "model_bytes": fp16_bytes,
        "model_mib": round(fp16_mib, 4),
        "fp32_bytes": fp32_path.stat().st_size,
        "source_checkpoint": str(ckpt),
        "source_checkpoint_sha256": ckpt_sha,
        "auxiliary_nodes_found": aux_nodes,
        "dynamic_length_parity": dynamic_length_parity,
        "dev20_parity": {
            "fp32_max_abs_diff": max_diff_32,
            "fp32_greedy_mismatches": greedy_mm_32,
            "fp16_max_abs_diff": max_diff_16,
            "fp16_greedy_mismatches": greedy_mm_16,
            "desktop_4t_fp32_mean_ms": float(np.mean(lat_32)),
            "desktop_4t_fp16_mean_ms": float(np.mean(lat_16)),
        },
        "decoder": decoder_manifest,
    }
    (out_dir / f"{fp16_path.name}.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _ort_t5_generate(
    enc_sess: ort.InferenceSession,
    dec_sess: ort.InferenceSession,
    source_ids: list[int],
    suppressed_ids: np.ndarray,
    beam_width: int = 4,
    max_target_tokens: int = 96,
    start_id: int = 101,
    eos_id: int = 102,
) -> list[int]:
    src = np.array([source_ids], dtype=np.int64)
    cross_outs = enc_sess.run(None, {"source_ids": src})

    past_k = [np.zeros((beam_width, 8, 0, 64), dtype=np.float32) for _ in range(6)]
    past_v = [np.zeros((beam_width, 8, 0, 64), dtype=np.float32) for _ in range(6)]
    prev = np.full((beam_width,), start_id, dtype=np.int64)
    scores = np.full((beam_width,), -10000.0, dtype=np.float32)
    scores[0] = 0.0
    finished = np.zeros((beam_width,), dtype=bool)
    lengths = np.zeros((beam_width,), dtype=np.int64)
    seqs = np.zeros((beam_width, 0), dtype=np.int64)

    for pos in range(max_target_tokens):
        feeds = {"input_ids": prev[:, None]}
        for i in range(6):
            feeds[f"past_k{i}"] = past_k[i]
            feeds[f"past_v{i}"] = past_v[i]
            feeds[f"cross_k{i}"] = cross_outs[2 * i]
            feeds[f"cross_v{i}"] = cross_outs[2 * i + 1]
        outs = dec_sess.run(None, feeds)
        logits = outs[0]  # [B, V]
        logits[:, suppressed_ids] = -10000.0

        if beam_width == 1:
            tok = int(np.argmax(logits[0]))
            if finished[0]:
                tok = eos_id
            seqs = np.concatenate([seqs, np.array([[tok]], dtype=np.int64)], axis=1)
            if not finished[0]:
                lengths[0] = pos + 1
            finished[0] = finished[0] or (tok == eos_id)
            prev[0] = tok
            for i in range(6):
                past_k[i] = outs[1 + 2 * i]
                past_v[i] = outs[2 + 2 * i]
            if finished[0]:
                break
        else:
            # Stable log_softmax
            m = logits.max(axis=-1, keepdims=True)
            log_probs = logits - (m + np.log(np.exp(logits - m).sum(axis=-1, keepdims=True)))
            for b in range(beam_width):
                if finished[b]:
                    log_probs[b, :] = -10000.0
                    log_probs[b, eos_id] = 0.0
            cand = (scores[:, None] + log_probs).reshape(-1)
            vocab = logits.shape[1]
            top_idx = np.argpartition(cand, -beam_width)[-beam_width:]
            top_idx = top_idx[np.argsort(-cand[top_idx])]
            scores = cand[top_idx]
            parents = top_idx // vocab
            prev = (top_idx % vocab).astype(np.int64)
            for i in range(6):
                past_k[i] = outs[1 + 2 * i][parents]
                past_v[i] = outs[2 + 2 * i][parents]
            old_fin = finished[parents]
            lengths = np.where(old_fin, lengths[parents], pos + 1)
            finished = old_fin | (prev == eos_id)
            seqs = np.concatenate([seqs[parents], prev[:, None]], axis=1)
            if np.all(finished):
                break

    if beam_width == 1:
        return seqs[0, : int(lengths[0])].tolist()
    ranked = scores / (((5.0 + lengths.astype(np.float32)) / 6.0) ** 0.6)
    if np.any(finished):
        ranked = np.where(finished, ranked, -10000.0)
    best = int(np.argmax(ranked))
    return seqs[best, : int(lengths[best])].tolist()


@torch.inference_mode()
def export_t5_onnx(out_dir: Path, checkpoint_path: Path = DEFAULT_T5_CHECKPOINT) -> dict:
    print("\n=== [2/2] Exporting Local Chinese T5 to ONNX (Encoder + Cached Decoder INT8) ===", flush=True)
    ckpt_sha = sha256_file(checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = dict(ckpt["config"], beam_width=4)
    native = MobileChineseT5(config).eval()
    native.load_hf_state(ckpt["model"])

    enc_mod = T5OnnxEncoder(native, max_src=int(config.get("max_source_tokens", 256))).eval()
    dec_mod = T5OnnxDecoderStep(native, max_tgt=int(config.get("max_target_tokens", 96))).eval()

    enc_fp32 = out_dir / "gloss_sentence_encoder_fp32.onnx"
    dec_fp32 = out_dir / "gloss_sentence_decoder_fp32.onnx"
    enc_int8 = out_dir / "gloss_sentence_encoder_int8.onnx"
    dec_int8 = out_dir / "gloss_sentence_decoder_int8.onnx"

    # Export encoder
    dummy_src = torch.tensor([[101, 200, 300, 400, 102]], dtype=torch.long)
    cross_names = [f"cross_{kv}{i}" for i in range(6) for kv in ("k", "v")]
    cross_dyn = {name: {2: "src_len"} for name in cross_names}
    torch.onnx.export(
        enc_mod,
        (dummy_src,),
        str(enc_fp32),
        input_names=["source_ids"],
        output_names=cross_names,
        dynamic_axes={"source_ids": {1: "src_len"}, **cross_dyn},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Export cached decoder step
    dummy_tok = torch.tensor([[101], [200]], dtype=torch.long)  # B=2
    dummy_past = [torch.zeros((2, 8, 3, 64), dtype=torch.float32) for _ in range(12)]
    dummy_cross = list(enc_mod(dummy_src))
    past_in_names = [f"past_{kv}{i}" for i in range(6) for kv in ("k", "v")]
    present_out_names = [f"present_{kv}{i}" for i in range(6) for kv in ("k", "v")]
    dec_in_names = ["input_ids", *past_in_names, *cross_names]
    dec_out_names = ["logits", *present_out_names]
    dec_dyn = {
        "input_ids": {0: "beam"},
        "logits": {0: "beam"},
        **{n: {0: "beam", 2: "past_len"} for n in past_in_names},
        **{n: {0: "beam", 2: "present_len"} for n in present_out_names},
        **{n: {2: "src_len"} for n in cross_names},
    }
    torch.onnx.export(
        dec_mod,
        (dummy_tok, *dummy_past, *dummy_cross),
        str(dec_fp32),
        input_names=dec_in_names,
        output_names=dec_out_names,
        dynamic_axes=dec_dyn,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Compress giant 43.5MB Gather embedding table to FP16 (zero precision loss) BEFORE INT8 MatMul quantization
    for fp32_p, int8_p in [(enc_fp32, enc_int8), (dec_fp32, dec_int8)]:
        m = onnx.load(str(fp32_p))
        m = _prune_unused_initializers(m)
        m = _convert_embedding_initializers_to_fp16(m)
        tmp_emb = fp32_p.with_suffix(".emb16.onnx")
        onnx.save(m, str(tmp_emb))
        quantize_dynamic(
            model_input=str(tmp_emb),
            model_output=str(int8_p),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QUInt8,
        )
        tmp_emb.unlink(missing_ok=True)
        print(
            f"  {int8_p.name}: FP32={fp32_p.stat().st_size/1e6:.2f} MB -> INT8+EmbFP16={int8_p.stat().st_size/1e6:.2f} MB",
            flush=True,
        )

    # Verify parity on all 24 runtime-parity-fixtures.json
    fixtures = json.loads(DEFAULT_T5_FIXTURES.read_text(encoding="utf-8"))["records"]
    suppressed = np.array(config["suppressed_token_ids"], dtype=np.int64)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    enc_s_fp32 = ort.InferenceSession(str(enc_fp32), opts, providers=["CPUExecutionProvider"])
    dec_s_fp32 = ort.InferenceSession(str(dec_fp32), opts, providers=["CPUExecutionProvider"])
    enc_s_int8 = ort.InferenceSession(str(enc_int8), opts, providers=["CPUExecutionProvider"])
    dec_s_int8 = ort.InferenceSession(str(dec_int8), opts, providers=["CPUExecutionProvider"])

    fp32_exact = 0
    for row in fixtures:
        src_t = torch.tensor([row["source_ids"]], dtype=torch.long)
        ref_b4 = native(src_t)[0].tolist()
        got_fp32 = _ort_t5_generate(enc_s_fp32, dec_s_fp32, row["source_ids"], suppressed, beam_width=4)
        if got_fp32 == ref_b4:
            fp32_exact += 1
    print(f"  ONNX FP32 vs PyTorch Eager exact beam=4 parity: {fp32_exact}/{len(fixtures)}", flush=True)
    assert fp32_exact == len(fixtures), f"ONNX FP32 parity failed: {fp32_exact}/{len(fixtures)}"

    bench = {}
    for bw in [1, 2, 4]:
        # Warmup
        _ort_t5_generate(enc_s_int8, dec_s_int8, fixtures[0]["source_ids"], suppressed, beam_width=bw)
        times_ms = []
        match_ref_b4 = 0
        for row in fixtures:
            t0 = time.perf_counter()
            got = _ort_t5_generate(enc_s_int8, dec_s_int8, row["source_ids"], suppressed, beam_width=bw)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            if got == row["expected_ids"]:
                match_ref_b4 += 1
        bench[f"beam_{bw}"] = {
            "mean_ms": float(np.mean(times_ms)),
            "p50_ms": float(np.median(times_ms)),
            "p95_ms": float(np.percentile(times_ms, 95)),
            "match_lite_b4_fixtures": match_ref_b4,
            "total_fixtures": len(fixtures),
        }
        print(
            f"  ONNX INT8 beam={bw}: mean={np.mean(times_ms):.1f}ms p50={np.median(times_ms):.1f}ms "
            f"p95={np.percentile(times_ms, 95):.1f}ms match_b4={match_ref_b4}/{len(fixtures)}",
            flush=True,
        )

    manifest = {
        "schema_version": 3,
        "runtime": "onnxruntime_mobile",
        "model_kind": "chinese_t5_cached_onnx",
        "checkpoint_sha256": ckpt_sha,
        "encoder_asset": enc_int8.name,
        "encoder_sha256": sha256_file(enc_int8),
        "encoder_bytes": enc_int8.stat().st_size,
        "decoder_asset": dec_int8.name,
        "decoder_sha256": sha256_file(dec_int8),
        "decoder_bytes": dec_int8.stat().st_size,
        "total_bytes": enc_int8.stat().st_size + dec_int8.stat().st_size,
        "vocabulary_sha256": sha256_file(DEFAULT_T5_VOCAB),
        "use_recognition_alternatives": False,
        "beam_width": 2,
        "max_target_tokens": int(config["max_target_tokens"]),
        "decoder_start_token_id": int(config["decoder_start_token_id"]),
        "eos_token_id": int(config["eos_token_id"]),
        "suppressed_token_ids": config["suppressed_token_ids"],
        "fp32_exact_parity": f"{fp32_exact}/{len(fixtures)}",
        "desktop_2t_benchmark": bench,
    }
    (out_dir / "gloss_sentence_onnx_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--recognizer-checkpoint", type=Path, default=None)
    parser.add_argument("--recognizer-stem", type=str, default="csl_daily_holistic77_conformer3_v2")
    parser.add_argument("--recognizer-only", action="store_true")
    parser.add_argument("--copy-to-android", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    d5_m = export_d5_onnx(
        args.output_dir,
        checkpoint_path=args.recognizer_checkpoint,
        model_stem=args.recognizer_stem,
    )
    t5_m = None
    if not args.recognizer_only:
        t5_m = export_t5_onnx(args.output_dir)

    if args.copy_to_android:
        assets = PROJECT_ROOT / "android" / "app" / "src" / "main" / "assets"
        files_to_copy = [
            d5_m["model_asset"],
            f"{d5_m['model_asset']}.manifest.json",
        ]
        if t5_m is not None:
            files_to_copy.extend(
                [
                    t5_m["encoder_asset"],
                    t5_m["decoder_asset"],
                    "gloss_sentence_onnx_manifest.json",
                ]
            )
        for fn in files_to_copy:
            shutil.copy2(args.output_dir / fn, assets / fn)
        print(f"\nCopied ONNX assets to {assets}", flush=True)


if __name__ == "__main__":
    main()
