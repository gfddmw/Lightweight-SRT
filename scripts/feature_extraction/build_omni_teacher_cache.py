#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build offline cross-modal Omni-Teacher cache (D6 6-Model MediaPipe Ensemble +
MSKA Fused HRNet-W48 + SlowFastSign RGB) and schema_version=2 Train-only N-best
sequence KD cache.

Strict invariants:
- ZERO TEST LEAKAGE: Only ``train`` (18,401) + ``dev`` (1,077) = 19,478 clips are
  read or written to the frame cache (``subset="train_dev"``); ``sequence_cache.json``
  strictly covers ONLY ``train`` (18,401). Any ``subset == "test"`` ID raises immediately.
- Laptop low-RAM & VRAM discipline (RTX 4060 Laptop):
  ``torch.set_num_threads(1)``, ``num_workers=0``, ``cache_limit=0``,
  ``cuda_memory_fraction=0.75``, chunked streaming (default 512 clips/chunk),
  one D6 model on CUDA at a time with FP16 autocast -> ``torch.cuda.empty_cache()``.
- Crash-resilient ``--resume`` via atomic ``.npy`` saves and append-only ``records.jsonl``.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluation.run_trajectory_soup import build_cslt_model_from_state
from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.common.sequence_kd_cache import (
    load_sequence_kd_cache,
    make_sequence_record,
    validate_sequence_record,
)
from src.common.teacher_cache import (
    atomic_save_npy,
    atomic_write_json,
    ctc_greedy_decode,
    edit_distance,
    git_provenance,
    manifest_sha256,
    sha256_file,
    validate_cache_for_training,
    validate_mska_global_index,
)
from src.student_model.evaluate_cslt import prepare_evaluation_input
from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_decode


NUM_CLASSES = 2005
BLANK_ID = 2004
FEATURE_DIM = 1536  # 512 (MSKA L2-norm) + 1024 (SlowFastSign L2-norm)
W_D6 = 0.20
W_MSKA = 0.35
W_SFS = 0.45
T_MSKA = 1.0
T_SFS = 1.0
SFS_LSE_SHIFT = 0.5
D6_MSKA_SMOOTH3_SIDE = 0.15
FUSION_BLANK_BIAS = -1.9
MAX_DEV_BEAM_WER = 26.0

# Stage D7-v2 Pure-Skeleton Born-Again mode (ProbMix 0.35*D6 + 0.65*MSKA(T=1.5), zero RGB, zero blank bias)
PURE_SKELETON_FEATURE_DIM = 512
PURE_SKELETON_W_D6 = 0.35
PURE_SKELETON_W_MSKA = 0.65
PURE_SKELETON_T_MSKA = 1.5
PURE_SKELETON_MAX_DEV_BEAM_WER = 29.0
SUPPORTED_MODES = ("omni", "pure_skeleton")

DEFAULT_GLOBAL_INDEX = PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json"
DEFAULT_VOCAB_PATH = PROJECT_ROOT / "data/csl_daily/vocabularies/gloss_vocab.json"
DEFAULT_SKELETONS77_DIR = PROJECT_ROOT / "processed/csl_daily/skeletons77"
DEFAULT_MSKA_CACHE = PROJECT_ROOT / "processed/csl_daily/mska_teacher_all_fp32_rawlen/fused"
DEFAULT_SFS_CACHE = PROJECT_ROOT / "processed/csl_daily/slowfastsign_video_all_fp16"

D6_MEMBER_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "d2v2",
        "checkpoint": "work_dir/CSL/stage_d2v2_conformer_seed42_20261127_v2_lowram/best_model_by_dev_wer.pt",
        "layout": "holistic77",
        "temperature": 1.8,
        "inner_weight": 0.28,
    },
    {
        "name": "d5_soup",
        "checkpoint": "output/stage_d7_p1_d5_trajectory_soup/best_trajectory_soup_bn_recal.pt",
        "layout": "holistic77",
        "temperature": 1.7,
        "inner_weight": 0.28,
    },
    {
        "name": "stage_c",
        "checkpoint": "work_dir/CSL/stage_c_hybrid_kd_seed42_20261126_lowram/best_model_by_dev_wer.pt",
        "layout": "holistic77",
        "temperature": 1.9,
        "inner_weight": 0.12,
    },
    {
        "name": "d3",
        "checkpoint": "work_dir/CSL/stage_d3_stage_c_seed123_20261127_v2_lowram/best_model_by_dev_wer.pt",
        "layout": "holistic77",
        "temperature": 1.9,
        "inner_weight": 0.12,
    },
    {
        "name": "e2",
        "checkpoint": "work_dir/CSL/e2_bilstm_vac_seed42_20261123_lowram/best_model_by_dev_wer.pt",
        "layout": "hand42",
        "temperature": 1.8,
        "inner_weight": 0.06,
    },
    {
        "name": "e0",
        "checkpoint": "work_dir/CSL/local_gloss_20261113/local/best_model_by_dev_wer.pt",
        "layout": "hand42",
        "temperature": 1.0,
        "inner_weight": 0.14,
    },
)

SEQ_DECODE_CONFIG = {
    "beam_width": 8,
    "token_top_k": 12,
    "nbest_size": 8,
    "temperature": 1.0,
    "blank_bias": 0.0,
    "language_model": None,
    "lm_weight": 0.0,
    "word_bonus": 0.0,
    "reference_restriction": False,
    "allowed_token_ids": "lexical-student-ids-4-through-2003-plus-blank2004",
    "probability": "exact-raw-ctc-loss-zero-infinity-false",
}


def align_sequence_2d(arr: np.ndarray, target_len: int) -> np.ndarray:
    """Align a 2D ``[T, C]`` array along time onto ``target_len`` in FP32."""
    if not isinstance(target_len, (int, np.integer)) or int(target_len) <= 0:
        raise ValueError(f"target_len must be a positive integer, got {target_len!r}")
    target_len = int(target_len)
    arr_f32 = np.asarray(arr, dtype=np.float32)
    if arr_f32.ndim != 2 or arr_f32.shape[0] <= 0 or arr_f32.shape[1] <= 0:
        raise ValueError(f"Expected non-empty 2D array [T, C], got shape {arr_f32.shape}")
    if not np.isfinite(arr_f32).all():
        raise ValueError("Input array contains non-finite values")
    if arr_f32.shape[0] == target_len:
        return arr_f32
    tensor = torch.from_numpy(np.ascontiguousarray(arr_f32)).transpose(0, 1).unsqueeze(0)
    aligned = (
        F.interpolate(tensor, size=target_len, mode="linear", align_corners=False)
        .squeeze(0)
        .transpose(0, 1)
        .contiguous()
        .numpy()
    )
    if not np.isfinite(aligned).all():
        raise ValueError("Aligned array contains non-finite values")
    return aligned


def temporal_shift_lse_logprobs(log_probs: np.ndarray, shift: float = 0.5) -> np.ndarray:
    """Shift a normalized log-prob sequence left by ``shift in [0, 1]`` via log-sum-exp."""
    if not (0.0 <= float(shift) <= 1.0):
        raise ValueError(f"shift must lie in [0, 1], got {shift!r}")
    lp = torch.from_numpy(np.ascontiguousarray(log_probs, dtype=np.float32))
    if shift == 0.0 or lp.shape[0] <= 1:
        return lp.numpy()
    lp_next = torch.cat([lp[1:], lp[-1:]], dim=0)
    if shift == 1.0:
        return lp_next.numpy()
    shifted = torch.logaddexp(
        lp + math.log(1.0 - float(shift)),
        lp_next + math.log(float(shift)),
    )
    return F.log_softmax(shifted, dim=-1).numpy().astype(np.float32, copy=False)


def temporal_smooth3_lse_logprobs(log_probs: np.ndarray, side_weight: float = 0.15) -> np.ndarray:
    """3-frame probability-space smoothing in log space to prevent +-1 frame CTC spike cancellation."""
    if not (0.0 <= float(side_weight) < 0.5):
        raise ValueError(f"side_weight must lie in [0, 0.5), got {side_weight!r}")
    lp = torch.from_numpy(np.ascontiguousarray(log_probs, dtype=np.float32))
    if side_weight == 0.0 or lp.shape[0] <= 1:
        return lp.numpy()
    lp_prev = torch.cat([lp[:1], lp[:-1]], dim=0)
    lp_next = torch.cat([lp[1:], lp[-1:]], dim=0)
    center = 1.0 - 2.0 * float(side_weight)
    smoothed = torch.logaddexp(
        torch.logaddexp(lp + math.log(center), lp_prev + math.log(float(side_weight))),
        lp_next + math.log(float(side_weight)),
    )
    return F.log_softmax(smoothed, dim=-1).numpy().astype(np.float32, copy=False)


def fuse_multi_teacher_frame_logprobs(
    target_len: int,
    sources: Sequence[tuple[np.ndarray, float, float]],
    *,
    blank_id: int | None = None,
    blank_bias: float = 0.0,
) -> np.ndarray:
    """Fuse multiple ``(logits_2d, temperature, weight)`` sources into normalized FP32 log-probs."""
    if not sources:
        raise ValueError("sources must be non-empty")
    weights: list[float] = []
    temps: list[float] = []
    for _, temp, weight in sources:
        t_val = float(temp)
        w_val = float(weight)
        if not math.isfinite(t_val) or t_val <= 0.0:
            raise ValueError(f"temperature must be finite and positive, got {temp!r}")
        if not math.isfinite(w_val) or w_val <= 0.0:
            raise ValueError(f"weight must be finite and positive, got {weight!r}")
        temps.append(t_val)
        weights.append(w_val)
    total_w = sum(weights)
    if total_w <= 0.0:
        raise ValueError("sum of weights must be positive")
    norm_weights = [w / total_w for w in weights]

    acc: torch.Tensor | None = None
    for (logits_2d, _, _), temp, nw in zip(sources, temps, norm_weights):
        aligned = align_sequence_2d(logits_2d, target_len)
        lp = F.log_softmax(torch.from_numpy(aligned) / temp, dim=-1)
        term = lp * nw
        if acc is None:
            acc = term
        else:
            if acc.shape != term.shape:
                raise ValueError(
                    f"Teacher class dim mismatch: expected {tuple(acc.shape)}, got {tuple(term.shape)}"
                )
            acc = acc + term
    assert acc is not None
    fused_t = F.log_softmax(acc, dim=-1)
    if blank_bias != 0.0:
        if blank_id is None or not (0 <= int(blank_id) < fused_t.shape[-1]):
            raise ValueError(f"Valid blank_id required when blank_bias != 0.0, got {blank_id!r}")
        fused_t = fused_t.clone()
        fused_t[:, int(blank_id)] += float(blank_bias)
        fused_t = F.log_softmax(fused_t, dim=-1)
    fused = fused_t.numpy().astype(np.float32, copy=False)
    if not np.isfinite(fused).all():
        raise ValueError("Fused frame log-probabilities contain non-finite values")
    return fused


def fuse_omni_sample_logprobs(
    target_len: int,
    d6_logprobs: np.ndarray,
    mska_logits: np.ndarray,
    sfs_logits: np.ndarray,
) -> np.ndarray:
    """Apply cross-modal temporal spike alignment (SFS -0.5 shift, D6/MSKA 3-frame LSE) and fuse."""
    d6_aligned = temporal_smooth3_lse_logprobs(
        align_sequence_2d(d6_logprobs, target_len),
        side_weight=D6_MSKA_SMOOTH3_SIDE,
    )
    mska_lp = F.log_softmax(
        torch.from_numpy(align_sequence_2d(mska_logits, target_len)) / T_MSKA, dim=-1
    ).numpy()
    mska_aligned = temporal_smooth3_lse_logprobs(mska_lp, side_weight=D6_MSKA_SMOOTH3_SIDE)
    sfs_lp = F.log_softmax(
        torch.from_numpy(align_sequence_2d(sfs_logits, target_len)) / T_SFS, dim=-1
    ).numpy()
    sfs_aligned = temporal_shift_lse_logprobs(sfs_lp, shift=SFS_LSE_SHIFT)
    return fuse_multi_teacher_frame_logprobs(
        target_len=target_len,
        sources=[
            (d6_aligned, 1.0, W_D6),
            (mska_aligned, 1.0, W_MSKA),
            (sfs_aligned, 1.0, W_SFS),
        ],
        blank_id=BLANK_ID,
        blank_bias=FUSION_BLANK_BIAS,
    )


def fuse_multi_teacher_features(
    target_len: int,
    mska_feat: np.ndarray,
    sfs_feat: np.ndarray,
) -> np.ndarray:
    """Align MSKA [T, 512] and SlowFastSign [T, 1024], L2-normalize each independently, concat to FP16 [T, 1536]."""
    m_aligned = align_sequence_2d(mska_feat, target_len)
    s_aligned = align_sequence_2d(sfs_feat, target_len)
    m_t = torch.from_numpy(m_aligned)
    s_t = torch.from_numpy(s_aligned)
    m_norm = m_t / m_t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    s_norm = s_t / s_t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    fused = torch.cat([m_norm, s_norm], dim=-1).numpy().astype(np.float16)
    if not np.isfinite(fused).all():
        raise ValueError("Fused features contain non-finite values")
    return fused


def fuse_pure_skeleton_logprobs(
    target_len: int,
    d6_logprobs: np.ndarray,
    mska_logits: np.ndarray,
    w_d6: float = PURE_SKELETON_W_D6,
    w_mska: float = PURE_SKELETON_W_MSKA,
    t_mska: float = PURE_SKELETON_T_MSKA,
) -> np.ndarray:
    """Fuse pure-skeleton D6 MediaPipe ensemble and MSKA Fused via exact probability-space mixture.

    Computes ``log(nw_d6 * p_d6 + nw_mska * p_mska(T=t_mska))`` in log space via ``torch.logaddexp``
    with zero blank bias and zero temporal blurring so offset CTC spikes from both skeleton teachers
    are preserved cleanly.
    """
    wd = float(w_d6)
    wm = float(w_mska)
    tm = float(t_mska)
    if not math.isfinite(wd) or wd <= 0.0:
        raise ValueError(f"w_d6 must be finite and positive, got {w_d6!r}")
    if not math.isfinite(wm) or wm <= 0.0:
        raise ValueError(f"w_mska must be finite and positive, got {w_mska!r}")
    if not math.isfinite(tm) or tm <= 0.0:
        raise ValueError(f"t_mska must be finite and positive, got {t_mska!r}")
    total_w = wd + wm
    nw_d6 = wd / total_w
    nw_mska = wm / total_w

    d6_aligned = align_sequence_2d(d6_logprobs, target_len)
    mska_aligned = align_sequence_2d(mska_logits, target_len)
    if d6_aligned.shape != mska_aligned.shape:
        raise ValueError(
            f"Pure-skeleton teacher shape mismatch: d6={d6_aligned.shape} vs mska={mska_aligned.shape}"
        )

    d6_lp = F.log_softmax(torch.from_numpy(d6_aligned), dim=-1)
    mska_lp = F.log_softmax(torch.from_numpy(mska_aligned) / tm, dim=-1)
    mixed = torch.logaddexp(d6_lp + math.log(nw_d6), mska_lp + math.log(nw_mska))
    fused = F.log_softmax(mixed, dim=-1).numpy().astype(np.float32, copy=False)
    if not np.isfinite(fused).all():
        raise ValueError("Pure-skeleton fused log-probabilities contain non-finite values")
    return fused


def normalize_pure_skeleton_features(
    target_len: int,
    mska_feat: np.ndarray,
) -> np.ndarray:
    """Align MSKA [T, 512] skeleton features to ``target_len`` and L2-normalize to FP16 [T, 512]."""
    m_aligned = align_sequence_2d(mska_feat, target_len)
    if m_aligned.shape[1] != PURE_SKELETON_FEATURE_DIM:
        raise ValueError(
            f"Expected {PURE_SKELETON_FEATURE_DIM}-dim MSKA features, got shape {m_aligned.shape}"
        )
    m_t = torch.from_numpy(m_aligned)
    m_norm = (m_t / m_t.norm(dim=-1, keepdim=True).clamp(min=1e-6)).numpy().astype(np.float16)
    if not np.isfinite(m_norm).all():
        raise ValueError("Normalized pure-skeleton features contain non-finite values")
    return m_norm


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _compact_write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(".json.partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _assert_no_test_ids(sample_ids: Sequence[str], global_index: dict[str, dict[str, Any]]) -> None:
    leaked = [
        sid
        for sid in sample_ids
        if sid not in global_index or global_index[sid].get("subset") == "test"
    ]
    if leaked:
        raise RuntimeError(
            f"ZERO-LEAKAGE VIOLATION: refused test/unknown sample IDs (count={len(leaked)}, first={leaked[0]})"
        )


def _load_d6_models_on_cpu(
    member_specs: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load all 6 D6 models into CPU RAM once and collect their SHA-256 provenance."""
    loaded_models: list[dict[str, Any]] = []
    provenance_entries: list[dict[str, Any]] = []
    for spec in member_specs:
        ckpt_path = Path(spec["checkpoint"])
        if not ckpt_path.is_absolute():
            ckpt_path = (PROJECT_ROOT / ckpt_path).resolve()
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"D6 member checkpoint not found: {ckpt_path}")
        ckpt_sha = sha256_file(ckpt_path)
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise TypeError(f"Expected dict checkpoint for {spec['name']}: {ckpt_path}")
        state = payload.get("model_state_dict") or payload.get("state_dict") or payload
        state = {k.removeprefix("module."): v for k, v in state.items()}
        run_metadata = dict(payload.get("run_metadata") or {})
        run_metadata["skeleton_layout"] = spec["layout"]
        model, arch_info = build_cslt_model_from_state(state, run_metadata)
        model.eval().cpu()
        loaded_models.append(
            {
                "name": spec["name"],
                "layout": spec["layout"],
                "temperature": float(spec["temperature"]),
                "inner_weight": float(spec["inner_weight"]),
                "model": model,
                "arch_info": arch_info,
            }
        )
        provenance_entries.append(
            {
                "name": f"d6_{spec['name']}",
                "kind": "d6_student_checkpoint",
                "layout": spec["layout"],
                "temperature": float(spec["temperature"]),
                "inner_weight": float(spec["inner_weight"]),
                "path": str(ckpt_path),
                "sha256": ckpt_sha,
            }
        )
        print(
            f"[D6 Load] {spec['name']:8s} | layout={spec['layout']:10s} | "
            f"T={spec['temperature']:.1f} | w={spec['inner_weight']:.2f} | "
            f"params={arch_info['total_parameters']:,}",
            flush=True,
        )
    return loaded_models, provenance_entries


@torch.inference_mode()
def _infer_d6_chunk_logprobs(
    chunk_ids: Sequence[str],
    loaded_models: Sequence[dict[str, Any]],
    ds_by_layout: dict[str, tuple[CSLTDataset, dict[str, int]]],
    device: torch.device,
    batch_size: int = 8,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Run all 6 D6 models sequentially (1 on CUDA at a time) on ``chunk_ids``."""
    total_inner_w = sum(m["inner_weight"] for m in loaded_models)
    acc: dict[str, torch.Tensor] = {}
    target_lens: dict[str, int] = {}

    use_cuda_fp16 = device.type == "cuda"
    for member in loaded_models:
        layout = member["layout"]
        ds, sid_to_idx = ds_by_layout[layout]
        indices = [sid_to_idx[sid] for sid in chunk_ids]
        loader = DataLoader(
            Subset(ds, indices),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=cslt_collate_fn,
            num_workers=0,
        )
        model = member["model"]
        temp = member["temperature"]
        norm_w = member["inner_weight"] / total_inner_w

        model.to(device).eval()
        try:
            for batch in loader:
                joints, bones, motion, input_lengths, _, _ = prepare_evaluation_input(
                    batch, device, skeleton_layout=layout
                )
                output_lengths = (input_lengths - 1) // 4 + 1
                ctx = (
                    torch.amp.autocast("cuda", dtype=torch.float16)
                    if use_cuda_fp16
                    else nullcontext()
                )
                with ctx:
                    if getattr(model, "supports_output_lengths", False):
                        logits = model(
                            joints=joints,
                            bones=bones,
                            motion=motion,
                            output_lengths=output_lengths,
                        )["ctc_logits"]
                    else:
                        logits = model(joints=joints, bones=bones, motion=motion)["ctc_logits"]
                logits_cpu = logits.detach().float().cpu()
                for i, sid in enumerate(batch["vids"]):
                    valid_t = int(output_lengths[i].item())
                    slice_i = logits_cpu[i, :valid_t]
                    if sid not in target_lens:
                        target_lens[sid] = valid_t
                    elif valid_t != target_lens[sid]:
                        slice_i = torch.from_numpy(
                            align_sequence_2d(slice_i.numpy(), target_lens[sid])
                        )
                    lp = F.log_softmax(slice_i / temp, dim=-1)
                    if sid not in acc:
                        acc[sid] = lp * norm_w
                    else:
                        acc[sid] = acc[sid] + lp * norm_w
        finally:
            model.to("cpu")
            if use_cuda_fp16:
                torch.cuda.empty_cache()

    d6_logprobs: dict[str, np.ndarray] = {}
    for sid in chunk_ids:
        fused_d6 = F.log_softmax(acc.pop(sid), dim=-1).numpy().astype(np.float32, copy=False)
        if not np.isfinite(fused_d6).all():
            raise RuntimeError(f"Non-finite D6 ensemble log-probs for {sid}")
        d6_logprobs[sid] = fused_d6
    return d6_logprobs, target_lens


def _load_resume_journal(
    journal_path: Path,
    allowed_train_ids: set[str],
    global_index: dict[str, dict[str, Any]],
    allowed_token_ids: set[int],
) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not journal_path.is_file():
        return records
    with journal_path.open("rb+") as journal:
        valid_end = 0
        while line := journal.readline():
            if not line.endswith(b"\n"):
                journal.truncate(valid_end)
                break
            row = json.loads(line.decode("utf-8"))
            sid = row["sample_id"]
            if sid not in allowed_train_ids or sid in records:
                raise RuntimeError(f"Resume journal contains duplicate or non-Train ID: {sid}")
            validate_sequence_record(
                row["record"],
                global_index[sid]["gloss_ids"],
                num_classes=NUM_CLASSES,
                blank_id=BLANK_ID,
                allowed_ids=allowed_token_ids,
            )
            records[sid] = row["record"]
            valid_end = journal.tell()
    return records


def build_omni_teacher_cache(
    *,
    output_cache_root: os.PathLike[str] | str,
    output_seq_dir: os.PathLike[str] | str,
    mode: str = "omni",
    global_index_path: os.PathLike[str] | str = DEFAULT_GLOBAL_INDEX,
    vocab_path: os.PathLike[str] | str = DEFAULT_VOCAB_PATH,
    skeletons77_dir: os.PathLike[str] | str = DEFAULT_SKELETONS77_DIR,
    mska_cache_root: os.PathLike[str] | str = DEFAULT_MSKA_CACHE,
    sfs_cache_root: os.PathLike[str] | str | None = DEFAULT_SFS_CACHE,
    chunk_size: int = 512,
    batch_size: int = 8,
    smoke: bool = False,
    smoke_count: int = 16,
    resume: bool = False,
    argv: Sequence[str] | None = None,
) -> dict[str, Any]:
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {SUPPORTED_MODES}")
    is_pure_skeleton = mode == "pure_skeleton"
    feature_dim = PURE_SKELETON_FEATURE_DIM if is_pure_skeleton else FEATURE_DIM
    max_dev_beam_wer = PURE_SKELETON_MAX_DEV_BEAM_WER if is_pure_skeleton else MAX_DEV_BEAM_WER
    cuda_mem_fraction = 0.70 if is_pure_skeleton else 0.75
    tag_label = "Born-Again Pure-Skeleton" if is_pure_skeleton else "Omni-Teacher"

    t_start = time.perf_counter()

    # Enforce laptop low-RAM / VRAM discipline
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(cuda_mem_fraction)
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(
        f"[{tag_label}] mode={mode} | Device={device} | chunk_size={chunk_size} | "
        f"batch_size={batch_size} | smoke={smoke} | resume={resume}",
        flush=True,
    )

    cache_root = Path(output_cache_root).resolve()
    seq_dir = Path(output_seq_dir).resolve()
    index_path = Path(global_index_path).resolve()
    vocab_path = Path(vocab_path).resolve()
    sk77_dir = Path(skeletons77_dir).resolve()
    mska_root = Path(mska_cache_root).resolve()
    sfs_root = Path(sfs_cache_root).resolve() if (not is_pure_skeleton and sfs_cache_root is not None) else None

    if not resume:
        if cache_root.exists():
            raise FileExistsError(f"Output cache root already exists (pass --resume to continue): {cache_root}")
        if seq_dir.exists():
            raise FileExistsError(f"Output sequence dir already exists (pass --resume to continue): {seq_dir}")

    # Load and strictly validate canonical CSL-Daily global index & vocabulary
    global_index = json.loads(index_path.read_text(encoding="utf-8"))
    validate_mska_global_index(global_index)
    vocab_payload = json.loads(vocab_path.read_text(encoding="utf-8"))
    vocab = vocab_payload.get("vocab", vocab_payload)
    allowed_token_set = set(vocab.values()) - {0, 1, 2, 3}
    allowed_token_list = sorted(allowed_token_set)

    all_dev_ids = sorted(sid for sid, meta in global_index.items() if meta["subset"] == "dev")
    all_train_ids = sorted(sid for sid, meta in global_index.items() if meta["subset"] == "train")
    test_ids_set = {sid for sid, meta in global_index.items() if meta["subset"] == "test"}

    if smoke:
        dev_ids = all_dev_ids[:smoke_count]
        train_ids = all_train_ids[:smoke_count]
    else:
        dev_ids = all_dev_ids
        train_ids = all_train_ids

    _assert_no_test_ids(dev_ids, global_index)
    _assert_no_test_ids(train_ids, global_index)
    assert set(dev_ids).isdisjoint(test_ids_set)
    assert set(train_ids).isdisjoint(test_ids_set)

    # Verify upstream cache manifests exist and capture SHA-256
    mska_manifest_path = mska_root / "manifest.json"
    if not mska_manifest_path.is_file():
        raise FileNotFoundError(f"MSKA manifest missing: {mska_manifest_path}")
    mska_manifest_sha = sha256_file(mska_manifest_path)

    sfs_manifest_path: Path | None = None
    sfs_manifest_sha: str | None = None
    if not is_pure_skeleton:
        assert sfs_root is not None
        sfs_manifest_path = sfs_root / "manifest.json"
        if not sfs_manifest_path.is_file():
            raise FileNotFoundError(f"SlowFastSign manifest missing: {sfs_manifest_path}")
        sfs_manifest_sha = sha256_file(sfs_manifest_path)

    # Prepare output directories
    logits_dir = cache_root / "logits"
    features_dir = cache_root / "features"
    logits_dir.mkdir(parents=True, exist_ok=True)
    features_dir.mkdir(parents=True, exist_ok=True)
    seq_dir.mkdir(parents=True, exist_ok=True)
    (seq_dir / "sources").mkdir(parents=True, exist_ok=True)

    # Load all 6 D6 models once onto CPU RAM (~550 MB)
    loaded_models, d6_provenance = _load_d6_models_on_cpu(D6_MEMBER_SPECS)

    # Datasets (cache_limit=0, load_teacher=False)
    dev_ds_by_layout = {
        "holistic77": _make_dataset_index(index_path, "dev", str(sk77_dir), 77),
        "hand42": _make_dataset_index(index_path, "dev", None, 42),
    }
    train_ds_by_layout = {
        "holistic77": _make_dataset_index(index_path, "train", str(sk77_dir), 77),
        "hand42": _make_dataset_index(index_path, "train", None, 42),
    }

    # =========================================================================
    # STEP A: Dev-1077 First — Fast Quality Gate Check!
    # =========================================================================
    dev_metrics_path = cache_root / "dev_eval_metrics.json"
    dev_reused = False
    if resume and dev_metrics_path.is_file():
        cached_dev = json.loads(dev_metrics_path.read_text(encoding="utf-8"))
        if (
            cached_dev.get("mode", "omni") == mode
            and cached_dev.get("dev_sample_count") == len(dev_ids)
            and cached_dev.get("time_alignment_mismatches") == 0
            and all((logits_dir / f"{sid}.npy").is_file() and (features_dir / f"{sid}.npy").is_file() for sid in dev_ids)
        ):
            dev_metrics = cached_dev
            dev_reused = True
            print(
                f"[Step A Resume] Reusing verified Dev-{len(dev_ids)} metrics: "
                f"greedy_wer={dev_metrics['greedy_wer']:.2f}%, beam_wer={dev_metrics['beam_wer']:.2f}%",
                flush=True,
            )

    if not dev_reused:
        t_dev = time.perf_counter()
        dev_greedy_errors = 0
        dev_beam_errors = 0
        dev_ref_tokens = 0
        dev_mismatches = 0
        total_dev_chunks = math.ceil(len(dev_ids) / chunk_size)

        for chunk_idx in range(total_dev_chunks):
            chunk = dev_ids[chunk_idx * chunk_size : (chunk_idx + 1) * chunk_size]
            _assert_no_test_ids(chunk, global_index)
            d6_chunk, target_lens = _infer_d6_chunk_logprobs(
                chunk, loaded_models, dev_ds_by_layout, device, batch_size=batch_size
            )
            for sid in chunk:
                t_student = target_lens[sid]
                mska_logits = np.load(mska_root / "logits" / f"{sid}.npy", allow_pickle=False)
                mska_feat = np.load(mska_root / "features" / f"{sid}.npy", allow_pickle=False)

                if int(mska_logits.shape[0]) != t_student or int(mska_feat.shape[0]) != t_student:
                    dev_mismatches += 1

                if is_pure_skeleton:
                    omni_lp = fuse_pure_skeleton_logprobs(
                        target_len=t_student,
                        d6_logprobs=d6_chunk.pop(sid),
                        mska_logits=mska_logits,
                    )
                    omni_feat_fp16 = normalize_pure_skeleton_features(t_student, mska_feat)
                else:
                    assert sfs_root is not None
                    sfs_logits = np.load(sfs_root / "logits" / f"{sid}.npy", allow_pickle=False)
                    sfs_feat = np.load(sfs_root / "features" / f"{sid}.npy", allow_pickle=False)
                    omni_lp = fuse_omni_sample_logprobs(
                        target_len=t_student,
                        d6_logprobs=d6_chunk.pop(sid),
                        mska_logits=mska_logits,
                        sfs_logits=sfs_logits,
                    )
                    omni_feat_fp16 = fuse_multi_teacher_features(t_student, mska_feat, sfs_feat)

                omni_logits_fp16 = np.clip(omni_lp, -60000.0, 0.0).astype(np.float16)
                if not np.isfinite(omni_logits_fp16).all():
                    raise RuntimeError(f"Non-finite FP16 logits for Dev sample {sid}")

                atomic_save_npy(logits_dir / f"{sid}.npy", omni_logits_fp16)
                atomic_save_npy(features_dir / f"{sid}.npy", omni_feat_fp16)

                ref_ids = global_index[sid]["gloss_ids"]
                greedy_hyp = ctc_greedy_decode(omni_lp, blank=BLANK_ID)
                beam_hyp = ctc_prefix_beam_decode(
                    omni_lp,
                    blank_id=BLANK_ID,
                    beam_width=10,
                    token_top_k=12,
                    allowed_token_ids=allowed_token_set,
                )
                dev_greedy_errors += edit_distance(ref_ids, greedy_hyp)
                dev_beam_errors += edit_distance(ref_ids, beam_hyp)
                dev_ref_tokens += len(ref_ids)

            gc.collect()
            print(
                f"[Step A Dev] Chunk {chunk_idx + 1}/{total_dev_chunks} "
                f"({min((chunk_idx + 1) * chunk_size, len(dev_ids))}/{len(dev_ids)}) "
                f"elapsed={time.perf_counter() - t_dev:.1f}s",
                flush=True,
            )

        dev_greedy_wer = 100.0 * dev_greedy_errors / dev_ref_tokens
        dev_beam_wer = 100.0 * dev_beam_errors / dev_ref_tokens
        dev_metrics = {
            "mode": mode,
            "dev_sample_count": len(dev_ids),
            "reference_token_count": dev_ref_tokens,
            "greedy_errors": dev_greedy_errors,
            "beam_errors": dev_beam_errors,
            "greedy_wer": dev_greedy_wer,
            "beam_wer": dev_beam_wer,
            "beam_width": 10,
            "token_top_k": 12,
            "blank_id": BLANK_ID,
            "time_alignment_mismatches": dev_mismatches,
            "elapsed_sec": time.perf_counter() - t_dev,
        }
        atomic_write_json(dev_metrics_path, dev_metrics)
        baseline_note = (
            "(vs D6 33.73%, MSKA 28.07%; pure-skeleton blank_bias=0.0)"
            if is_pure_skeleton
            else "(vs MSKA 28.07%, SlowFastSign 25.77%)"
        )
        print(
            f"[Step A Quality Gate] mode={mode} | Dev-{len(dev_ids)} | "
            f"Greedy WER={dev_greedy_wer:.4f}% | Beam WER={dev_beam_wer:.4f}% "
            f"{baseline_note} | mismatches={dev_mismatches}",
            flush=True,
        )

    if dev_metrics["time_alignment_mismatches"] != 0:
        raise RuntimeError(
            f"Step A failed exact temporal alignment: {dev_metrics['time_alignment_mismatches']} mismatches"
        )
    if not smoke and dev_metrics["beam_wer"] >= max_dev_beam_wer:
        raise RuntimeError(
            f"Step A Dev quality gate FAILED: beam_wer={dev_metrics['beam_wer']:.4f}% >= {max_dev_beam_wer:.2f}%"
        )

    # =========================================================================
    # STEP B: Train-18401 Streaming Extraction + N-Best Sequence KD Cache
    # =========================================================================
    t_train = time.perf_counter()
    journal_path = seq_dir / "records.jsonl"
    train_id_set = set(train_ids)
    seq_records = (
        _load_resume_journal(journal_path, train_id_set, global_index, allowed_token_set)
        if resume
        else {}
    )
    if resume and seq_records:
        print(
            f"[Step B Resume] Loaded {len(seq_records)}/{len(train_ids)} verified Train sequence records",
            flush=True,
        )

    train_mismatches = 0
    total_train_chunks = math.ceil(len(train_ids) / chunk_size)
    processed_count = 0

    with journal_path.open("a" if resume else "w", encoding="utf-8", newline="\n") as journal:
        for chunk_idx in range(total_train_chunks):
            chunk = train_ids[chunk_idx * chunk_size : (chunk_idx + 1) * chunk_size]
            _assert_no_test_ids(chunk, global_index)

            pending = [
                sid
                for sid in chunk
                if not (
                    (logits_dir / f"{sid}.npy").is_file()
                    and (features_dir / f"{sid}.npy").is_file()
                    and sid in seq_records
                )
            ]
            if not pending:
                processed_count += len(chunk)
                continue

            d6_chunk, target_lens = _infer_d6_chunk_logprobs(
                pending, loaded_models, train_ds_by_layout, device, batch_size=batch_size
            )
            for sid in pending:
                t_student = target_lens[sid]
                mska_logits = np.load(mska_root / "logits" / f"{sid}.npy", allow_pickle=False)
                mska_feat = np.load(mska_root / "features" / f"{sid}.npy", allow_pickle=False)

                if int(mska_logits.shape[0]) != t_student or int(mska_feat.shape[0]) != t_student:
                    train_mismatches += 1

                if is_pure_skeleton:
                    omni_lp = fuse_pure_skeleton_logprobs(
                        target_len=t_student,
                        d6_logprobs=d6_chunk.pop(sid),
                        mska_logits=mska_logits,
                    )
                    omni_feat_fp16 = normalize_pure_skeleton_features(t_student, mska_feat)
                else:
                    assert sfs_root is not None
                    sfs_logits = np.load(sfs_root / "logits" / f"{sid}.npy", allow_pickle=False)
                    sfs_feat = np.load(sfs_root / "features" / f"{sid}.npy", allow_pickle=False)
                    omni_lp = fuse_omni_sample_logprobs(
                        target_len=t_student,
                        d6_logprobs=d6_chunk.pop(sid),
                        mska_logits=mska_logits,
                        sfs_logits=sfs_logits,
                    )
                    omni_feat_fp16 = fuse_multi_teacher_features(t_student, mska_feat, sfs_feat)

                omni_logits_fp16 = np.clip(omni_lp, -60000.0, 0.0).astype(np.float16)
                if not np.isfinite(omni_logits_fp16).all():
                    raise RuntimeError(f"Non-finite FP16 logits for Train sample {sid}")

                atomic_save_npy(logits_dir / f"{sid}.npy", omni_logits_fp16)
                atomic_save_npy(features_dir / f"{sid}.npy", omni_feat_fp16)

                if sid not in seq_records:
                    ref_ids = global_index[sid]["gloss_ids"]
                    record = make_sequence_record(
                        omni_lp,
                        ref_ids,
                        blank_id=BLANK_ID,
                        beam_width=8,
                        token_top_k=12,
                        nbest_size=8,
                        allowed_token_ids=allowed_token_list,
                    )
                    validate_sequence_record(
                        record,
                        ref_ids,
                        num_classes=NUM_CLASSES,
                        blank_id=BLANK_ID,
                        allowed_ids=allowed_token_set,
                    )
                    journal.write(
                        json.dumps(
                            {"sample_id": sid, "record": record},
                            separators=(",", ":"),
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    seq_records[sid] = record

            journal.flush()
            os.fsync(journal.fileno())
            processed_count += len(chunk)
            gc.collect()
            elapsed = time.perf_counter() - t_train
            rate = processed_count / max(elapsed, 1e-6)
            eta = (len(train_ids) - processed_count) / max(rate, 1e-6)
            print(
                f"[Step B Train] Chunk {chunk_idx + 1}/{total_train_chunks} | "
                f"{processed_count}/{len(train_ids)} | elapsed={elapsed:.1f}s | ETA={eta:.1f}s",
                flush=True,
            )

    total_mismatches = int(dev_metrics["time_alignment_mismatches"]) + train_mismatches
    if total_mismatches != 0:
        raise RuntimeError(f"Exact temporal alignment violated: {total_mismatches} mismatches")

    # Release D6 models before finalization & validation
    del loaded_models
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Verify zero test files exist in output cache
    for folder in (logits_dir, features_dir):
        leaked_files = [
            p.stem for p in folder.glob("*.npy") if p.stem in test_ids_set
        ]
        if leaked_files:
            raise RuntimeError(
                f"ZERO-LEAKAGE VIOLATION: found {len(leaked_files)} test files in {folder}"
            )

    # =========================================================================
    # Write manifest.json, quality_gate.json, and schema_version=2 sequence_cache.json
    # =========================================================================
    all_cached_ids = sorted(train_ids + dev_ids)
    _assert_no_test_ids(all_cached_ids, global_index)

    upstream_sources = [
        {
            "name": "mska_fused_manifest",
            "kind": "teacher_cache_manifest",
            "path": str(mska_manifest_path),
            "sha256": mska_manifest_sha,
        },
    ]
    if not is_pure_skeleton:
        assert sfs_manifest_path is not None and sfs_manifest_sha is not None
        upstream_sources.append(
            {
                "name": "slowfastsign_manifest",
                "kind": "teacher_cache_manifest",
                "path": str(sfs_manifest_path),
                "sha256": sfs_manifest_sha,
            }
        )
    upstream_sources.extend(d6_provenance)

    index_sha = sha256_file(index_path)
    vocab_sha = sha256_file(vocab_path)
    try:
        code_prov = git_provenance(PROJECT_ROOT)
    except Exception:
        code_prov = {"commit": "unknown", "branch": "unknown", "dirty": True}

    cache_status = "partial" if smoke else "complete"
    if is_pure_skeleton:
        output_branch = "pure-skeleton-d6-mska-fused"
        fusion_weights_meta = {
            "d6_ensemble": PURE_SKELETON_W_D6,
            "mska_fused": PURE_SKELETON_W_MSKA,
        }
        temperatures_meta = {
            "mska_fused": PURE_SKELETON_T_MSKA,
            "d6_members": {s["name"]: s["temperature"] for s in D6_MEMBER_SPECS},
        }
        temporal_params_meta = {
            "sfs_lse_shift": 0.0,
            "d6_mska_lse_smooth3_side": 0.0,
            "fusion_blank_bias": 0.0,
        }
        features_format_meta = "l2norm(mska_512)-fp16"
    else:
        output_branch = "omni-d6-mska-sfs-logprob-and-l2feat1536"
        fusion_weights_meta = {
            "d6_ensemble": W_D6,
            "mska_fused": W_MSKA,
            "slowfastsign_rgb": W_SFS,
        }
        temperatures_meta = {
            "mska_fused": T_MSKA,
            "slowfastsign_rgb": T_SFS,
            "d6_members": {s["name"]: s["temperature"] for s in D6_MEMBER_SPECS},
        }
        temporal_params_meta = {
            "sfs_lse_shift": SFS_LSE_SHIFT,
            "d6_mska_lse_smooth3_side": D6_MSKA_SMOOTH3_SIDE,
            "fusion_blank_bias": FUSION_BLANK_BIAS,
        }
        features_format_meta = "concat(l2norm(mska_512),l2norm(sfs_1024))-fp16"

    manifest = {
        "schema_version": 2,
        "status": cache_status,
        "created_at_utc": _utc_now(),
        "subset": "train_dev",
        "output_branch": output_branch,
        "code": code_prov,
        "teacher": {
            "family": "omni-ensemble-kd",
            "mode": mode,
            "fusion_method": "prob_mixture_logaddexp" if is_pure_skeleton else "logprob_geometric_mean",
            "fusion_weights": fusion_weights_meta,
            "temperatures": temperatures_meta,
            "d6_member_weights": {s["name"]: s["inner_weight"] for s in D6_MEMBER_SPECS},
            "temporal_alignment_params": temporal_params_meta,
            "gloss_vocab": {"path": str(vocab_path), "sha256": vocab_sha},
            "upstream_sources": upstream_sources,
        },
        "preprocessing": {
            "temporal_alignment": "exact-ceil(T/4)",
            "logits_format": "normalized-log-softmax-fp16",
            "features_format": features_format_meta,
        },
        "output": {
            "num_classes": NUM_CLASSES,
            "blank_id": BLANK_ID,
            "feature_dim": feature_dim,
            "logits_dtype": "float16",
            "features_dtype": "float16",
            "logits_layout": "student-already-mapped",
        },
        "dataset": {
            "name": "CSL-Daily",
            "global_index": {"path": str(index_path), "sha256": index_sha},
            "split_counts": {"train": len(train_ids), "dev": len(dev_ids), "test": 0},
            "total_count": len(all_cached_ids),
            "test_split_excluded": True,
        },
        "sample_count": len(all_cached_ids),
        "sample_ids": all_cached_ids,
        "command": list(argv) if argv is not None else list(sys.argv),
    }
    manifest_path = cache_root / "manifest.json"
    atomic_write_json(manifest_path, manifest)
    cache_manifest_sha = manifest_sha256(manifest_path)

    beam_gate_passed = (not smoke) and (dev_metrics["beam_wer"] < max_dev_beam_wer)
    quality_gate = {
        "gate_type": "full-dev-quality" if not smoke else "smoke-dev-quality",
        "created_at_utc": _utc_now(),
        "manifest_sha256": cache_manifest_sha,
        "passed": bool(beam_gate_passed and total_mismatches == 0),
        "training_eligible": bool((not smoke) and beam_gate_passed and total_mismatches == 0),
        "cache_subset": "train_dev",
        "teacher_family": "omni-ensemble-kd",
        "teacher_mode": mode,
        "thresholds": {
            "max_dev_beam_wer": max_dev_beam_wer,
        },
        "checks": {
            "beam_wer": bool(dev_metrics["beam_wer"] < max_dev_beam_wer),
            "exact_time_alignment": total_mismatches == 0,
            "test_split_excluded": True,
            "complete_train_dev_cache": not smoke,
            "upstream_provenance_hashes": True,
        },
        "metrics": {
            "dev_sample_count": len(dev_ids),
            "train_sample_count": len(train_ids),
            "test_sample_count": 0,
            "reference_token_count": int(dev_metrics["reference_token_count"]),
            "greedy_errors": int(dev_metrics["greedy_errors"]),
            "beam_errors": int(dev_metrics["beam_errors"]),
            "greedy_wer": float(dev_metrics["greedy_wer"]),
            "beam_wer": float(dev_metrics["beam_wer"]),
            "beam_width": int(dev_metrics["beam_width"]),
            "token_top_k": int(dev_metrics["token_top_k"]),
            "blank_id": BLANK_ID,
            "exact_time_alignment": total_mismatches == 0,
            "time_alignment_mismatches": total_mismatches,
        },
    }
    gate_path = cache_root / "quality_gate.json"
    atomic_write_json(gate_path, quality_gate)
    gate_sha = sha256_file(gate_path)

    # Pin immutable source copies inside <output-seq-dir>/sources/
    source_originals = {
        "teacher_manifest": manifest_path,
        "teacher_quality_gate": gate_path,
        "builder": Path(__file__).resolve(),
        "sequence_cache_code": (PROJECT_ROOT / "src/common/sequence_kd_cache.py").resolve(),
        "decoder": (PROJECT_ROOT / "src/student_model/evaluation/ctc_decoder.py").resolve(),
        "teacher_cache_code": (PROJECT_ROOT / "src/common/teacher_cache.py").resolve(),
    }
    pinned_sources: dict[str, dict[str, str]] = {}
    for name, src_path in source_originals.items():
        rel_path = f"sources/{name}{src_path.suffix}"
        dst_path = seq_dir / rel_path
        shutil.copyfile(src_path, dst_path)
        pinned_sources[name] = {
            "path": rel_path,
            "sha256": sha256_file(dst_path),
        }

    seq_payload = {
        "schema_version": 2,
        "status": "partial" if smoke else "complete",
        "subset": "train",
        "partial": bool(smoke),
        "training_eligible": not smoke,
        "identity": {
            "teacher_family": "omni-ensemble-kd",
            "teacher_mode": mode,
            "index_sha256": index_sha,
            "vocab_sha256": vocab_sha,
            "teacher_manifest_sha256": cache_manifest_sha,
            "teacher_quality_gate_sha256": gate_sha,
            "num_classes": NUM_CLASSES,
            "blank_id": BLANK_ID,
            "logits_layout": "student-already-mapped",
            "decode": SEQ_DECODE_CONFIG,
            "sources": pinned_sources,
        },
        "records": {sid: seq_records[sid] for sid in train_ids},
    }
    seq_cache_path = seq_dir / "sequence_cache.json"
    _compact_write_json(seq_cache_path, seq_payload)

    # =========================================================================
    # STEP C: Fail-Closed Self-Validation
    # =========================================================================
    print("[Step C] Running fail-closed self-validation...", flush=True)
    if not smoke:
        validated_train = validate_cache_for_training(
            cache_root, train_ids, require_features=True, require_logits=True
        )
        validated_dev = validate_cache_for_training(
            cache_root, dev_ids, require_features=True, require_logits=True
        )
        assert validated_train["manifest_sha256"] == cache_manifest_sha
        assert validated_dev["manifest_sha256"] == cache_manifest_sha
        loaded_seq = load_sequence_kd_cache(
            seq_cache_path, index_path, vocab_path, require_complete=True, require_canonical=True
        )
        assert len(loaded_seq["records"]) == len(all_train_ids) == 18401
        print(
            "[Step C PASS] Both validate_cache_for_training (Train+Dev) and "
            "load_sequence_kd_cache (schema_version=2, 18,401 Train) passed!",
            flush=True,
        )
    else:
        loaded_seq = load_sequence_kd_cache(
            seq_cache_path, index_path, vocab_path, require_complete=False, require_canonical=True
        )
        assert len(loaded_seq["records"]) == len(train_ids)
        for sid in all_cached_ids:
            lg = np.load(logits_dir / f"{sid}.npy", allow_pickle=False)
            ft = np.load(features_dir / f"{sid}.npy", allow_pickle=False)
            assert lg.dtype == np.float16 and lg.ndim == 2 and lg.shape[1] == NUM_CLASSES
            assert ft.dtype == np.float16 and ft.ndim == 2 and ft.shape[1] == feature_dim
            assert lg.shape[0] == ft.shape[0]
            assert np.isfinite(lg).all() and np.isfinite(ft).all()
        print(
            f"[Step C Smoke PASS] Verified {len(train_ids)} Train + {len(dev_ids)} Dev smoke "
            f"tensors (feat_dim={feature_dim}) and partial v2 sequence cache!",
            flush=True,
        )

    total_elapsed = time.perf_counter() - t_start
    summary = {
        "mode": mode,
        "output_branch": output_branch,
        "feature_dim": feature_dim,
        "cache_root": str(cache_root),
        "seq_cache_path": str(seq_cache_path),
        "smoke": smoke,
        "train_count": len(train_ids),
        "dev_count": len(dev_ids),
        "test_count": 0,
        "dev_greedy_wer": dev_metrics["greedy_wer"],
        "dev_beam_wer": dev_metrics["beam_wer"],
        "time_alignment_mismatches": total_mismatches,
        "elapsed_sec": total_elapsed,
    }
    print(f"[{tag_label} Done] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def _make_dataset_index(
    global_index_path: Path,
    subset: str,
    skeleton_dir: str | None,
    expected_num_points: int,
) -> tuple[CSLTDataset, dict[str, int]]:
    ds = CSLTDataset(
        global_index_path=str(global_index_path),
        subset=subset,
        in_channels=3,
        skeleton_dir=skeleton_dir,
        expected_num_points=expected_num_points,
        load_teacher=False,
        cache_limit=0,
    )
    sid_to_idx = {sid: i for i, sid in enumerate(ds.sample_ids)}
    return ds, sid_to_idx


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=SUPPORTED_MODES,
        default="omni",
        help="Teacher fusion mode: 'omni' (D6+MSKA+SlowFastSign 1536d) or 'pure_skeleton' (D6+MSKA 512d, zero blank bias)",
    )
    parser.add_argument(
        "--output-cache-root",
        required=True,
        help="Output directory for teacher frame logits & features cache",
    )
    parser.add_argument(
        "--output-seq-dir",
        required=True,
        help="Output directory for schema_version=2 Train-only N-best sequence KD cache",
    )
    parser.add_argument("--global-index", default=str(DEFAULT_GLOBAL_INDEX))
    parser.add_argument("--vocab-path", default=str(DEFAULT_VOCAB_PATH))
    parser.add_argument("--skeletons77-dir", default=str(DEFAULT_SKELETONS77_DIR))
    parser.add_argument("--mska-cache-root", default=str(DEFAULT_MSKA_CACHE))
    parser.add_argument("--sfs-cache-root", default=str(DEFAULT_SFS_CACHE))
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke", action="store_true", help="Run 16 Train + 16 Dev smoke extraction")
    parser.add_argument("--smoke-count", type=int, default=16)
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted extraction cleanly")
    args = parser.parse_args(argv)

    build_omni_teacher_cache(
        output_cache_root=args.output_cache_root,
        output_seq_dir=args.output_seq_dir,
        mode=args.mode,
        global_index_path=args.global_index,
        vocab_path=args.vocab_path,
        skeletons77_dir=args.skeletons77_dir,
        mska_cache_root=args.mska_cache_root,
        sfs_cache_root=args.sfs_cache_root,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        smoke=args.smoke,
        smoke_count=args.smoke_count,
        resume=args.resume,
        argv=sys.argv if argv is None else list(argv),
    )


if __name__ == "__main__":
    main()
