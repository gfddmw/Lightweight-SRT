#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage D7 unattended resumable training, same-trajectory soup, 2-stage nested OOF, and ONNX export.

Pipeline stages:
  1. ``stage_d7_train``: 3-Layer ConformerV2 + geom_asym_gated + Omni-Teacher (D6+MSKA+SlowFastSign)
     KD + Bi-AED + Freq-Balanced LocalGloss + KD-Safe Concat Augment (E0 hand42 init, seed=123, 26 ep)
  2. ``stage_d7_soup``: Same-trajectory late Checkpoint Soup (``--bn-mode ema_bn``, ``--min-epoch 10``)
  3. ``stage_d7_nested_oof_eval``: 2-Stage Decoupled Strict Nested 2-Fold Dev-1077 OOF
     (Tier A Pure Acoustic -> Tier B Pocket ONNX LM MAP -> Tier C Pocket ONNX LM MBR)
  4. ``stage_d7_onnx_export``: Parameterized FP16 ONNX export (< 50.0 MiB) + Dev-20 parity check

Supports ``--smoke`` (32-microbatch CUDA audit + real ONNX FP16 dynamic export check) and ``--resume``.
Strictly NEVER accesses ``subset == "test"`` (blind Test-1176 lives in ``run_stage_d7_frozen_test.py``).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Sequence

import numpy as np
import onnx
import onnxruntime as ort
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.teacher_cache import atomic_write_json

E0_CKPT = PROJECT_ROOT / "work_dir/CSL/local_gloss_20261113/local/best_model_by_dev_wer.pt"
SKELETONS77_DIR = PROJECT_ROOT / "processed/csl_daily/skeletons77"
OMNI_SEQUENCE_KD_CACHE = PROJECT_ROOT / "processed/csl_daily/omni_sequence_train_d7/sequence_cache.json"
OMNI_TEACHER_CACHE_ROOT = PROJECT_ROOT / "processed/csl_daily/omni_teacher_d7_fp16"
GLOBAL_INDEX = PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json"
VOCAB_PATH = PROJECT_ROOT / "data/csl_daily/vocabularies/gloss_vocab.json"

DEFAULT_GLOSS_LM_ONNX = PROJECT_ROOT / "output/stage_d7_p1_gloss_lm_onnx/gloss_lm_fp16.onnx"
DEFAULT_GLOSS_LM_MANIFEST = PROJECT_ROOT / "output/stage_d7_p1_gloss_lm_onnx/gloss_lm_onnx_manifest.json"
D5_ANCHOR_FIXED_PREDS = (
    PROJECT_ROOT / "output/stage_d7_p1_d5_trajectory_soup/dev_predictions_anchor_fixed_1p8_m0p3.json"
)
D5_ANCHOR_OOF_PREDS = (
    PROJECT_ROOT / "output/stage_d7_p1_d5_trajectory_soup/dev_predictions_anchor_oof.json"
)
D5_SOUP_OOF_PREDS = (
    PROJECT_ROOT / "output/stage_d7_p1_d5_trajectory_soup/dev_predictions_best_soup_oof.json"
)

EPOCH_RE = re.compile(r"^epoch_(\d+)_loss_.*\.pt$")
BLANK_ID = 2004

D7_OOF_TEMPERATURES: tuple[float, ...] = (1.7, 1.8, 1.9)
D7_OOF_BLANK_BIASES: tuple[float, ...] = (-0.45, -0.40, -0.35, -0.30, -0.25)
D7_OOF_LM_WEIGHTS: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15)
D7_OOF_WORD_BONUSES: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6)
D7_OOF_POSTERIOR_SCALES: tuple[float, ...] = (0.0, 0.5)

REQUIRED_POSITIVE_SMOKE_LOSS_KEYS: tuple[str, ...] = (
    "ctc_loss",
    "conv_ctc_loss",
    "va_loss",
    "aux_aed_loss",
    "kd_loss",
    "feat_kd_loss",
    "hybrid_window_kd_loss",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def find_latest_epoch_ckpt(work_dir: Path) -> tuple[int, Path] | None:
    best_ep = -1
    best_path = None
    if not work_dir.exists():
        return None
    for p in work_dir.iterdir():
        m = EPOCH_RE.match(p.name)
        if m:
            ep = int(m.group(1))
            if ep > best_ep:
                best_ep = ep
                best_path = p
    return (best_ep, best_path) if best_path is not None else None


def run_logged(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log_file:
        log_file.write(f"\n[{utc_now()}] CMD: {' '.join(cmd)}\n")
        proc = subprocess.Popen(
            cmd,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
        return proc.wait()


def build_stage_d7_cmd(
    work_dir: Path,
    *,
    resume_ckpt: Path | None = None,
    epochs: int = 26,
    seed: int = 123,
    smoke: bool = False,
) -> list[str]:
    """Build Task-5 compatible Stage D7 train_cslt.py CLI command.

    IMPORTANT: Never emits ``--teacher_cache_root``, ``--fused_teacher_cache_root``,
    ``--hand_teacher_cache_root``, ``--kd_weight``, ``--hand_kd_weight``,
    ``--aux_ctc_weight``, or ``--ce_weight`` together with ``--kd_type ctc_sequence``.
    """
    cmd = [
        sys.executable, "-u", "-X", "utf8",
        str(PROJECT_ROOT / "src/student_model/train_cslt.py"),
        "--skeleton_layout", "holistic77",
        "--skeleton_dir", str(SKELETONS77_DIR),
        "--encoder_arch", "stgcn",
        "--holistic_parts", "hands",
        "--holistic_context_head", "geom_asym_gated",
        "--holistic_context_dropout", "0.20",
        "--sequence_head", "conformer_v2",
        "--seq_hidden", "256",
        "--seq_layers", "3",
        "--seq_dropout", "0.25",
        "--encoder_dropout", "0.12",
        "--optimizer", "adamw",
        "--lr", "5e-4",
        "--encoder_lr_scale", "0.2",
        "--anchor_lr_scale", "0.5",
        "--adapter_lr_scale", "0.4",
        "--sequence_head_lr_scale", "2.0",
        "--weight_decay", "1.5e-2",
        "--batch_size", "2",
        "--accumulation_steps", "16",
        "--num_workers", "0",
        "--cache_limit", "0",
        "--torch_threads", "1",
        "--cuda_memory_fraction", "0.75",
        "--fp16",
        "--amp_init_scale", "1024.0",
        "--require_cuda",
        "--ctc_normalization", "token",
        "--lr_scheduler", "cosine",
        "--warmup_epochs", "0" if smoke else "2",
        "--min_lr", "1e-6",
        "--ema_decay", "0.998",
        "--ema_bn_decay", "0.99",
        "--conv_ctc_weight", "1.0",
        "--va_weight", "0.15",
        "--va_final_weight", "0.02",
        "--va_temperature", "8.0",
        "--aux_aed_weight", "0.20",
        "--aux_aed_layers", "2",
        "--aux_aed_label_smoothing", "0.1",
        "--aux_aed_r2l_weight", "0.3",
        "--local_gloss_weight", "0.08",
        "--local_gloss_min_confidence", "0.3",
        "--local_gloss_freq_power", "0.35",
        "--concat_augment_probability", "0.20",
        "--concat_bridge_frames", "4",
        "--concat_max_frames", "320",
        "--kd_type", "ctc_sequence",
        "--sequence_kd_cache", str(OMNI_SEQUENCE_KD_CACHE),
        "--fused_kd_weight", "0.35",
        "--feat_kd_cache_root", str(OMNI_TEACHER_CACHE_ROOT),
        "--feat_kd_weight", "0.45",
        "--teacher_feature_dim", "1536",
        "--hybrid_window_kd_weight", "0.25",
        "--kd_window_radius", "1",
        "--kd_blank_frame_weight", "0.05",
        "--kd_temperature", "2.0",
        "--spatial_augment_probability", "0.55",
        "--spatial_augment_rotation_deg", "10.0",
        "--spatial_augment_scale_min", "0.9",
        "--spatial_augment_scale_max", "1.1",
        "--spatial_augment_translation", "0.025",
        "--time_mask_probability", "0.55",
        "--time_mask_max_masks", "2",
        "--time_mask_max_ratio", "0.11",
        "--joint_drop_probability", "0.35",
        "--joint_drop_min_fingers", "1",
        "--joint_drop_max_fingers", "3",
        "--joint_drop_hand_frame_ratio", "0.05",
        "--temporal_augment_probability", "0.5",
        "--temporal_length_min", "0.8",
        "--temporal_length_max", "1.2",
        "--temporal_infeasible_policy", "preserve",
        "--eval_interval", "1",
        "--eval_batch_size", "8",
        "--eval_decoder", "beam",
        "--eval_beam_width", "10",
        "--eval_beam_token_top_k", "12",
        "--eval_ctc_temperature", "1.0",
        "--eval_ctc_blank_bias", "0.0",
        "--save_dev_predictions",
        "--seed", str(seed),
        "--epochs", str(1 if smoke else epochs),
        "--work_dir", str(work_dir),
    ]
    if resume_ckpt is not None:
        cmd.extend(["--resume_checkpoint", str(resume_ckpt)])
    else:
        cmd.extend(["--load_hand42_model_checkpoint", str(E0_CKPT)])
    if smoke:
        cmd.extend(["--max_train_batches", "32"])
    else:
        cmd.extend(["--early_stopping_patience", "6", "--early_stopping_start_epoch", "14"])
    return cmd


def build_stage_d7_soup_cmd(d7_dir: Path, soup_dir: Path) -> list[str]:
    """Invoke same-trajectory soup using ema_bn (proven superior to b=1 recal on Conformer)."""
    return [
        sys.executable, "-u", "-X", "utf8",
        str(PROJECT_ROOT / "scripts/evaluation/run_trajectory_soup.py"),
        "--work-dir", str(d7_dir),
        "--top-k", "5",
        "--min-epoch", "10",
        "--bn-mode", "ema_bn",
        "--output-dir", str(soup_dir),
    ]


def verify_smoke_d7(work_dir: Path) -> dict:
    """Verify 32-microbatch Stage D7 CUDA smoke run + real ONNX FP16 dynamic export."""
    from scripts.deploy.export_onnx_models import export_d5_onnx, find_forbidden_onnx_nodes

    ckpts = sorted(work_dir.glob("epoch_1_loss_*.pt"))
    if len(ckpts) != 1:
        raise RuntimeError(f"Expected 1 epoch_1 checkpoint in {work_dir}, found {len(ckpts)}")
    smoke_ckpt = ckpts[0]
    ckpt = torch.load(smoke_ckpt, map_location="cpu", weights_only=False)

    amp_overflows = int(ckpt.get("amp_overflow_total", -1))
    if amp_overflows != 0:
        raise RuntimeError(f"Smoke had AMP overflows: {amp_overflows}")

    ema = ckpt.get("ema_state_dict")
    if not isinstance(ema, dict) or int(ema.get("num_updates", 0)) < 2:
        raise RuntimeError(f"Expected >= 2 EMA updates, got {ema and ema.get('num_updates')}")

    loss_sd = ckpt.get("loss_state_dict")
    if not isinstance(loss_sd, dict) or not loss_sd:
        raise RuntimeError("Expected non-empty loss_state_dict in Stage D7 checkpoint")

    for st_name, st in [
        ("model_state_dict", ckpt["model_state_dict"]),
        ("ema_state_dict", ema["module_state_dict"]),
        ("loss_state_dict", loss_sd),
    ]:
        bad_keys = [
            k for k, v in st.items()
            if torch.is_floating_point(v) and not torch.isfinite(v).all().item()
        ]
        if bad_keys:
            raise RuntimeError(f"Non-finite tensors in {st_name}: {bad_keys[:10]}")

    losses: dict[str, float] = {}
    for key in REQUIRED_POSITIVE_SMOKE_LOSS_KEYS:
        val = ckpt.get(key)
        if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0:
            raise RuntimeError(f"Expected finite positive {key}, got {val!r}")
        losses[key] = float(val)

    lg_val = ckpt.get("local_gloss_loss")
    if lg_val is None or not isinstance(lg_val, (int, float)) or not math.isfinite(float(lg_val)) or float(lg_val) < 0.0:
        raise RuntimeError(f"Expected finite non-negative local_gloss_loss, got {lg_val!r}")
    losses["local_gloss_loss"] = float(lg_val)

    # Verify training-only loss modules (aux_aed, feat_kd_proj, freq-weighted local_gloss) are active
    lsd_prefixes = {k.split(".")[0] for k in loss_sd}
    for req_mod in ("aux_aed", "feat_kd_proj", "local_gloss"):
        if req_mod not in lsd_prefixes:
            raise RuntimeError(f"Missing expected training-only module '{req_mod}' in loss_state_dict")
    cw = loss_sd.get("local_gloss.class_weights")
    if cw is None or not torch.isfinite(cw).all().item() or float(cw.max().item()) <= 1.0:
        raise RuntimeError("Expected finite smoothed inverse-frequency local_gloss.class_weights in loss_state_dict")
    lg_diag = ckpt.get("local_gloss_diagnostics") or {}
    if int(lg_diag.get("total_tokens", 0)) <= 0:
        raise RuntimeError(f"Expected local_gloss_diagnostics total_tokens > 0, got {lg_diag}")
    if int(lg_diag.get("accepted_tokens", 0)) > 0 and losses["local_gloss_loss"] <= 0.0:
        raise RuntimeError(f"Accepted {lg_diag['accepted_tokens']} local_gloss tokens but local_gloss_loss <= 0")

    # Real ONNX FP16 dynamic export audit
    onnx_out_dir = work_dir / "onnx_smoke"
    onnx_manifest = export_d5_onnx(
        onnx_out_dir,
        checkpoint_path=smoke_ckpt,
        model_stem="smoke_stage_d7_conformer_v2",
    )

    detected_cfg = onnx_manifest["architecture"]
    expected_arch = {
        "sequence_head": "conformer_v2",
        "seq_hidden": 256,
        "seq_layers": 3,
        "holistic_context_head": "geom_asym_gated",
        "encoder_arch": "stgcn",
    }
    if detected_cfg != expected_arch:
        raise RuntimeError(f"Architecture mismatch: expected {expected_arch}, got {detected_cfg}")

    fp16_path = onnx_out_dir / onnx_manifest["model_asset"]
    fp16_model = onnx.load(str(fp16_path))
    aux_nodes = find_forbidden_onnx_nodes(fp16_model)
    if aux_nodes:
        raise RuntimeError(f"Forbidden auxiliary nodes found in ONNX graph: {aux_nodes[:10]}")

    fp16_mib = float(onnx_manifest["model_mib"])
    if fp16_mib >= 49.5:
        raise RuntimeError(f"Stage D7 FP16 ONNX too large: {fp16_mib:.3f} MiB (budget < 49.5 MiB)")

    for req_len in ("16", "64", "96", "208"):
        if req_len not in onnx_manifest["dynamic_length_parity"]:
            raise RuntimeError(f"Missing dynamic length parity check for T={req_len}")

    dev0_path = work_dir / "dev_metrics_epoch_0.json"
    dev1_path = work_dir / "dev_metrics_epoch_1.json"
    dev0_wer = json.loads(dev0_path.read_text(encoding="utf-8"))["ctc"]["wer"] if dev0_path.is_file() else None
    dev1_wer = json.loads(dev1_path.read_text(encoding="utf-8"))["ctc"]["wer"] if dev1_path.is_file() else None

    audit = {
        "status": "passed",
        "created_at_utc": utc_now(),
        "work_dir": str(work_dir.resolve()),
        "smoke_checkpoint": str(smoke_ckpt.resolve()),
        "detected_cfg": detected_cfg,
        "total_parameters": int(onnx_manifest["total_parameters"]),
        "amp_overflow_total": amp_overflows,
        "ema_num_updates": int(ema["num_updates"]),
        "loss_state_dict_tensors": len(loss_sd),
        "loss_state_dict_modules": sorted(lsd_prefixes),
        "local_gloss_class_weights_max": round(float(cw.max().item()), 4),
        "local_gloss_diagnostics": lg_diag,
        "epoch0_dev_wer": dev0_wer,
        "epoch1_dev_wer": dev1_wer,
        "losses": losses,
        "onnx_fp16_path": str(fp16_path.resolve()),
        "onnx_fp16_bytes": int(onnx_manifest["model_bytes"]),
        "onnx_fp16_mib": round(fp16_mib, 4),
        "onnx_auxiliary_nodes_found": aux_nodes,
        "onnx_dynamic_length_parity": onnx_manifest["dynamic_length_parity"],
        "onnx_dev20_parity": onnx_manifest["dev20_parity"],
    }
    atomic_write_json(work_dir / "smoke_audit.json", audit)
    return audit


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
    """Deterministic candidate index selection matching MAP / N-best MBR decoding."""
    n = len(nbest_scores)
    if n <= 1:
        return 0
    scores = [
        nbest_scores[idx] + lm_weight * lm_scores[idx] + word_bonus * nbest_lens[idx]
        for idx in range(n)
    ]
    if posterior_scale <= 0.0:
        best_idx = 0
        best_score = -math.inf
        for idx, total in enumerate(scores):
            if total > best_score:
                best_score = total
                best_idx = idx
        return best_idx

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


def run_two_stage_nested_oof_from_pool(
    pool: Sequence[dict],
    refs: Sequence[Sequence[int]],
    *,
    lm_weights: Sequence[float] = D7_OOF_LM_WEIGHTS,
    word_bonuses: Sequence[float] = D7_OOF_WORD_BONUSES,
    posterior_scales: Sequence[float] = D7_OOF_POSTERIOR_SCALES,
    beam_width: int = 16,
    nbest_size: int = 16,
    token_top_k: int = 12,
) -> dict:
    """2-Stage Decoupled Strict Nested 2-Fold OOF (fold0=even, fold1=odd).

    Stage 1 (Tier A - Pure Acoustic):
        On each training fold, select ``(T*, blank_bias*)`` purely from top-1 acoustic
        CTC hypotheses (``idx=0``) and blind-evaluate on the held-out fold.
    Stage 2 (Tier B MAP & Tier C MBR - Pocket ONNX LM):
        Lock each fold strictly to its Stage 1 ``(T*, blank_bias*)`` entry and search
        only the compact regularized ``(lm_weight, word_bonus, posterior_scale)`` grid
        on that training fold, then blind-evaluate on the held-out fold.
    """
    n_samples = len(refs)
    if n_samples < 2:
        raise ValueError(f"Need at least 2 samples for 2-fold OOF, got {n_samples}")
    if not pool:
        raise ValueError("pool must be non-empty")

    fold0 = [i for i in range(n_samples) if i % 2 == 0]
    fold1 = [i for i in range(n_samples) if i % 2 == 1]
    ref_f0 = sum(len(refs[i]) for i in fold0)
    ref_f1 = sum(len(refs[i]) for i in fold1)
    ref_all = ref_f0 + ref_f1

    # ── Stage 1: Tier A (Pure Acoustic) ──
    stage1_records = []
    for entry_idx, entry in enumerate(pool):
        c_errs = entry["cand_ref_errs"]
        err_f0 = sum(int(c_errs[i][0]) for i in fold0)
        err_f1 = sum(int(c_errs[i][0]) for i in fold1)
        temp = float(entry["temperature"])
        bias = float(entry["blank_bias"])
        prior_dist = abs(temp - 1.8) + abs(bias - (-0.35))
        stage1_records.append(
            {
                "entry_idx": entry_idx,
                "temperature": temp,
                "blank_bias": bias,
                "fold0_errors": err_f0,
                "fold0_wer": 100.0 * err_f0 / ref_f0,
                "fold1_errors": err_f1,
                "fold1_wer": 100.0 * err_f1 / ref_f1,
                "prior_dist": prior_dist,
            }
        )

    best_ac_f0 = min(
        stage1_records,
        key=lambda r: (r["fold0_errors"], r["prior_dist"], r["temperature"], r["blank_bias"]),
    )
    best_ac_f1 = min(
        stage1_records,
        key=lambda r: (r["fold1_errors"], r["prior_dist"], r["temperature"], r["blank_bias"]),
    )

    tier_a_hyps: list[list[int]] = [[] for _ in range(n_samples)]
    for i in fold1:
        tier_a_hyps[i] = list(pool[best_ac_f0["entry_idx"]]["nbests"][i][0]["tokens"])
    for i in fold0:
        tier_a_hyps[i] = list(pool[best_ac_f1["entry_idx"]]["nbests"][i][0]["tokens"])
    tier_a_oof_errors = int(best_ac_f0["fold1_errors"] + best_ac_f1["fold0_errors"])
    tier_a_oof_wer = 100.0 * tier_a_oof_errors / ref_all

    # ── Stage 2 Helper: Lock each fold strictly to its Stage 1 (T*, b*) entry ──
    def _fit_stage2_for_fixed_entry(
        entry_idx: int,
        train_indices: list[int],
        eval_indices: list[int],
        train_ref_tokens: int,
        eval_ref_tokens: int,
        allowed_scales: Sequence[float],
    ) -> dict:
        entry = pool[entry_idx]
        nb_scores = entry["nbest_scores"]
        nb_lens = entry["nbest_lens"]
        lms = entry["lm_scores"]
        mats = entry["edit_mats"]
        c_errs = entry["cand_ref_errs"]
        best = None
        for sc in allowed_scales:
            for lmw in lm_weights:
                for wb in word_bonuses:
                    fit_err = 0
                    for i in train_indices:
                        sel = _select_candidate_index(
                            nb_scores[i],
                            nb_lens[i],
                            lms[i],
                            mats[i],
                            lm_weight=float(lmw),
                            word_bonus=float(wb),
                            posterior_scale=float(sc),
                        )
                        fit_err += int(c_errs[i][sel])
                    prior_dist = (
                        0.10 * abs(float(lmw) - 0.10)
                        + 0.05 * abs(float(wb) - 0.20)
                        + 0.05 * abs(float(sc) - 0.50)
                    )
                    key_tuple = (fit_err, prior_dist, float(lmw), float(wb), float(sc))
                    if best is None or key_tuple < best["_key"]:
                        best = {
                            "entry_idx": entry_idx,
                            "temperature": float(entry["temperature"]),
                            "blank_bias": float(entry["blank_bias"]),
                            "lm_weight": float(lmw),
                            "word_bonus": float(wb),
                            "posterior_scale": float(sc),
                            "fit_errors": fit_err,
                            "fit_wer": 100.0 * fit_err / train_ref_tokens,
                            "_key": key_tuple,
                        }
        assert best is not None
        eval_err = 0
        eval_hyps: dict[int, list[int]] = {}
        for i in eval_indices:
            sel = _select_candidate_index(
                nb_scores[i],
                nb_lens[i],
                lms[i],
                mats[i],
                lm_weight=best["lm_weight"],
                word_bonus=best["word_bonus"],
                posterior_scale=best["posterior_scale"],
            )
            eval_err += int(c_errs[i][sel])
            eval_hyps[i] = list(entry["nbests"][i][sel]["tokens"])
        best.pop("_key", None)
        best["eval_errors"] = eval_err
        best["eval_wer"] = 100.0 * eval_err / eval_ref_tokens
        best["_eval_hyps"] = eval_hyps
        return best

    def _run_stage2_tier(allowed_scales: Sequence[float]) -> dict:
        fit_f0 = _fit_stage2_for_fixed_entry(
            best_ac_f0["entry_idx"], fold0, fold1, ref_f0, ref_f1, allowed_scales
        )
        fit_f1 = _fit_stage2_for_fixed_entry(
            best_ac_f1["entry_idx"], fold1, fold0, ref_f1, ref_f0, allowed_scales
        )
        oof_hyps: list[list[int]] = [[] for _ in range(n_samples)]
        for i, tok in fit_f0.pop("_eval_hyps").items():
            oof_hyps[i] = tok
        for i, tok in fit_f1.pop("_eval_hyps").items():
            oof_hyps[i] = tok
        oof_errors = int(fit_f0["eval_errors"] + fit_f1["eval_errors"])
        return {
            "fold0_fit_for_fold1": fit_f0,
            "fold1_fit_for_fold0": fit_f1,
            "oof_errors": oof_errors,
            "oof_wer": 100.0 * oof_errors / ref_all,
            "oof_hyps": oof_hyps,
        }

    tier_b = _run_stage2_tier(allowed_scales=(0.0,))
    tier_c = _run_stage2_tier(allowed_scales=posterior_scales)

    consensus_temp = round(0.5 * (best_ac_f0["temperature"] + best_ac_f1["temperature"]), 4)
    consensus_bias = round(0.5 * (best_ac_f0["blank_bias"] + best_ac_f1["blank_bias"]), 4)
    frozen_acoustic_config = {
        "temperature": consensus_temp,
        "blank_bias": consensus_bias,
        "beam_width": int(beam_width),
        "token_top_k": int(token_top_k),
    }

    b_f0 = tier_b["fold0_fit_for_fold1"]
    b_f1 = tier_b["fold1_fit_for_fold0"]
    c_f0 = tier_c["fold0_fit_for_fold1"]
    c_f1 = tier_c["fold1_fit_for_fold0"]
    s0 = float(c_f0["posterior_scale"])
    s1 = float(c_f1["posterior_scale"])

    # posterior_scale == 0.0 is a discrete sentinel for MAP (beta = +inf), never a continuous value.
    if tier_c["oof_errors"] >= tier_b["oof_errors"] or (s0 <= 0.0 and s1 <= 0.0):
        frozen_lm_weight = round(0.5 * (b_f0["lm_weight"] + b_f1["lm_weight"]), 4)
        frozen_word_bonus = round(0.5 * (b_f0["word_bonus"] + b_f1["word_bonus"]), 4)
        frozen_posterior_scale = 0.0
    elif s0 > 0.0 and s1 > 0.0:
        frozen_lm_weight = round(0.5 * (c_f0["lm_weight"] + c_f1["lm_weight"]), 4)
        frozen_word_bonus = round(0.5 * (c_f0["word_bonus"] + c_f1["word_bonus"]), 4)
        frozen_posterior_scale = round(0.5 * (s0 + s1), 4)
    else:
        frozen_lm_weight = round(0.5 * (c_f0["lm_weight"] + c_f1["lm_weight"]), 4)
        frozen_word_bonus = round(0.5 * (c_f0["word_bonus"] + c_f1["word_bonus"]), 4)
        frozen_posterior_scale = round(max(s0, s1), 4)

    frozen_pocket_lm_config = {
        "temperature": consensus_temp,
        "blank_bias": consensus_bias,
        "beam_width": int(beam_width),
        "nbest_size": int(nbest_size),
        "token_top_k": int(token_top_k),
        "lm_weight": frozen_lm_weight,
        "word_bonus": frozen_word_bonus,
        "posterior_scale": frozen_posterior_scale,
    }

    return {
        "reference_tokens": ref_all,
        "tier_a_pure_acoustic": {
            "fold0_fit_for_fold1": {
                "temperature": best_ac_f0["temperature"],
                "blank_bias": best_ac_f0["blank_bias"],
                "fit_errors": best_ac_f0["fold0_errors"],
                "fit_wer": best_ac_f0["fold0_wer"],
                "eval_errors": best_ac_f0["fold1_errors"],
                "eval_wer": best_ac_f0["fold1_wer"],
            },
            "fold1_fit_for_fold0": {
                "temperature": best_ac_f1["temperature"],
                "blank_bias": best_ac_f1["blank_bias"],
                "fit_errors": best_ac_f1["fold1_errors"],
                "fit_wer": best_ac_f1["fold1_wer"],
                "eval_errors": best_ac_f1["fold0_errors"],
                "eval_wer": best_ac_f1["fold0_wer"],
            },
            "oof_errors": tier_a_oof_errors,
            "oof_wer": tier_a_oof_wer,
            "oof_hyps": tier_a_hyps,
        },
        "tier_b_pocket_lm_map": tier_b,
        "tier_c_pocket_lm_mbr": tier_c,
        "frozen_acoustic_config": frozen_acoustic_config,
        "frozen_pocket_lm_config": frozen_pocket_lm_config,
    }


def _compact_error_summary(summary: dict) -> dict:
    return {
        k: v
        for k, v in summary.items()
        if k not in ("top_substitutions", "top_deletions", "top_insertions")
    }


def run_stage_d7_nested_oof_eval(
    *,
    winning_ckpt: Path,
    single_best_ckpt: Path,
    lm_onnx_path: Path,
    lm_manifest_path: Path,
    out_dir: Path,
    beam_width: int = 16,
    nbest_size: int = 16,
    token_top_k: int = 12,
) -> dict:
    """Run Stage D7 2-Stage Decoupled Strict Nested 2-Fold Dev-1077 OOF Evaluation."""
    from scripts.deploy.export_neural_gloss_lm_onnx import (
        _load_cached_dev_logits_for_checkpoint,
        ort_score_sequences,
        sha256_file,
    )
    from scripts.evaluation.evaluate_cslt_generalization_gap import (
        compute_train_token_frequencies,
        paired_bootstrap_wer_diff,
        summarize_frequency_buckets,
    )
    from scripts.evaluation.run_trajectory_soup import evaluate_cached_dev_logits
    from src.student_model.evaluate_cslt import calibrate_ctc_logits
    from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_nbest_decode
    from src.student_model.evaluation.error_analysis import (
        compare_predictions,
        sentence_errors,
        summarize_errors,
    )
    from src.student_model.evaluation.neural_gloss_lm import (
        levenshtein_distance,
        precompute_nbest_edit_distances,
    )

    t0 = time.perf_counter()
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.75)
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    global_index = json.loads(GLOBAL_INDEX.read_text(encoding="utf-8"))
    train_freq = compute_train_token_frequencies(global_index)
    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))["vocab"]
    id_to_gloss = {int(v): k for k, v in vocab.items()}
    allowed = {tid for tid in id_to_gloss if tid >= 4}

    lm_manifest = json.loads(lm_manifest_path.read_text(encoding="utf-8"))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_lm = ort.InferenceSession(str(lm_onnx_path), opts, providers=["CPUExecutionProvider"])

    bos_id = int(lm_manifest["bos_id"])
    eos_id = int(lm_manifest["eos_id"])
    pad_id = int(lm_manifest["pad_id"])
    max_len = int(lm_manifest["max_len"])

    print(f"[Stage D7 OOF] Caching Dev-1077 logits for winning ckpt: {winning_ckpt.name}", flush=True)
    cand_cached, cand_arch = _load_cached_dev_logits_for_checkpoint(
        winning_ckpt, global_index_path=GLOBAL_INDEX, device=device
    )

    single_best_record = None
    if single_best_ckpt.is_file():
        if single_best_ckpt.resolve() == winning_ckpt.resolve():
            sb_eval = evaluate_cached_dev_logits(
                cand_cached, id_to_gloss, beam_width=10, token_top_k=12, allowed_token_ids=allowed
            )
            single_best_record = {
                "checkpoint": str(single_best_ckpt.resolve()),
                "same_as_winning": True,
                "fixed_1p8_m0p3_beam10": sb_eval["fixed_1p8_m0p3"],
                "oof_2fold_beam10": sb_eval["oof_2fold"],
            }
        else:
            print(f"[Stage D7 OOF] Recording single-best ckpt baseline: {single_best_ckpt.name}", flush=True)
            sb_cached, _ = _load_cached_dev_logits_for_checkpoint(
                single_best_ckpt, global_index_path=GLOBAL_INDEX, device=device
            )
            sb_eval = evaluate_cached_dev_logits(
                sb_cached, id_to_gloss, beam_width=10, token_top_k=12, allowed_token_ids=allowed
            )
            del sb_cached
            gc.collect()
            single_best_record = {
                "checkpoint": str(single_best_ckpt.resolve()),
                "same_as_winning": False,
                "fixed_1p8_m0p3_beam10": sb_eval["fixed_1p8_m0p3"],
                "oof_2fold_beam10": sb_eval["oof_2fold"],
            }

    n_dev = len(cand_cached)
    refs = [it["ref_ids"] for it in cand_cached]
    ref_all = sum(len(r) for r in refs)

    pool: list[dict] = []
    lm_latencies_ms: list[float] = []
    for grid_idx, (temp, bias) in enumerate(
        [(float(t), float(b)) for t in D7_OOF_TEMPERATURES for b in D7_OOF_BLANK_BIASES]
    ):
        t_cfg = time.perf_counter()
        nbests: list[list[dict]] = []
        nbest_scores: list[list[float]] = []
        nbest_lens: list[list[int]] = []
        edit_mats: list[list[list[int]]] = []
        lm_scores: list[list[float]] = []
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
            s_lm = ort_score_sequences(
                sess_lm, cand_seqs, bos_id=bos_id, eos_id=eos_id, pad_id=pad_id, max_len=max_len
            )
            if grid_idx == 0:
                lm_latencies_ms.append((time.perf_counter() - t_lm) * 1000.0)
            lm_scores.append(s_lm)
            ref_seq = refs[sent_idx]
            cand_ref_errs.append([levenshtein_distance(ref_seq, seq) for seq in cand_seqs])

        ac_err = sum(e[0] for e in cand_ref_errs)
        oracle_err = sum(min(e) for e in cand_ref_errs)
        print(
            f"[Stage D7 Pool] T={temp:.2f} b={bias:+.2f} | ac@{beam_width}={100.0*ac_err/ref_all:.4f}% "
            f"({ac_err} errs) | oracle@{nbest_size}={100.0*oracle_err/ref_all:.4f}% "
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
                "lm_scores": lm_scores,
                "cand_ref_errs": cand_ref_errs,
                "ac_wer_all": 100.0 * ac_err / ref_all,
                "oracle_wer_all": 100.0 * oracle_err / ref_all,
            }
        )

    oof = run_two_stage_nested_oof_from_pool(
        pool,
        refs,
        lm_weights=D7_OOF_LM_WEIGHTS,
        word_bonuses=D7_OOF_WORD_BONUSES,
        posterior_scales=D7_OOF_POSTERIOR_SCALES,
        beam_width=beam_width,
        nbest_size=nbest_size,
        token_top_k=token_top_k,
    )

    def _build_rows(hyps: list[list[int]]) -> list[dict]:
        return [
            sentence_errors(
                cand_cached[i]["vid"],
                cand_cached[i]["ref_ids"],
                hyps[i],
                id_to_gloss,
                cand_cached[i]["input_len"],
            )
            for i in range(n_dev)
        ]

    tier_a_rows = _build_rows(oof["tier_a_pure_acoustic"].pop("oof_hyps"))
    tier_b_rows = _build_rows(oof["tier_b_pocket_lm_map"].pop("oof_hyps"))
    tier_c_rows = _build_rows(oof["tier_c_pocket_lm_mbr"].pop("oof_hyps"))

    tier_a_sum = summarize_errors(tier_a_rows)
    tier_b_sum = summarize_errors(tier_b_rows)
    tier_c_sum = summarize_errors(tier_c_rows)

    assert int(tier_a_sum["errors"]) == oof["tier_a_pure_acoustic"]["oof_errors"]
    assert int(tier_b_sum["errors"]) == oof["tier_b_pocket_lm_map"]["oof_errors"]
    assert int(tier_c_sum["errors"]) == oof["tier_c_pocket_lm_mbr"]["oof_errors"]

    d5_anchor_fixed_rows = (
        json.loads(D5_ANCHOR_FIXED_PREDS.read_text(encoding="utf-8"))
        if D5_ANCHOR_FIXED_PREDS.is_file()
        else None
    )
    d5_anchor_oof_rows = (
        json.loads(D5_ANCHOR_OOF_PREDS.read_text(encoding="utf-8"))
        if D5_ANCHOR_OOF_PREDS.is_file()
        else None
    )
    d5_soup_oof_rows = (
        json.loads(D5_SOUP_OOF_PREDS.read_text(encoding="utf-8"))
        if D5_SOUP_OOF_PREDS.is_file()
        else None
    )

    def _enrich_tier(tier_dict: dict, rows: list[dict], summary_obj: dict) -> dict:
        out = {
            **tier_dict,
            "summary": _compact_error_summary(summary_obj),
            "train_frequency_buckets": summarize_frequency_buckets(rows, train_freq),
        }
        if d5_anchor_fixed_rows is not None:
            out["bootstrap_vs_d5_anchor_fixed"] = paired_bootstrap_wer_diff(
                d5_anchor_fixed_rows, rows, seed=42
            )
            out["paired_vs_d5_anchor_fixed"] = {
                k: v for k, v in compare_predictions(d5_anchor_fixed_rows, rows).items() if k != "sentences"
            }
        if d5_anchor_oof_rows is not None:
            out["bootstrap_vs_d5_anchor_oof"] = paired_bootstrap_wer_diff(
                d5_anchor_oof_rows, rows, seed=42
            )
        if d5_soup_oof_rows is not None:
            out["bootstrap_vs_d5_soup_oof"] = paired_bootstrap_wer_diff(
                d5_soup_oof_rows, rows, seed=42
            )
        return out

    tier_a_full = _enrich_tier(oof["tier_a_pure_acoustic"], tier_a_rows, tier_a_sum)
    tier_b_full = _enrich_tier(oof["tier_b_pocket_lm_map"], tier_b_rows, tier_b_sum)
    tier_c_full = _enrich_tier(oof["tier_c_pocket_lm_mbr"], tier_c_rows, tier_c_sum)

    gate_pure_acoustic = float(tier_a_sum["wer"]) <= 34.15
    gate_pocket_lm = float(tier_c_sum["wer"]) <= 33.55

    atomic_write_json(out_dir / "tier_a_pure_acoustic_oof_predictions.json", tier_a_rows)
    atomic_write_json(out_dir / "tier_b_pocket_lm_map_oof_predictions.json", tier_b_rows)
    atomic_write_json(out_dir / "tier_c_pocket_lm_mbr_oof_predictions.json", tier_c_rows)

    payload = {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "evaluation_protocol": "two_stage_decoupled_strict_nested_2fold_dev_oof",
        "test_split_accessed": False,
        "dev_sentences": n_dev,
        "reference_tokens": ref_all,
        "winning_checkpoint": str(winning_ckpt.resolve()),
        "winning_checkpoint_sha256": sha256_file(winning_ckpt),
        "architecture": cand_arch,
        "single_best_checkpoint_record": single_best_record,
        "onnx_gloss_lm": {
            "path": str(lm_onnx_path.resolve()),
            "sha256": sha256_file(lm_onnx_path),
            "bytes": lm_onnx_path.stat().st_size,
            "dev1077_nbest_latency_4t_ms": {
                "mean_ms": float(np.mean(lm_latencies_ms)),
                "p50_ms": float(np.median(lm_latencies_ms)),
                "p95_ms": float(np.percentile(lm_latencies_ms, 95)),
            },
        },
        "search_space": {
            "beam_width": beam_width,
            "nbest_size": nbest_size,
            "token_top_k": token_top_k,
            "stage1_temperatures": list(D7_OOF_TEMPERATURES),
            "stage1_blank_biases": list(D7_OOF_BLANK_BIASES),
            "stage2_lm_weights": list(D7_OOF_LM_WEIGHTS),
            "stage2_word_bonuses": list(D7_OOF_WORD_BONUSES),
            "stage2_posterior_scales": list(D7_OOF_POSTERIOR_SCALES),
            "fold_assignment": "fold0=even_indices, fold1=odd_indices",
            "bootstrap_seed": 42,
        },
        "pool_overview": [
            {
                "temperature": e["temperature"],
                "blank_bias": e["blank_bias"],
                "ac_wer_all": e["ac_wer_all"],
                "oracle_wer_all": e["oracle_wer_all"],
            }
            for e in pool
        ],
        "tier_a_pure_acoustic": tier_a_full,
        "tier_b_pocket_lm_map": tier_b_full,
        "tier_c_pocket_lm_mbr": tier_c_full,
        "paired_tier_c_vs_tier_a": paired_bootstrap_wer_diff(tier_a_rows, tier_c_rows, seed=42),
        "dev_gates": {
            "gate_pure_acoustic_dev_le_34_15": gate_pure_acoustic,
            "gate_pocket_lm_dev_le_33_55": gate_pocket_lm,
            "all_dev_gates_passed": bool(gate_pure_acoustic and gate_pocket_lm),
        },
        "frozen_acoustic_config": oof["frozen_acoustic_config"],
        "frozen_pocket_lm_config": oof["frozen_pocket_lm_config"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(out_dir / "nested_oof_summary.json", payload)
    print(
        f"\n[Stage D7 2-Stage Nested OOF DONE]\n"
        f"  Tier A Pure Acoustic:  {tier_a_sum['wer']:.4f}% ({tier_a_sum['errors']} errs) | gate<=34.15: {gate_pure_acoustic}\n"
        f"  Tier B + Pocket LM MAP:{tier_b_sum['wer']:.4f}% ({tier_b_sum['errors']} errs)\n"
        f"  Tier C + Pocket LM MBR:{tier_c_sum['wer']:.4f}% ({tier_c_sum['errors']} errs) | gate<=33.55: {gate_pocket_lm}\n",
        flush=True,
    )
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="20261201_d7")
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--lm-onnx", type=Path, default=DEFAULT_GLOSS_LM_ONNX)
    parser.add_argument("--lm-manifest", type=Path, default=DEFAULT_GLOSS_LM_MANIFEST)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.smoke:
        sdir = args.smoke_dir or (PROJECT_ROOT / f"output/smoke_stage_d7_{args.tag}")
        cmd = build_stage_d7_cmd(sdir, seed=args.seed, smoke=True)
        rc = run_logged(cmd, sdir / "smoke.log")
        if rc != 0:
            return rc
        audit = verify_smoke_d7(sdir)
        print("Stage D7 smoke PASSED:", json.dumps(audit, indent=2), flush=True)
        return 0

    if not args.lm_onnx.is_file():
        raise FileNotFoundError(f"Required Pocket ONNX Gloss LM not found: {args.lm_onnx}")
    if not args.lm_manifest.is_file():
        raise FileNotFoundError(f"Required Pocket ONNX Gloss LM manifest not found: {args.lm_manifest}")

    manifest_path = PROJECT_ROOT / f"work_dir/CSL/stage_d7_queue_{args.tag}_manifest.json"
    if args.resume and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"tag": args.tag, "created_at": utc_now(), "stages": {}}

    def save_manifest() -> None:
        manifest["updated_at"] = utc_now()
        atomic_write_json(manifest_path, manifest)

    d7_dir = PROJECT_ROOT / f"work_dir/CSL/stage_d7_conformer_v2_seed{args.seed}_{args.tag}"
    d7_soup_dir = PROJECT_ROOT / f"output/stage_d7_soup_{args.tag}"
    d7_oof_dir = PROJECT_ROOT / f"output/stage_d7_eval_{args.tag}"
    d7_onnx_dir = PROJECT_ROOT / f"output/stage_d7_onnx_export_{args.tag}"

    # ── Stage 1: Stage D7 Training ──
    if manifest["stages"].get("stage_d7_train", {}).get("status") != "completed":
        resume_ckpt = None
        if args.resume:
            latest = find_latest_epoch_ckpt(d7_dir)
            if latest is not None:
                resume_ckpt = latest[1]
                print(f"[Stage D7 Train] Resuming from {resume_ckpt}", flush=True)
        manifest["stages"]["stage_d7_train"] = {
            "status": "running",
            "work_dir": str(d7_dir),
            "started_at": utc_now(),
        }
        save_manifest()
        rc = run_logged(
            build_stage_d7_cmd(d7_dir, resume_ckpt=resume_ckpt, epochs=args.epochs, seed=args.seed),
            d7_dir / "queue_train.log",
        )
        if rc != 0:
            manifest["stages"]["stage_d7_train"]["status"] = f"failed_rc_{rc}"
            save_manifest()
            return rc
        manifest["stages"]["stage_d7_train"]["status"] = "completed"
        manifest["stages"]["stage_d7_train"]["completed_at"] = utc_now()
        save_manifest()

    # ── Stage 2: Same-Trajectory Late Checkpoint Soup (ema_bn) ──
    if manifest["stages"].get("stage_d7_soup", {}).get("status") != "completed":
        manifest["stages"]["stage_d7_soup"] = {
            "status": "running",
            "output_dir": str(d7_soup_dir),
            "started_at": utc_now(),
        }
        save_manifest()
        rc = run_logged(build_stage_d7_soup_cmd(d7_dir, d7_soup_dir), d7_soup_dir / "soup.log")
        if rc != 0:
            manifest["stages"]["stage_d7_soup"]["status"] = f"failed_rc_{rc}"
            save_manifest()
            return rc
        manifest["stages"]["stage_d7_soup"]["status"] = "completed"
        manifest["stages"]["stage_d7_soup"]["completed_at"] = utc_now()
        save_manifest()

    # Resolve winning checkpoint (adopted soup vs single best)
    soup_summary = json.loads((d7_soup_dir / "soup_summary.json").read_text(encoding="utf-8"))
    single_best_ckpt = d7_dir / "best_model_by_dev_wer.pt"
    if soup_summary.get("winning_soup", {}).get("adopted_over_anchor"):
        winning_ckpt = Path(soup_summary["winning_soup"]["best_checkpoint"])
    else:
        winning_ckpt = single_best_ckpt

    # ── Stage 3: 2-Stage Decoupled Strict Nested 2-Fold Dev-1077 OOF ──
    if manifest["stages"].get("stage_d7_nested_oof_eval", {}).get("status") != "completed":
        manifest["stages"]["stage_d7_nested_oof_eval"] = {
            "status": "running",
            "output_dir": str(d7_oof_dir),
            "winning_checkpoint": str(winning_ckpt),
            "started_at": utc_now(),
        }
        save_manifest()
        oof_payload = run_stage_d7_nested_oof_eval(
            winning_ckpt=winning_ckpt,
            single_best_ckpt=single_best_ckpt,
            lm_onnx_path=args.lm_onnx,
            lm_manifest_path=args.lm_manifest,
            out_dir=d7_oof_dir,
        )
        manifest["stages"]["stage_d7_nested_oof_eval"]["status"] = "completed"
        manifest["stages"]["stage_d7_nested_oof_eval"]["dev_gates"] = oof_payload["dev_gates"]
        manifest["stages"]["stage_d7_nested_oof_eval"]["completed_at"] = utc_now()
        save_manifest()
        del oof_payload
        gc.collect()

    # ── Stage 4: Parameterized FP16 ONNX Export (< 50 MiB) + Dev-20 Parity ──
    if manifest["stages"].get("stage_d7_onnx_export", {}).get("status") != "completed":
        from scripts.deploy.export_onnx_models import export_d5_onnx

        oof_data = json.loads((d7_oof_dir / "nested_oof_summary.json").read_text(encoding="utf-8"))
        manifest["stages"]["stage_d7_onnx_export"] = {
            "status": "running",
            "output_dir": str(d7_onnx_dir),
            "checkpoint": str(winning_ckpt),
            "started_at": utc_now(),
        }
        save_manifest()
        onnx_manifest = export_d5_onnx(
            d7_onnx_dir,
            checkpoint_path=winning_ckpt,
            model_stem=f"csl_daily_holistic77_conformer_v2_d7_{args.tag}",
            decoder_cfg=oof_data["frozen_acoustic_config"],
        )
        manifest["stages"]["stage_d7_onnx_export"]["status"] = "completed"
        manifest["stages"]["stage_d7_onnx_export"]["model_asset"] = onnx_manifest["model_asset"]
        manifest["stages"]["stage_d7_onnx_export"]["model_mib"] = onnx_manifest["model_mib"]
        manifest["stages"]["stage_d7_onnx_export"]["completed_at"] = utc_now()
        save_manifest()

    print("\n=== ALL STAGE D7 DEV & ONNX STAGES COMPLETED SUCCESSFULLY ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
