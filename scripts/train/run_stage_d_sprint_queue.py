#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Unattended resumable Stage D sprint orchestrator (D1 Neural LM -> D2 Early-Fusion -> D3 Seed123 -> D4 Ensemble).

Supports:
- ``--smoke``: fast 32-microbatch CUDA preflight on Stage D2 (HolisticEarlyFusionEncoder + triple MSKA KD)
  plus TorchScript CPU latency/size check.
- ``--resume``: resumes any interrupted stage from its latest epoch checkpoint and skips completed stages.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.teacher_cache import atomic_write_json

E0_CKPT = PROJECT_ROOT / "work_dir/CSL/local_gloss_20261113/local/best_model_by_dev_wer.pt"
E0_PREDS = PROJECT_ROOT / "work_dir/CSL/local_gloss_20261113/local/dev_predictions_epoch_6.json"
E2_CKPT = PROJECT_ROOT / "work_dir/CSL/e2_bilstm_vac_seed42_20261123_lowram/best_model_by_dev_wer.pt"
E2_CAL_PREDS = PROJECT_ROOT / "output/e2_bilstm_vac_eval_20261123_lowram/dev_predictions_calibrated_grid_best.json"
STAGE_C_S42_CKPT = PROJECT_ROOT / "work_dir/CSL/stage_c_hybrid_kd_seed42_20261126_lowram/best_model_by_dev_wer.pt"
STAGE_C_S42_PREDS = PROJECT_ROOT / "output/stage_c_eval_seed42_20261126_lowram/dev_predictions_calibrated_grid_best.json"

SKELETONS77_DIR = PROJECT_ROOT / "processed/csl_daily/skeletons77"
SEQUENCE_KD_CACHE = PROJECT_ROOT / "processed/csl_daily/mska_sequence_train_20261111/sequence_cache.json"
MSKA_FUSED_CACHE = PROJECT_ROOT / "processed/csl_daily/mska_teacher_all_fp32_rawlen/fused"
GLOBAL_INDEX = PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json"
VOCAB_PATH = PROJECT_ROOT / "data/csl_daily/vocabularies/gloss_vocab.json"

EPOCH_RE = re.compile(r"^epoch_(\d+)_loss_.*\.pt$")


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


def build_stage_d1_train_and_eval_cmds(lm_dir: Path, eval_dir: Path) -> list[tuple[str, list[str]]]:
    lm_ckpt = lm_dir / "best_neural_gloss_lm.pt"
    # 1. Train NeuralGlossLM + evaluate on Stage C single student (T=1.9, b=0.0)
    cmd_single = [
        sys.executable, "-u", "-X", "utf8",
        str(PROJECT_ROOT / "scripts/train/train_neural_gloss_lm.py"),
        "--out_dir", str(lm_dir),
        "--epochs", "25",
        "--batch_size", "64",
        "--d_model", "256",
        "--nhead", "4",
        "--num_layers", "3",
        "--dim_feedforward", "768",
        "--dropout", "0.25",
        "--lr", "1e-3",
        "--seed", "20261127",
        "--beam_width", "24",
        "--nbest_size", "24",
        "--blank_bias", "0.0",
        "--eval_name", "stage_c_seed42_single",
        "--baseline_rows_json", str(STAGE_C_S42_PREDS),
        "--model_spec", f"{STAGE_C_S42_CKPT}|holistic77|{SKELETONS77_DIR}|1.0|1.9",
    ]
    # 2. Reuse trained LM to rescore the 3-Model Heterogeneous Ensemble (35.70% pure acoustic)
    cmd_ens3 = [
        sys.executable, "-u", "-X", "utf8",
        str(PROJECT_ROOT / "scripts/train/train_neural_gloss_lm.py"),
        "--out_dir", str(eval_dir),
        "--lm_checkpoint", str(lm_ckpt),
        "--beam_width", "24",
        "--nbest_size", "24",
        "--blank_bias", "-0.30",
        "--eval_name", "ens3_stageC_e2_e0",
        "--baseline_rows_json", str(E0_PREDS),
        "--model_spec", f"{STAGE_C_S42_CKPT}|holistic77|{SKELETONS77_DIR}|0.50|1.9",
        "--model_spec", f"{E2_CKPT}|hand42|none|0.25|1.8",
        "--model_spec", f"{E0_CKPT}|hand42|none|0.25|1.0",
    ]
    return [("d1_train_and_single", cmd_single), ("d1_ens3_rescore", cmd_ens3)]


def build_stage_d2_cmd(
    work_dir: Path,
    *,
    resume_ckpt: Path | None = None,
    epochs: int = 45,
    seed: int = 42,
    smoke: bool = False,
) -> list[str]:
    cmd = [
        sys.executable, "-u", "-X", "utf8",
        str(PROJECT_ROOT / "src/student_model/train_cslt.py"),
        "--skeleton_layout", "holistic77",
        "--skeleton_dir", str(SKELETONS77_DIR),
        "--encoder_arch", "holistic_early_fusion",
        "--holistic_parts", "all",
        "--holistic_context_head", "none",
        "--encoder_dropout", "0.20",
        "--encoder_drop_path", "0.10",
        "--sequence_head", "bilstm",
        "--seq_hidden", "256",
        "--seq_layers", "2",
        "--seq_dropout", "0.25",
        "--optimizer", "adamw",
        "--lr", "1e-3",
        "--encoder_lr_scale", "1.0",
        "--adapter_lr_scale", "1.0",
        "--sequence_head_lr_scale", "1.0",
        "--weight_decay", "2e-2",
        "--batch_size", "2",
        "--accumulation_steps", "8",
        "--num_workers", "0",
        "--cache_limit", "0",
        "--torch_threads", "1",
        "--cuda_memory_fraction", "0.75",
        "--fp16",
        "--amp_init_scale", "1024.0",
        "--require_cuda",
        "--ctc_normalization", "token",
        "--lr_scheduler", "cosine",
        "--warmup_epochs", "0" if smoke else "3",
        "--min_lr", "1e-5",
        # Keep EMA warmup ON for from-scratch training! No BN layers -> ema_bn_decay=0.0
        "--ema_decay", "0.999",
        "--conv_ctc_weight", "1.0",
        "--va_weight", "0.25",
        "--va_final_weight", "0.03",
        "--va_temperature", "8.0",
        "--local_gloss_weight", "0.05",
        "--local_gloss_min_confidence", "0.3",
        "--kd_type", "ctc_sequence",
        "--sequence_kd_cache", str(SEQUENCE_KD_CACHE),
        "--fused_kd_weight", "0.35",
        "--feat_kd_cache_root", str(MSKA_FUSED_CACHE),
        "--feat_kd_weight", "0.60",
        "--teacher_feature_dim", "512",
        "--hybrid_window_kd_weight", "0.25",
        "--kd_window_radius", "1",
        "--kd_blank_frame_weight", "0.05",
        "--kd_temperature", "2.0",
        "--spatial_augment_probability", "0.7",
        "--spatial_augment_rotation_deg", "12.0",
        "--spatial_augment_scale_min", "0.88",
        "--spatial_augment_scale_max", "1.12",
        "--spatial_augment_translation", "0.03",
        "--time_mask_probability", "0.6",
        "--time_mask_max_masks", "2",
        "--time_mask_max_ratio", "0.12",
        "--joint_drop_probability", "0.4",
        "--joint_drop_min_fingers", "1",
        "--joint_drop_max_fingers", "3",
        "--joint_drop_hand_frame_ratio", "0.06",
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
    if smoke:
        cmd.extend(["--max_train_batches", "32"])
    else:
        cmd.extend(["--early_stopping_patience", "7", "--early_stopping_start_epoch", "18"])
    return cmd


def build_stage_d3_cmd(
    work_dir: Path,
    *,
    resume_ckpt: Path | None = None,
    epochs: int = 20,
    seed: int = 123,
    smoke: bool = False,
) -> list[str]:
    """Second-seed Stage C (seed=123, holistic77 + geom_asym + triple MSKA KD + stronger reg)."""
    cmd = [
        sys.executable, "-u", "-X", "utf8",
        str(PROJECT_ROOT / "src/student_model/train_cslt.py"),
        "--skeleton_layout", "holistic77",
        "--skeleton_dir", str(SKELETONS77_DIR),
        "--encoder_arch", "stgcn",
        "--holistic_parts", "hands",
        "--holistic_context_head", "geom_asym",
        "--holistic_context_dropout", "0.20",
        "--sequence_head", "bilstm",
        "--seq_hidden", "256",
        "--seq_layers", "2",
        "--seq_dropout", "0.25",
        "--encoder_dropout", "0.15",
        "--optimizer", "adamw",
        "--lr", "2.5e-4",
        "--encoder_lr_scale", "0.25",
        "--anchor_lr_scale", "0.6",
        "--adapter_lr_scale", "0.5",
        "--sequence_head_lr_scale", "0.6",
        "--weight_decay", "2e-2",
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
        "--ema_decay", "0.999",
        "--ema_bn_decay", "0.99",
        "--no_ema_warmup",
        "--conv_ctc_weight", "1.0",
        "--va_weight", "0.08",
        "--va_final_weight", "0.01",
        "--va_temperature", "8.0",
        "--local_gloss_weight", "0.05",
        "--local_gloss_min_confidence", "0.3",
        "--kd_type", "ctc_sequence",
        "--sequence_kd_cache", str(SEQUENCE_KD_CACHE),
        "--fused_kd_weight", "0.25",
        "--feat_kd_cache_root", str(MSKA_FUSED_CACHE),
        "--feat_kd_weight", "0.40",
        "--teacher_feature_dim", "512",
        "--hybrid_window_kd_weight", "0.15",
        "--kd_window_radius", "1",
        "--kd_blank_frame_weight", "0.05",
        "--kd_temperature", "2.0",
        "--spatial_augment_probability", "0.6",
        "--spatial_augment_rotation_deg", "10.0",
        "--spatial_augment_scale_min", "0.9",
        "--spatial_augment_scale_max", "1.1",
        "--spatial_augment_translation", "0.025",
        "--time_mask_probability", "0.55",
        "--time_mask_max_masks", "2",
        "--time_mask_max_ratio", "0.12",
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
        cmd.extend(["--load_hand42_model_checkpoint", str(E2_CKPT)])
    if smoke:
        cmd.extend(["--max_train_batches", "32"])
    else:
        cmd.extend(["--early_stopping_patience", "5", "--early_stopping_start_epoch", "8"])
    return cmd


def build_eval_cmd(ckpt: Path, out_dir: Path) -> list[str]:
    return [
        sys.executable, "-u", "-X", "utf8",
        str(PROJECT_ROOT / "scripts/evaluation/evaluate_cslt_generalization_gap.py"),
        "--checkpoint", str(ckpt),
        "--output-dir", str(out_dir),
        "--skeleton-layout", "holistic77",
        "--skeleton-dir", str(SKELETONS77_DIR),
        "--batch-size", "8",
        "--num-workers", "0",
        "--cache-limit", "0",
        "--beam-width", "10",
        "--token-top-k", "12",
        "--ctc-temperature", "1.0",
        "--ctc-blank-bias", "0.0",
        "--calibrate-grid",
        "--eval-3gram-lm",
        "--lm-weight", "0.05",
        "--word-bonus", "0.30",
        "--anchor-predictions", str(STAGE_C_S42_PREDS),
    ]


def verify_smoke_d2(work_dir: Path) -> dict:
    ckpts = list(work_dir.glob("epoch_1_loss_*.pt"))
    if len(ckpts) != 1:
        raise RuntimeError(f"Expected 1 epoch_1 checkpoint in {work_dir}, found {len(ckpts)}")
    ckpt = torch.load(ckpts[0], map_location="cpu", weights_only=False)
    if ckpt.get("amp_overflow_total", 0) != 0:
        raise RuntimeError(f"Smoke had AMP overflows: {ckpt.get('amp_overflow_total')}")
    ema = ckpt.get("ema_state_dict")
    if not ema or ema.get("num_updates", 0) < 4:
        raise RuntimeError(f"Expected >= 4 EMA updates (32 batches / accum 8), got {ema and ema.get('num_updates')}")
    for st_name, st in [("model", ckpt["model_state_dict"]), ("ema", ema["module_state_dict"])]:
        if not all(torch.isfinite(v).all().item() for v in st.values() if torch.is_floating_point(v)):
            raise RuntimeError(f"Non-finite tensors in {st_name}")

    # Measure CPU TorchScript latency & footprint
    from scripts.deploy.export_for_android import (
        CslDailyAndroidWrapper,
        _build_model,
        _detect_sequence_head_config,
    )
    st = {k.removeprefix("module."): v for k, v in ema["module_state_dict"].items()}
    cfg = _detect_sequence_head_config(st)
    m = _build_model(**cfg)
    m.load_state_dict(st, strict=True)
    wrapper = CslDailyAndroidWrapper(m).eval()
    ex96 = torch.randn(1, 3, 96, 77, 1)
    ex64 = torch.randn(1, 3, 64, 77, 1)
    with torch.inference_mode():
        traced = torch.jit.freeze(torch.jit.trace(wrapper, ex96, strict=False).eval())
        eager_64 = wrapper(ex64)
        traced_64 = traced(ex64)
        max_diff = float((eager_64 - traced_64).abs().max().item())
        ts_path = work_dir / "smoke_early_fusion_traced.pt"
        traced.save(str(ts_path))
        size_mb = ts_path.stat().st_size / (1024 * 1024)
        # Warmup + 5-run CPU latency (96 frames)
        _ = traced(ex96)
        t0 = time.perf_counter()
        for _ in range(5):
            _ = traced(ex96)
        cpu_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    audit = {
        "status": "passed",
        "work_dir": str(work_dir.resolve()),
        "encoder_arch": cfg["encoder_arch"],
        "params": sum(p.numel() for p in m.parameters()),
        "traced_size_mb": round(size_mb, 2),
        "cpu_latency_96f_ms": round(cpu_ms, 1),
        "varlen_max_diff": max_diff,
        "amp_overflow_total": ckpt["amp_overflow_total"],
        "ema_num_updates": ema["num_updates"],
        "ctc_loss": ckpt["ctc_loss"],
        "conv_ctc_loss": ckpt.get("conv_ctc_loss"),
        "va_loss": ckpt.get("va_loss"),
        "local_gloss_loss": ckpt.get("local_gloss_loss"),
        "kd_loss": ckpt.get("kd_loss"),
        "feat_kd_loss": ckpt.get("feat_kd_loss"),
        "hybrid_window_kd_loss": ckpt.get("hybrid_window_kd_loss"),
    }
    atomic_write_json(work_dir / "smoke_audit.json", audit)
    return audit


def read_calibrated_temp(eval_dir: Path, default_temp: float = 1.8) -> float:
    summary_path = eval_dir / "summary.json"
    if not summary_path.is_file():
        return default_temp
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    best = data.get("calibration_grid", {}).get("best", {})
    return float(best.get("temperature", default_temp))


def run_final_diverse_ensemble(
    *,
    lm_ckpt: Path,
    d2_ckpt: Path,
    d2_eval_dir: Path,
    d3_ckpt: Path,
    d3_eval_dir: Path,
    out_dir: Path,
) -> dict:
    """Evaluate diverse multi-architecture ensembles + Neural Gloss LM 2-fold OOF rescoring."""
    from scripts.train.train_neural_gloss_lm import (
        build_logprob_ensemble,
        cache_dev_logits,
        evaluate_neural_lm_rescoring,
        load_neural_lm,
    )
    from src.student_model.evaluate_cslt import calibrate_ctc_logits
    from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_decode
    from src.student_model.evaluation.cslt_metrics import calculate_wer
    from src.student_model.evaluation.error_analysis import (
        compare_predictions,
        sentence_errors,
        summarize_errors,
    )
    from scripts.evaluation.evaluate_cslt_generalization_gap import paired_bootstrap_wer_diff

    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.75)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))["vocab"]
    id_to_gloss = {v: k for k, v in vocab.items()}
    allowed = {tid for tid in id_to_gloss if tid >= 4}
    e0_rows = json.loads(E0_PREDS.read_text(encoding="utf-8"))
    sc_rows = json.loads(STAGE_C_S42_PREDS.read_text(encoding="utf-8"))

    t_d2 = read_calibrated_temp(d2_eval_dir, 1.8)
    t_d3 = read_calibrated_temp(d3_eval_dir, 1.9)
    print(f"[Stage D4] Caching Dev-1077 logits for all 5 models (T_d2={t_d2}, T_d3={t_d3})...", flush=True)

    sc42_items = cache_dev_logits(STAGE_C_S42_CKPT, "holistic77", str(SKELETONS77_DIR), GLOBAL_INDEX, device)
    d2_items = cache_dev_logits(d2_ckpt, "holistic77", str(SKELETONS77_DIR), GLOBAL_INDEX, device)
    d3_items = cache_dev_logits(d3_ckpt, "holistic77", str(SKELETONS77_DIR), GLOBAL_INDEX, device)
    e2_items = cache_dev_logits(E2_CKPT, "hand42", None, GLOBAL_INDEX, device)
    e0_items = cache_dev_logits(E0_CKPT, "hand42", None, GLOBAL_INDEX, device)

    def sweep_combo(name: str, item_list: list[list[dict]], temps: list[float], weight_grid: list[list[float]]):
        best = None
        for ws in weight_grid:
            ens = build_logprob_ensemble(item_list, ws, temps)
            for bias in (-0.45, -0.30, -0.20, -0.10, 0.0):
                refs, hyps = [], []
                for it in ens:
                    cal = calibrate_ctc_logits(it["logits"], blank_id=2004, temperature=1.0, blank_bias=bias)
                    hyps.append(ctc_prefix_beam_decode(cal, blank_id=2004, beam_width=10, token_top_k=12, allowed_token_ids=allowed))
                    refs.append(it["ref_ids"])
                w = float(calculate_wer(refs, hyps))
                if best is None or w < best["wer"]:
                    best = {"name": name, "weights": ws, "temps": temps, "blank_bias": bias, "wer": w, "hyps": hyps, "ens": ens}
        rows = [sentence_errors(it["vid"], it["ref_ids"], h, id_to_gloss, it["input_len"]) for it, h in zip(best["ens"], best["hyps"])]
        best["summary"] = summarize_errors(rows)
        best["rows"] = rows
        print(
            f"[Stage D4] {name}: w={best['weights']} b={best['blank_bias']} -> "
            f"Pure Acoustic WER={best['summary']['wer']:.4f}% (err={best['summary']['errors']} "
            f"S={best['summary']['substitutions']} D={best['summary']['deletions']} I={best['summary']['insertions']})",
            flush=True,
        )
        return best

    # Candidate A: 3-model All-Holistic77 Diverse Ensemble (Stage C s42 + D2 EarlyFusion + D3 s123)
    ens_hol3 = sweep_combo(
        "ens3_holistic_s42_d2_d3",
        [sc42_items, d2_items, d3_items],
        [1.9, t_d2, t_d3],
        [
            [0.35, 0.30, 0.35],
            [0.30, 0.40, 0.30],
            [0.40, 0.20, 0.40],
            [0.25, 0.50, 0.25],
        ],
    )
    # Candidate B: 4-model Diverse (Stage C s42 + D2 EarlyFusion + D3 s123 + E0 Conv1d)
    ens_div4 = sweep_combo(
        "ens4_s42_d2_d3_e0",
        [sc42_items, d2_items, d3_items, e0_items],
        [1.9, t_d2, t_d3, 1.0],
        [
            [0.30, 0.25, 0.25, 0.20],
            [0.25, 0.30, 0.25, 0.20],
            [0.25, 0.25, 0.25, 0.25],
            [0.30, 0.20, 0.30, 0.20],
            [0.20, 0.40, 0.20, 0.20],
        ],
    )
    # Candidate C: 5-model Full Diverse (Stage C s42 + D2 EarlyFusion + D3 s123 + E2 BiLSTM + E0 Conv1d)
    ens_div5 = sweep_combo(
        "ens5_all_diverse",
        [sc42_items, d2_items, d3_items, e2_items, e0_items],
        [1.9, t_d2, t_d3, 1.8, 1.0],
        [
            [0.25, 0.25, 0.20, 0.15, 0.15],
            [0.25, 0.20, 0.25, 0.10, 0.20],
            [0.20, 0.30, 0.20, 0.10, 0.20],
            [0.25, 0.15, 0.25, 0.15, 0.20],
        ],
    )

    best_ens = min([ens_hol3, ens_div4, ens_div5], key=lambda d: d["summary"]["wer"])
    lm = load_neural_lm(lm_ckpt, device)
    lm_res = evaluate_neural_lm_rescoring(
        items=best_ens["ens"],
        lm=lm,
        device=device,
        id_to_gloss=id_to_gloss,
        allowed=allowed,
        temp=1.0,
        blank_bias=best_ens["blank_bias"],
        beam_width=24,
        nbest_size=24,
        baseline_rows=e0_rows,
    )
    oof_rows = lm_res.pop("oof_rows")
    full_rows = lm_res.pop("full_rows")
    atomic_write_json(out_dir / "best_ensemble_acoustic_predictions.json", best_ens["rows"])
    atomic_write_json(out_dir / "best_ensemble_neural_lm_oof_predictions.json", oof_rows)
    atomic_write_json(out_dir / "best_ensemble_neural_lm_full_predictions.json", full_rows)

    summary = {
        "candidates_pure_acoustic": {
            c["name"]: {
                "weights": c["weights"],
                "temps": c["temps"],
                "blank_bias": c["blank_bias"],
                "summary": c["summary"],
                "bootstrap_vs_e0": paired_bootstrap_wer_diff(e0_rows, c["rows"], seed=42),
                "bootstrap_vs_stage_c_s42": paired_bootstrap_wer_diff(sc_rows, c["rows"], seed=42),
            }
            for c in (ens_hol3, ens_div4, ens_div5)
        },
        "winner_name": best_ens["name"],
        "winner_neural_lm_rescoring": lm_res,
        "winner_oof_paired_vs_stage_c": compare_predictions(sc_rows, oof_rows),
        "winner_oof_bootstrap_vs_stage_c": paired_bootstrap_wer_diff(sc_rows, oof_rows, seed=42),
    }
    atomic_write_json(out_dir / "stage_d4_final_ensemble_summary.json", summary)
    print(
        f"\n[Stage D4 DONE] Winner={best_ens['name']} | "
        f"Pure Acoustic={best_ens['summary']['wer']:.4f}% | "
        f"NeuralLM 2-Fold OOF={lm_res['oof_2fold_summary']['wer']:.4f}% | "
        f"NeuralLM Full={lm_res['full_grid_best_summary']['wer']:.4f}% | "
        f"Oracle@24={lm_res['nbest_oracle_wer']:.4f}%",
        flush=True,
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="20261127_lowram")
    parser.add_argument("--d2-epochs", type=int, default=45)
    parser.add_argument("--d3-epochs", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.smoke:
        sdir = args.smoke_dir or (PROJECT_ROOT / f"output/smoke_stage_d2_{args.tag}")
        cmd = build_stage_d2_cmd(sdir, seed=42, smoke=True)
        rc = run_logged(cmd, sdir / "smoke.log")
        if rc != 0:
            sys.exit(rc)
        audit = verify_smoke_d2(sdir)
        print("Stage D2 smoke PASSED:", json.dumps(audit, indent=2), flush=True)
        return

    manifest_path = PROJECT_ROOT / f"work_dir/CSL/stage_d_sprint_{args.tag}_manifest.json"
    if args.resume and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"tag": args.tag, "created_at": utc_now(), "stages": {}}

    def save_manifest():
        manifest["updated_at"] = utc_now()
        atomic_write_json(manifest_path, manifest)

    d1_lm_dir = PROJECT_ROOT / f"work_dir/CSL/stage_d1_neural_gloss_lm_{args.tag}"
    d1_eval_dir = PROJECT_ROOT / f"output/stage_d1_neural_lm_eval_{args.tag}"
    d2_dir = PROJECT_ROOT / f"work_dir/CSL/stage_d2_early_fusion_seed42_{args.tag}"
    d2_eval_dir = PROJECT_ROOT / f"output/stage_d2_early_fusion_eval_{args.tag}"
    d3_dir = PROJECT_ROOT / f"work_dir/CSL/stage_d3_stage_c_seed123_{args.tag}"
    d3_eval_dir = PROJECT_ROOT / f"output/stage_d3_stage_c_seed123_eval_{args.tag}"
    d4_dir = PROJECT_ROOT / f"output/stage_d4_final_ensemble_{args.tag}"

    # ── Stage D1: Neural Gloss LM + immediate rescoring on Stage C & Ens3 ──
    if manifest["stages"].get("stage_d1", {}).get("status") != "completed":
        manifest["stages"]["stage_d1"] = {"status": "running", "lm_dir": str(d1_lm_dir), "started_at": utc_now()}
        save_manifest()
        for sub_name, cmd in build_stage_d1_train_and_eval_cmds(d1_lm_dir, d1_eval_dir):
            rc = run_logged(cmd, d1_lm_dir / f"{sub_name}.log")
            if rc != 0:
                manifest["stages"]["stage_d1"]["status"] = f"failed_rc_{rc}_{sub_name}"
                save_manifest()
                sys.exit(rc)
        manifest["stages"]["stage_d1"]["status"] = "completed"
        manifest["stages"]["stage_d1"]["completed_at"] = utc_now()
        save_manifest()

    # ── Stage D2: From-Scratch HolisticEarlyFusionEncoder + Triple MSKA KD ──
    if manifest["stages"].get("stage_d2", {}).get("status") != "completed":
        resume_ckpt = None
        if args.resume:
            latest = find_latest_epoch_ckpt(d2_dir)
            if latest is not None:
                resume_ckpt = latest[1]
                print(f"[Stage D2] Resuming from {resume_ckpt}", flush=True)
        manifest["stages"]["stage_d2"] = {"status": "running", "work_dir": str(d2_dir), "started_at": utc_now()}
        save_manifest()
        rc = run_logged(
            build_stage_d2_cmd(d2_dir, resume_ckpt=resume_ckpt, epochs=args.d2_epochs, seed=42),
            d2_dir / "train.log",
        )
        if rc != 0:
            manifest["stages"]["stage_d2"]["status"] = f"failed_rc_{rc}"
            save_manifest()
            sys.exit(rc)
        manifest["stages"]["stage_d2"]["status"] = "completed"
        manifest["stages"]["stage_d2"]["completed_at"] = utc_now()
        save_manifest()

    if manifest["stages"].get("stage_d2_eval", {}).get("status") != "completed":
        d2_best = d2_dir / "best_model_by_dev_wer.pt"
        manifest["stages"]["stage_d2_eval"] = {"status": "running", "output_dir": str(d2_eval_dir), "started_at": utc_now()}
        save_manifest()
        rc = run_logged(build_eval_cmd(d2_best, d2_eval_dir), d2_eval_dir / "eval.log")
        if rc != 0:
            manifest["stages"]["stage_d2_eval"]["status"] = f"failed_rc_{rc}"
            save_manifest()
            sys.exit(rc)
        # Also run Neural Gloss LM rescoring on Stage D2 single model
        t_d2 = read_calibrated_temp(d2_eval_dir, 1.8)
        rc2 = run_logged(
            [
                sys.executable, "-u", "-X", "utf8",
                str(PROJECT_ROOT / "scripts/train/train_neural_gloss_lm.py"),
                "--out_dir", str(d2_eval_dir),
                "--lm_checkpoint", str(d1_lm_dir / "best_neural_gloss_lm.pt"),
                "--beam_width", "24",
                "--nbest_size", "24",
                "--blank_bias", "0.0",
                "--eval_name", "stage_d2_early_fusion_single",
                "--baseline_rows_json", str(STAGE_C_S42_PREDS),
                "--model_spec", f"{d2_best}|holistic77|{SKELETONS77_DIR}|1.0|{t_d2}",
            ],
            d2_eval_dir / "neural_lm_eval.log",
        )
        if rc2 != 0:
            manifest["stages"]["stage_d2_eval"]["status"] = f"failed_lm_rc_{rc2}"
            save_manifest()
            sys.exit(rc2)
        manifest["stages"]["stage_d2_eval"]["status"] = "completed"
        manifest["stages"]["stage_d2_eval"]["completed_at"] = utc_now()
        save_manifest()

    # ── Stage D3: Second-Seed Stage C (seed=123, stronger reg) ──
    if manifest["stages"].get("stage_d3", {}).get("status") != "completed":
        resume_ckpt = None
        if args.resume:
            latest = find_latest_epoch_ckpt(d3_dir)
            if latest is not None:
                resume_ckpt = latest[1]
                print(f"[Stage D3] Resuming from {resume_ckpt}", flush=True)
        manifest["stages"]["stage_d3"] = {"status": "running", "work_dir": str(d3_dir), "started_at": utc_now()}
        save_manifest()
        rc = run_logged(
            build_stage_d3_cmd(d3_dir, resume_ckpt=resume_ckpt, epochs=args.d3_epochs, seed=123),
            d3_dir / "train.log",
        )
        if rc != 0:
            manifest["stages"]["stage_d3"]["status"] = f"failed_rc_{rc}"
            save_manifest()
            sys.exit(rc)
        manifest["stages"]["stage_d3"]["status"] = "completed"
        manifest["stages"]["stage_d3"]["completed_at"] = utc_now()
        save_manifest()

    if manifest["stages"].get("stage_d3_eval", {}).get("status") != "completed":
        d3_best = d3_dir / "best_model_by_dev_wer.pt"
        manifest["stages"]["stage_d3_eval"] = {"status": "running", "output_dir": str(d3_eval_dir), "started_at": utc_now()}
        save_manifest()
        rc = run_logged(build_eval_cmd(d3_best, d3_eval_dir), d3_eval_dir / "eval.log")
        if rc != 0:
            manifest["stages"]["stage_d3_eval"]["status"] = f"failed_rc_{rc}"
            save_manifest()
            sys.exit(rc)
        manifest["stages"]["stage_d3_eval"]["status"] = "completed"
        manifest["stages"]["stage_d3_eval"]["completed_at"] = utc_now()
        save_manifest()

    # ── Stage D4: Final Diverse Multi-Architecture Ensemble + Neural LM Showdown ──
    if manifest["stages"].get("stage_d4_ensemble", {}).get("status") != "completed":
        manifest["stages"]["stage_d4_ensemble"] = {"status": "running", "output_dir": str(d4_dir), "started_at": utc_now()}
        save_manifest()
        run_final_diverse_ensemble(
            lm_ckpt=d1_lm_dir / "best_neural_gloss_lm.pt",
            d2_ckpt=d2_dir / "best_model_by_dev_wer.pt",
            d2_eval_dir=d2_eval_dir,
            d3_ckpt=d3_dir / "best_model_by_dev_wer.pt",
            d3_eval_dir=d3_eval_dir,
            out_dir=d4_dir,
        )
        manifest["stages"]["stage_d4_ensemble"]["status"] = "completed"
        manifest["stages"]["stage_d4_ensemble"]["completed_at"] = utc_now()
        save_manifest()

    print("\n=== ALL STAGE D SPRINT STAGES COMPLETED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()
