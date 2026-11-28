#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Audited Stage D v2 unattended resumable orchestrator:
  D2-v2 (Pretrained ST-GCN + holistic77 geom_asym + Conformer-lite transformer head + Triple MSKA KD)
  -> D2-v2 Eval & Calibration
  -> D3 (Exact Stage C golden recipe, seed=123)
  -> D3 Eval & Calibration
  -> Cross-Seed Model Soup Probe (Stage C s42 + D3 s123)
  -> D4 Strict Nested 2-Fold OOF Diverse Ensemble + Neural Gloss LM + N-best MBR Decoding

Supports:
- ``--smoke``: fast 32-microbatch CUDA preflight on Stage D2-v2 plus TorchScript
  variable-length trace parity & CPU latency audit.
- ``--resume``: skips completed stages and resumes any interrupted training stage
  from its latest ``epoch_N_loss_*.pt`` checkpoint.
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
STAGE_C_S42_CKPT = PROJECT_ROOT / "work_dir/CSL/stage_c_hybrid_kd_seed42_20261126_lowram/best_model_by_dev_wer.pt"
STAGE_C_S42_PREDS = PROJECT_ROOT / "output/stage_c_eval_seed42_20261126_lowram/dev_predictions_calibrated_grid_best.json"
DEFAULT_LM_CKPT = PROJECT_ROOT / "work_dir/CSL/stage_d1_neural_gloss_lm_20261127_lowram/best_neural_gloss_lm.pt"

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


def build_stage_d2v2_cmd(
    work_dir: Path,
    *,
    resume_ckpt: Path | None = None,
    epochs: int = 25,
    seed: int = 42,
    smoke: bool = False,
) -> list[str]:
    """D2-v2: Pretrained ST-GCN hands + holistic77 geom_asym + Conformer-lite transformer head + Triple MSKA KD."""
    cmd = [
        sys.executable, "-u", "-X", "utf8",
        str(PROJECT_ROOT / "src/student_model/train_cslt.py"),
        "--skeleton_layout", "holistic77",
        "--skeleton_dir", str(SKELETONS77_DIR),
        "--encoder_arch", "stgcn",
        "--holistic_parts", "hands",
        "--holistic_context_head", "geom_asym",
        "--holistic_context_dropout", "0.15",
        "--sequence_head", "transformer",
        "--seq_hidden", "256",
        "--seq_layers", "2",
        "--seq_dropout", "0.20",
        "--encoder_dropout", "0.10",
        "--optimizer", "adamw",
        "--lr", "5e-4",
        "--encoder_lr_scale", "0.2",
        "--anchor_lr_scale", "0.5",
        "--adapter_lr_scale", "0.4",
        "--sequence_head_lr_scale", "2.0",
        "--weight_decay", "1e-2",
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
        # Keep EMA warmup ON because the Conformer-lite sequence_head starts randomly initialized!
        "--ema_decay", "0.998",
        "--ema_bn_decay", "0.99",
        "--conv_ctc_weight", "1.0",
        "--va_weight", "0.15",
        "--va_final_weight", "0.02",
        "--va_temperature", "8.0",
        "--local_gloss_weight", "0.05",
        "--local_gloss_min_confidence", "0.3",
        "--kd_type", "ctc_sequence",
        "--sequence_kd_cache", str(SEQUENCE_KD_CACHE),
        "--fused_kd_weight", "0.30",
        "--feat_kd_cache_root", str(MSKA_FUSED_CACHE),
        "--feat_kd_weight", "0.50",
        "--teacher_feature_dim", "512",
        "--hybrid_window_kd_weight", "0.20",
        "--kd_window_radius", "1",
        "--kd_blank_frame_weight", "0.05",
        "--kd_temperature", "2.0",
        "--spatial_augment_probability", "0.5",
        "--spatial_augment_rotation_deg", "10.0",
        "--spatial_augment_scale_min", "0.9",
        "--spatial_augment_scale_max", "1.1",
        "--spatial_augment_translation", "0.02",
        "--time_mask_probability", "0.5",
        "--time_mask_max_masks", "2",
        "--time_mask_max_ratio", "0.1",
        "--joint_drop_probability", "0.3",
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
        cmd.extend(["--early_stopping_patience", "6", "--early_stopping_start_epoch", "10"])
    return cmd


def build_stage_d3_exact_cmd(
    work_dir: Path,
    *,
    resume_ckpt: Path | None = None,
    epochs: int = 20,
    seed: int = 123,
    smoke: bool = False,
) -> list[str]:
    """D3: Exact golden Stage C recipe (37.10% verified) with independent seed=123."""
    cmd = [
        sys.executable, "-u", "-X", "utf8",
        str(PROJECT_ROOT / "src/student_model/train_cslt.py"),
        "--skeleton_layout", "holistic77",
        "--skeleton_dir", str(SKELETONS77_DIR),
        "--encoder_arch", "stgcn",
        "--holistic_parts", "hands",
        "--holistic_context_head", "geom_asym",
        "--holistic_context_dropout", "0.15",
        "--sequence_head", "bilstm",
        "--seq_hidden", "256",
        "--seq_layers", "2",
        "--seq_dropout", "0.2",
        "--encoder_dropout", "0.1",
        "--optimizer", "adamw",
        "--lr", "2.5e-4",
        "--encoder_lr_scale", "0.25",
        "--anchor_lr_scale", "0.6",
        "--adapter_lr_scale", "0.5",
        "--sequence_head_lr_scale", "0.6",
        "--weight_decay", "1e-2",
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
        "--spatial_augment_probability", "0.5",
        "--spatial_augment_rotation_deg", "10.0",
        "--spatial_augment_scale_min", "0.9",
        "--spatial_augment_scale_max", "1.1",
        "--spatial_augment_translation", "0.02",
        "--time_mask_probability", "0.5",
        "--time_mask_max_masks", "2",
        "--time_mask_max_ratio", "0.1",
        "--joint_drop_probability", "0.3",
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


def verify_smoke_d2v2(work_dir: Path) -> dict:
    ckpts = list(work_dir.glob("epoch_1_loss_*.pt"))
    if len(ckpts) != 1:
        raise RuntimeError(f"Expected 1 epoch_1 checkpoint in {work_dir}, found {len(ckpts)}")
    ckpt = torch.load(ckpts[0], map_location="cpu", weights_only=False)
    if ckpt.get("amp_overflow_total", 0) != 0:
        raise RuntimeError(f"Smoke had AMP overflows: {ckpt.get('amp_overflow_total')}")
    ema = ckpt.get("ema_state_dict")
    if not ema or ema.get("num_updates", 0) < 2:
        raise RuntimeError(f"Expected >= 2 EMA updates (32 batches / accum 16), got {ema and ema.get('num_updates')}")
    for st_name, st in [("model", ckpt["model_state_dict"]), ("ema", ema["module_state_dict"])]:
        if not all(torch.isfinite(v).all().item() for v in st.values() if torch.is_floating_point(v)):
            raise RuntimeError(f"Non-finite tensors in {st_name}")

    from scripts.deploy.export_for_android import (
        CslDailyAndroidWrapper,
        _build_model,
        _detect_sequence_head_config,
    )
    st = {k.removeprefix("module."): v for k, v in ema["module_state_dict"].items()}
    cfg = _detect_sequence_head_config(st)
    if cfg["sequence_head"] != "transformer":
        raise RuntimeError(f"Expected auto-detected sequence_head='transformer', got {cfg}")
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
        if max_diff > 1e-3:
            raise RuntimeError(f"TorchScript varlen parity diff too high: {max_diff}")
        ts_path = work_dir / "smoke_conformer_traced.pt"
        traced.save(str(ts_path))
        size_mb = ts_path.stat().st_size / (1024 * 1024)
        _ = traced(ex96)
        t0 = time.perf_counter()
        for _ in range(5):
            _ = traced(ex96)
        cpu_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    dev0 = json.loads((work_dir / "dev_metrics_epoch_0.json").read_text(encoding="utf-8"))
    dev1 = json.loads((work_dir / "dev_metrics_epoch_1.json").read_text(encoding="utf-8"))
    audit = {
        "status": "passed",
        "work_dir": str(work_dir.resolve()),
        "detected_cfg": cfg,
        "params": sum(p.numel() for p in m.parameters()),
        "traced_size_mb": round(size_mb, 2),
        "cpu_latency_96f_ms": round(cpu_ms, 1),
        "varlen_max_diff": max_diff,
        "amp_overflow_total": ckpt["amp_overflow_total"],
        "ema_num_updates": ema["num_updates"],
        "epoch0_dev_wer": dev0["ctc"]["wer"],
        "epoch1_dev_wer": dev1["ctc"]["wer"],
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


def read_calibrated_temp(eval_dir: Path, default_temp: float = 1.9) -> float:
    summary_path = eval_dir / "summary.json"
    if not summary_path.is_file():
        return default_temp
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    best = data.get("calibration_grid", {}).get("best", {})
    return float(best.get("temperature", default_temp))


def run_cross_seed_soup_probe(
    ckpt_a: Path,
    ckpt_b: Path,
    out_dir: Path,
    alphas: tuple[float, ...] = (0.3, 0.5, 0.7),
) -> dict:
    """Zero-training-cost weight-space soup probe between two Stage C seeds (s42 & s123)."""
    from scripts.train.train_neural_gloss_lm import cache_dev_logits
    from src.student_model.evaluate_cslt import calibrate_ctc_logits
    from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_decode
    from src.student_model.evaluation.cslt_metrics import calculate_wer
    from src.student_model.evaluation.error_analysis import sentence_errors, summarize_errors

    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))["vocab"]
    id_to_gloss = {v: k for k, v in vocab.items()}
    allowed = {tid for tid in id_to_gloss if tid >= 4}

    pa = torch.load(ckpt_a, map_location="cpu", weights_only=False)
    pb = torch.load(ckpt_b, map_location="cpu", weights_only=False)
    sa = pa["model_state_dict"]
    sb = pb["model_state_dict"]
    if set(sa.keys()) != set(sb.keys()):
        raise RuntimeError("Cross-seed soup requires identical state_dict keys")

    results = []
    best_entry = None
    best_soup_path = out_dir / "best_cross_seed_soup.pt"

    for alpha in alphas:
        blended = {}
        for k in sa:
            va, vb = sa[k], sb[k]
            if torch.is_floating_point(va):
                blended[k] = (alpha * va.float() + (1.0 - alpha) * vb.float()).to(va.dtype)
            else:
                blended[k] = va.clone()
        tmp_ckpt = out_dir / f"soup_alpha_{alpha:.2f}.pt"
        payload = {
            "model_state_dict": blended,
            "run_metadata": pa.get("run_metadata", {}),
            "soup_sources": [str(ckpt_a), str(ckpt_b)],
            "soup_alpha": alpha,
        }
        torch.save(payload, tmp_ckpt)
        items = cache_dev_logits(tmp_ckpt, "holistic77", str(SKELETONS77_DIR), GLOBAL_INDEX, device)
        refs, hyps_raw, hyps_cal = [], [], []
        for it in items:
            refs.append(it["ref_ids"])
            hyps_raw.append(
                ctc_prefix_beam_decode(it["logits"], blank_id=2004, beam_width=10, token_top_k=12, allowed_token_ids=allowed)
            )
            cal = calibrate_ctc_logits(it["logits"], blank_id=2004, temperature=1.9, blank_bias=0.0)
            hyps_cal.append(
                ctc_prefix_beam_decode(cal, blank_id=2004, beam_width=10, token_top_k=12, allowed_token_ids=allowed)
            )
        wer_raw = float(calculate_wer(refs, hyps_raw))
        wer_cal = float(calculate_wer(refs, hyps_cal))
        rows_cal = [sentence_errors(it["vid"], it["ref_ids"], h, id_to_gloss, it["input_len"]) for it, h in zip(items, hyps_cal)]
        entry = {
            "alpha_stage_c_s42": alpha,
            "wer_uncalibrated_beam10": wer_raw,
            "wer_calibrated_T1.9_b0_beam10": wer_cal,
            "summary_cal": summarize_errors(rows_cal),
        }
        results.append(entry)
        print(f"[Cross-Seed Soup] alpha={alpha:.2f} -> raw={wer_raw:.4f}% | cal(T=1.9)={wer_cal:.4f}%", flush=True)
        if best_entry is None or wer_cal < best_entry["wer_calibrated_T1.9_b0_beam10"]:
            best_entry = entry
            torch.save(payload, best_soup_path)
            atomic_write_json(out_dir / "best_soup_cal_predictions.json", rows_cal)
        tmp_ckpt.unlink(missing_ok=True)

    summary = {"candidates": results, "best": best_entry, "best_checkpoint": str(best_soup_path)}
    atomic_write_json(out_dir / "cross_seed_soup_summary.json", summary)
    return summary


def run_strict_nested_oof_ensemble(
    *,
    lm_ckpt: Path,
    d2v2_ckpt: Path,
    d2v2_eval_dir: Path,
    d3_ckpt: Path,
    d3_eval_dir: Path,
    out_dir: Path,
) -> dict:
    """Strict zero-leakage nested 2-fold OOF ensemble + Neural Gloss LM + N-best MBR decoding.

    Every outer hyperparameter (model combination, ensemble weights, blank_bias)
    AND every inner rescoring hyperparameter (lm_weight, word_bonus, MBR posterior_scale)
    is selected exclusively on the training fold and blind-evaluated on the held-out fold.
    """
    from scripts.train.train_neural_gloss_lm import (
        build_logprob_ensemble,
        cache_dev_logits,
        load_neural_lm,
    )
    from src.student_model.evaluate_cslt import calibrate_ctc_logits
    from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_nbest_decode
    from src.student_model.evaluation.cslt_metrics import calculate_wer
    from src.student_model.evaluation.error_analysis import (
        compare_predictions,
        sentence_errors,
        summarize_errors,
    )
    from src.student_model.evaluation.neural_gloss_lm import (
        precompute_nbest_edit_distances,
        rescore_nbest_hypotheses,
        rescore_nbest_mbr,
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

    t_d2 = read_calibrated_temp(d2v2_eval_dir, 1.8)
    t_d3 = read_calibrated_temp(d3_eval_dir, 1.9)
    print(f"[Stage D4 Nested OOF] Caching Dev-1077 logits for 5 models (T_d2v2={t_d2}, T_d3={t_d3})...", flush=True)

    sc42_items = cache_dev_logits(STAGE_C_S42_CKPT, "holistic77", str(SKELETONS77_DIR), GLOBAL_INDEX, device)
    d2_items = cache_dev_logits(d2v2_ckpt, "holistic77", str(SKELETONS77_DIR), GLOBAL_INDEX, device)
    d3_items = cache_dev_logits(d3_ckpt, "holistic77", str(SKELETONS77_DIR), GLOBAL_INDEX, device)
    e2_items = cache_dev_logits(E2_CKPT, "hand42", None, GLOBAL_INDEX, device)
    e0_items = cache_dev_logits(E0_CKPT, "hand42", None, GLOBAL_INDEX, device)
    lm = load_neural_lm(lm_ckpt, device)

    n_samples = len(sc42_items)
    refs = [it["ref_ids"] for it in sc42_items]
    fold0 = [i for i in range(n_samples) if i % 2 == 0]
    fold1 = [i for i in range(n_samples) if i % 2 == 1]

    # Candidate acoustic configurations covering 3-holistic, 4-diverse, and 5-all-diverse ensembles
    candidate_specs = [
        # (config_id, item_list, temps, weights)
        ("hol3_w35_30_35", [sc42_items, d2_items, d3_items], [1.9, t_d2, t_d3], [0.35, 0.30, 0.35]),
        ("hol3_w30_40_30", [sc42_items, d2_items, d3_items], [1.9, t_d2, t_d3], [0.30, 0.40, 0.30]),
        ("div4_w30_25_25_20", [sc42_items, d2_items, d3_items, e0_items], [1.9, t_d2, t_d3, 1.0], [0.30, 0.25, 0.25, 0.20]),
        ("div4_w25_30_25_20", [sc42_items, d2_items, d3_items, e0_items], [1.9, t_d2, t_d3, 1.0], [0.25, 0.30, 0.25, 0.20]),
        ("div4_w25_25_25_25", [sc42_items, d2_items, d3_items, e0_items], [1.9, t_d2, t_d3, 1.0], [0.25, 0.25, 0.25, 0.25]),
        ("div5_w25_25_20_15_15", [sc42_items, d2_items, d3_items, e2_items, e0_items], [1.9, t_d2, t_d3, 1.8, 1.0], [0.25, 0.25, 0.20, 0.15, 0.15]),
        ("div5_w25_20_25_10_20", [sc42_items, d2_items, d3_items, e2_items, e0_items], [1.9, t_d2, t_d3, 1.8, 1.0], [0.25, 0.20, 0.25, 0.10, 0.20]),
        ("div5_w20_30_20_10_20", [sc42_items, d2_items, d3_items, e2_items, e0_items], [1.9, t_d2, t_d3, 1.8, 1.0], [0.20, 0.30, 0.20, 0.10, 0.20]),
        ("div5_w20_25_20_15_20", [sc42_items, d2_items, d3_items, e2_items, e0_items], [1.9, t_d2, t_d3, 1.8, 1.0], [0.20, 0.25, 0.20, 0.15, 0.20]),
    ]
    bias_grid = (-0.40, -0.30, -0.20)
    lm_weights = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)
    word_bonuses = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
    mbr_scales = (0.0, 0.25, 0.50, 1.0)  # 0.0 = MAP, >0 = MBR posterior scale

    # Precompute beam=24 N-best, LM scores, and pairwise edit-distance matrices once per (config, bias)
    pool = []
    t0 = time.perf_counter()
    for cfg_id, item_list, temps, ws in candidate_specs:
        ens_items = build_logprob_ensemble(item_list, ws, temps)
        for bias in bias_grid:
            nbests = []
            edit_mats = []
            flat_seqs = []
            offsets = []
            for it in ens_items:
                cal = calibrate_ctc_logits(it["logits"], blank_id=2004, temperature=1.0, blank_bias=bias)
                nb = ctc_prefix_beam_nbest_decode(
                    cal,
                    blank_id=2004,
                    beam_width=24,
                    nbest_size=24,
                    token_top_k=15,
                    allowed_token_ids=allowed,
                )
                nbests.append(nb)
                edit_mats.append(precompute_nbest_edit_distances(nb))
                s_idx = len(flat_seqs)
                for cand in nb:
                    flat_seqs.append(cand["tokens"])
                offsets.append((s_idx, len(flat_seqs)))

            flat_lm = []
            for s in range(0, len(flat_seqs), 512):
                flat_lm.extend(lm.score_sequences(flat_seqs[s : s + 512], device))
            lm_scores = [flat_lm[a:b] for a, b in offsets]

            ac_hyps = [nb[0]["tokens"] for nb in nbests]
            oracle_hyps = [min(nb, key=lambda c: calculate_wer([r], [c["tokens"]]))["tokens"] for r, nb in zip(refs, nbests)]
            ac_wer_f0 = float(calculate_wer([refs[i] for i in fold0], [ac_hyps[i] for i in fold0]))
            ac_wer_f1 = float(calculate_wer([refs[i] for i in fold1], [ac_hyps[i] for i in fold1]))
            ac_wer_all = float(calculate_wer(refs, ac_hyps))
            oracle_wer = float(calculate_wer(refs, oracle_hyps))
            print(
                f"[D4 Pool] {cfg_id} b={bias:+.2f} | ac_all={ac_wer_all:.4f}% "
                f"(f0={ac_wer_f0:.4f}%, f1={ac_wer_f1:.4f}%) | oracle@24={oracle_wer:.4f}%",
                flush=True,
            )
            pool.append({
                "cfg_id": cfg_id,
                "weights": ws,
                "temps": temps,
                "blank_bias": bias,
                "nbests": nbests,
                "edit_mats": edit_mats,
                "lm_scores": lm_scores,
                "ac_hyps": ac_hyps,
                "ac_wer_f0": ac_wer_f0,
                "ac_wer_f1": ac_wer_f1,
                "ac_wer_all": ac_wer_all,
                "oracle_wer": oracle_wer,
            })

    # Tier 1: Strict Nested 2-Fold OOF Pure Acoustic (outer config + bias chosen strictly on train fold)
    best_ac_f0 = min(pool, key=lambda e: e["ac_wer_f0"])
    best_ac_f1 = min(pool, key=lambda e: e["ac_wer_f1"])
    oof_ac_hyps = [None] * n_samples
    for i in fold1:
        oof_ac_hyps[i] = best_ac_f0["ac_hyps"][i]
    for i in fold0:
        oof_ac_hyps[i] = best_ac_f1["ac_hyps"][i]
    oof_ac_rows = [sentence_errors(it["vid"], it["ref_ids"], h, id_to_gloss, it["input_len"]) for it, h in zip(sc42_items, oof_ac_hyps)]
    oof_ac_summary = summarize_errors(oof_ac_rows)

    # Helper: fit best (entry, lmw, wb, scale) strictly on train_idx
    def fit_on_fold(train_idx: list[int], scales: tuple[float, ...]) -> dict:
        r_tr = [refs[i] for i in train_idx]
        best = None
        for entry in pool:
            nbs = entry["nbests"]
            lms = entry["lm_scores"]
            mats = entry["edit_mats"]
            for sc in scales:
                for lmw in lm_weights:
                    for wb in word_bonuses:
                        if sc <= 0.0:
                            hyps = [
                                rescore_nbest_hypotheses(nbs[i], lms[i], lm_weight=lmw, word_bonus=wb)
                                for i in train_idx
                            ]
                        else:
                            hyps = [
                                rescore_nbest_mbr(nbs[i], lms[i], mats[i], lm_weight=lmw, word_bonus=wb, posterior_scale=sc)
                                for i in train_idx
                            ]
                        w = float(calculate_wer(r_tr, hyps))
                        if best is None or w < best["fit_wer"]:
                            best = {
                                "entry": entry,
                                "cfg_id": entry["cfg_id"],
                                "weights": entry["weights"],
                                "blank_bias": entry["blank_bias"],
                                "lm_weight": lmw,
                                "word_bonus": wb,
                                "posterior_scale": sc,
                                "fit_wer": w,
                            }
        return best

    def apply_fit(fit: dict, test_idx: list[int], out_hyps: list) -> None:
        entry = fit["entry"]
        sc = fit["posterior_scale"]
        lmw = fit["lm_weight"]
        wb = fit["word_bonus"]
        for i in test_idx:
            if sc <= 0.0:
                out_hyps[i] = rescore_nbest_hypotheses(entry["nbests"][i], entry["lm_scores"][i], lm_weight=lmw, word_bonus=wb)
            else:
                out_hyps[i] = rescore_nbest_mbr(
                    entry["nbests"][i], entry["lm_scores"][i], entry["edit_mats"][i],
                    lm_weight=lmw, word_bonus=wb, posterior_scale=sc,
                )

    # Tier 2: Strict Nested 2-Fold OOF + Neural LM MAP rescoring (posterior_scale=0.0)
    fit_map_f0 = fit_on_fold(fold0, scales=(0.0,))
    fit_map_f1 = fit_on_fold(fold1, scales=(0.0,))
    oof_map_hyps = [None] * n_samples
    apply_fit(fit_map_f0, fold1, oof_map_hyps)
    apply_fit(fit_map_f1, fold0, oof_map_hyps)
    oof_map_rows = [sentence_errors(it["vid"], it["ref_ids"], h, id_to_gloss, it["input_len"]) for it, h in zip(sc42_items, oof_map_hyps)]
    oof_map_summary = summarize_errors(oof_map_rows)

    # Tier 3: Strict Nested 2-Fold OOF + Neural LM + N-best MBR decoding
    fit_mbr_f0 = fit_on_fold(fold0, scales=mbr_scales)
    fit_mbr_f1 = fit_on_fold(fold1, scales=mbr_scales)
    oof_mbr_hyps = [None] * n_samples
    apply_fit(fit_mbr_f0, fold1, oof_mbr_hyps)
    apply_fit(fit_mbr_f1, fold0, oof_mbr_hyps)
    oof_mbr_rows = [sentence_errors(it["vid"], it["ref_ids"], h, id_to_gloss, it["input_len"]) for it, h in zip(sc42_items, oof_mbr_hyps)]
    oof_mbr_summary = summarize_errors(oof_mbr_rows)

    def strip_entry(fit: dict) -> dict:
        return {k: v for k, v in fit.items() if k != "entry"}

    atomic_write_json(out_dir / "nested_oof_pure_acoustic_predictions.json", oof_ac_rows)
    atomic_write_json(out_dir / "nested_oof_neural_lm_map_predictions.json", oof_map_rows)
    atomic_write_json(out_dir / "nested_oof_neural_lm_mbr_predictions.json", oof_mbr_rows)

    summary = {
        "evaluation_protocol": "strict_nested_2fold_oof_zero_dev_leakage",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "model_temps": {"stage_c_s42": 1.9, "d2v2_conformer": t_d2, "d3_s123": t_d3, "e2": 1.8, "e0": 1.0},
        "pool_summary": [
            {
                "cfg_id": e["cfg_id"],
                "weights": e["weights"],
                "blank_bias": e["blank_bias"],
                "ac_wer_all": e["ac_wer_all"],
                "ac_wer_f0": e["ac_wer_f0"],
                "ac_wer_f1": e["ac_wer_f1"],
                "oracle_wer": e["oracle_wer"],
            }
            for e in pool
        ],
        "tier1_nested_oof_pure_acoustic_beam24": {
            "fold0_fit_for_fold1": {"cfg_id": best_ac_f0["cfg_id"], "blank_bias": best_ac_f0["blank_bias"], "fit_wer": best_ac_f0["ac_wer_f0"]},
            "fold1_fit_for_fold0": {"cfg_id": best_ac_f1["cfg_id"], "blank_bias": best_ac_f1["blank_bias"], "fit_wer": best_ac_f1["ac_wer_f1"]},
            "summary": oof_ac_summary,
            "bootstrap_vs_e0": paired_bootstrap_wer_diff(e0_rows, oof_ac_rows, seed=42),
            "bootstrap_vs_stage_c": paired_bootstrap_wer_diff(sc_rows, oof_ac_rows, seed=42),
        },
        "tier2_nested_oof_neural_lm_map": {
            "fold0_fit_for_fold1": strip_entry(fit_map_f0),
            "fold1_fit_for_fold0": strip_entry(fit_map_f1),
            "summary": oof_map_summary,
            "bootstrap_vs_e0": paired_bootstrap_wer_diff(e0_rows, oof_map_rows, seed=42),
            "bootstrap_vs_stage_c": paired_bootstrap_wer_diff(sc_rows, oof_map_rows, seed=42),
            "bootstrap_vs_tier1_acoustic": paired_bootstrap_wer_diff(oof_ac_rows, oof_map_rows, seed=42),
        },
        "tier3_nested_oof_neural_lm_mbr": {
            "fold0_fit_for_fold1": strip_entry(fit_mbr_f0),
            "fold1_fit_for_fold0": strip_entry(fit_mbr_f1),
            "summary": oof_mbr_summary,
            "paired_vs_stage_c": compare_predictions(sc_rows, oof_mbr_rows),
            "bootstrap_vs_e0": paired_bootstrap_wer_diff(e0_rows, oof_mbr_rows, seed=42),
            "bootstrap_vs_stage_c": paired_bootstrap_wer_diff(sc_rows, oof_mbr_rows, seed=42),
            "bootstrap_vs_tier1_acoustic": paired_bootstrap_wer_diff(oof_ac_rows, oof_mbr_rows, seed=42),
            "bootstrap_vs_tier2_map": paired_bootstrap_wer_diff(oof_map_rows, oof_mbr_rows, seed=42),
        },
    }
    atomic_write_json(out_dir / "stage_d4_nested_oof_mbr_summary.json", summary)
    print(
        f"\n[Stage D4 DONE — STRICT NESTED 2-FOLD OOF]\n"
        f"  Tier 1 Pure Acoustic (beam=24): {oof_ac_summary['wer']:.4f}% (err={oof_ac_summary['errors']})\n"
        f"  Tier 2 + Neural LM MAP:         {oof_map_summary['wer']:.4f}% (err={oof_map_summary['errors']})\n"
        f"  Tier 3 + Neural LM + MBR:       {oof_mbr_summary['wer']:.4f}% (err={oof_mbr_summary['errors']})\n",
        flush=True,
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="20261127_v2_lowram")
    parser.add_argument("--d2v2-epochs", type=int, default=25)
    parser.add_argument("--d3-epochs", type=int, default=20)
    parser.add_argument("--lm-checkpoint", type=Path, default=DEFAULT_LM_CKPT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.smoke:
        sdir = args.smoke_dir or (PROJECT_ROOT / f"output/smoke_stage_d2v2_{args.tag}")
        cmd = build_stage_d2v2_cmd(sdir, seed=42, smoke=True)
        rc = run_logged(cmd, sdir / "smoke.log")
        if rc != 0:
            sys.exit(rc)
        audit = verify_smoke_d2v2(sdir)
        print("Stage D2-v2 smoke PASSED:", json.dumps(audit, indent=2), flush=True)
        return

    if not args.lm_checkpoint.is_file():
        raise FileNotFoundError(f"Required Stage D1 Neural Gloss LM checkpoint not found: {args.lm_checkpoint}")

    manifest_path = PROJECT_ROOT / f"work_dir/CSL/stage_d_v2_queue_{args.tag}_manifest.json"
    if args.resume and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"tag": args.tag, "created_at": utc_now(), "stages": {}}

    def save_manifest():
        manifest["updated_at"] = utc_now()
        atomic_write_json(manifest_path, manifest)

    d2v2_dir = PROJECT_ROOT / f"work_dir/CSL/stage_d2v2_conformer_seed42_{args.tag}"
    d2v2_eval_dir = PROJECT_ROOT / f"output/stage_d2v2_conformer_eval_{args.tag}"
    d3_dir = PROJECT_ROOT / f"work_dir/CSL/stage_d3_stage_c_seed123_{args.tag}"
    d3_eval_dir = PROJECT_ROOT / f"output/stage_d3_stage_c_seed123_eval_{args.tag}"
    soup_dir = PROJECT_ROOT / f"output/stage_d3_cross_seed_soup_{args.tag}"
    d4_dir = PROJECT_ROOT / f"output/stage_d4_nested_oof_mbr_{args.tag}"

    # ── Stage D2-v2: Pretrained ST-GCN + holistic77 geom_asym + Conformer-lite Transformer Head ──
    if manifest["stages"].get("stage_d2v2", {}).get("status") != "completed":
        resume_ckpt = None
        if args.resume:
            latest = find_latest_epoch_ckpt(d2v2_dir)
            if latest is not None:
                resume_ckpt = latest[1]
                print(f"[Stage D2-v2] Resuming from {resume_ckpt}", flush=True)
        manifest["stages"]["stage_d2v2"] = {"status": "running", "work_dir": str(d2v2_dir), "started_at": utc_now()}
        save_manifest()
        rc = run_logged(
            build_stage_d2v2_cmd(d2v2_dir, resume_ckpt=resume_ckpt, epochs=args.d2v2_epochs, seed=42),
            d2v2_dir / "train.log",
        )
        if rc != 0:
            manifest["stages"]["stage_d2v2"]["status"] = f"failed_rc_{rc}"
            save_manifest()
            sys.exit(rc)
        manifest["stages"]["stage_d2v2"]["status"] = "completed"
        manifest["stages"]["stage_d2v2"]["completed_at"] = utc_now()
        save_manifest()

    if manifest["stages"].get("stage_d2v2_eval", {}).get("status") != "completed":
        d2v2_best = d2v2_dir / "best_model_by_dev_wer.pt"
        manifest["stages"]["stage_d2v2_eval"] = {"status": "running", "output_dir": str(d2v2_eval_dir), "started_at": utc_now()}
        save_manifest()
        rc = run_logged(build_eval_cmd(d2v2_best, d2v2_eval_dir), d2v2_eval_dir / "eval.log")
        if rc != 0:
            manifest["stages"]["stage_d2v2_eval"]["status"] = f"failed_rc_{rc}"
            save_manifest()
            sys.exit(rc)
        manifest["stages"]["stage_d2v2_eval"]["status"] = "completed"
        manifest["stages"]["stage_d2v2_eval"]["completed_at"] = utc_now()
        save_manifest()

    # ── Stage D3: Exact Stage C golden recipe with seed=123 ──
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
            build_stage_d3_exact_cmd(d3_dir, resume_ckpt=resume_ckpt, epochs=args.d3_epochs, seed=123),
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

    # ── Stage D3.5: Zero-cost Cross-Seed Model Soup Probe (Stage C s42 + D3 s123) ──
    if manifest["stages"].get("stage_d3_soup", {}).get("status") != "completed":
        manifest["stages"]["stage_d3_soup"] = {"status": "running", "output_dir": str(soup_dir), "started_at": utc_now()}
        save_manifest()
        run_cross_seed_soup_probe(
            ckpt_a=STAGE_C_S42_CKPT,
            ckpt_b=d3_dir / "best_model_by_dev_wer.pt",
            out_dir=soup_dir,
        )
        manifest["stages"]["stage_d3_soup"]["status"] = "completed"
        manifest["stages"]["stage_d3_soup"]["completed_at"] = utc_now()
        save_manifest()

    # ── Stage D4: Strict Nested 2-Fold OOF Ensemble + Neural LM + N-best MBR ──
    if manifest["stages"].get("stage_d4_nested_oof_mbr", {}).get("status") != "completed":
        manifest["stages"]["stage_d4_nested_oof_mbr"] = {"status": "running", "output_dir": str(d4_dir), "started_at": utc_now()}
        save_manifest()
        run_strict_nested_oof_ensemble(
            lm_ckpt=args.lm_checkpoint,
            d2v2_ckpt=d2v2_dir / "best_model_by_dev_wer.pt",
            d2v2_eval_dir=d2v2_eval_dir,
            d3_ckpt=d3_dir / "best_model_by_dev_wer.pt",
            d3_eval_dir=d3_eval_dir,
            out_dir=d4_dir,
        )
        manifest["stages"]["stage_d4_nested_oof_mbr"]["status"] = "completed"
        manifest["stages"]["stage_d4_nested_oof_mbr"]["completed_at"] = utc_now()
        save_manifest()

    print("\n=== ALL STAGE D V2 QUEUE STAGES COMPLETED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()
