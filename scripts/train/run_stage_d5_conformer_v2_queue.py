#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage D5 -> D6 unattended resumable sprint to push toward ~33% Dev WER:
  D5: 3-Layer Conformer-lite (E0 ST-GCN independent lineage + holistic77 geom_asym +
      stronger anti-overfit regularization + Triple MSKA KD, seed=123)
  -> D5 Eval & 63-point Calibration
  -> D6 Ultimate Diverse Ensemble (2-Layer Conformer [E2-init] + 3-Layer Conformer [E0-init]
      + Stage C BiLSTM s42 + D3 BiLSTM s123 + E0 Conv1d + E2) with Strict Nested 2-Fold OOF
      + Neural Gloss LM (beam=24).

Supports ``--smoke`` (32-microbatch CUDA preflight + TorchScript varlen audit) and ``--resume``.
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
D2V2_CKPT = PROJECT_ROOT / "work_dir/CSL/stage_d2v2_conformer_seed42_20261127_v2_lowram/best_model_by_dev_wer.pt"
D2V2_CAL_PREDS = PROJECT_ROOT / "output/stage_d2v2_conformer_eval_20261127_v2_lowram/dev_predictions_calibrated_grid_best.json"
D3_CKPT = PROJECT_ROOT / "work_dir/CSL/stage_d3_stage_c_seed123_20261127_v2_lowram/best_model_by_dev_wer.pt"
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


def build_stage_d5_cmd(
    work_dir: Path,
    *,
    resume_ckpt: Path | None = None,
    epochs: int = 25,
    seed: int = 123,
    smoke: bool = False,
) -> list[str]:
    """D5: Independent E0 ST-GCN lineage + 3-Layer Conformer-lite + anti-overfit reg + Triple MSKA KD."""
    cmd = [
        sys.executable, "-u", "-X", "utf8",
        str(PROJECT_ROOT / "src/student_model/train_cslt.py"),
        "--skeleton_layout", "holistic77",
        "--skeleton_dir", str(SKELETONS77_DIR),
        "--encoder_arch", "stgcn",
        "--holistic_parts", "hands",
        "--holistic_context_head", "geom_asym",
        "--holistic_context_dropout", "0.20",
        "--sequence_head", "transformer",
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
        # Keep EMA warmup ON because 3-layer Conformer-lite + seq_ctc_head start randomly initialized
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
        # Independent E0 ST-GCN hand42 lineage (distinct from D2-v2's E2 lineage!)
        cmd.extend(["--load_hand42_model_checkpoint", str(E0_CKPT)])
    if smoke:
        cmd.extend(["--max_train_batches", "32"])
    else:
        cmd.extend(["--early_stopping_patience", "6", "--early_stopping_start_epoch", "12"])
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
        "--anchor-predictions", str(D2V2_CAL_PREDS),
    ]


def verify_smoke_d5(work_dir: Path) -> dict:
    ckpts = list(work_dir.glob("epoch_1_loss_*.pt"))
    if len(ckpts) != 1:
        raise RuntimeError(f"Expected 1 epoch_1 checkpoint in {work_dir}, found {len(ckpts)}")
    ckpt = torch.load(ckpts[0], map_location="cpu", weights_only=False)
    if ckpt.get("amp_overflow_total", 0) != 0:
        raise RuntimeError(f"Smoke had AMP overflows: {ckpt.get('amp_overflow_total')}")
    ema = ckpt.get("ema_state_dict")
    if not ema or ema.get("num_updates", 0) < 2:
        raise RuntimeError(f"Expected >= 2 EMA updates, got {ema and ema.get('num_updates')}")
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
    if cfg["sequence_head"] != "transformer" or cfg["seq_layers"] != 3:
        raise RuntimeError(f"Expected 3-layer transformer auto-detection, got {cfg}")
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
        ts_path = work_dir / "smoke_conformer3_traced.pt"
        traced.save(str(ts_path))
        size_mb = ts_path.stat().st_size / (1024 * 1024)

    dev0 = json.loads((work_dir / "dev_metrics_epoch_0.json").read_text(encoding="utf-8"))
    dev1 = json.loads((work_dir / "dev_metrics_epoch_1.json").read_text(encoding="utf-8"))
    audit = {
        "status": "passed",
        "work_dir": str(work_dir.resolve()),
        "detected_cfg": cfg,
        "params": sum(p.numel() for p in m.parameters()),
        "traced_size_mb": round(size_mb, 2),
        "varlen_max_diff": max_diff,
        "amp_overflow_total": ckpt["amp_overflow_total"],
        "ema_num_updates": ema["num_updates"],
        "epoch0_dev_wer": dev0["ctc"]["wer"],
        "epoch1_dev_wer": dev1["ctc"]["wer"],
        "ctc_loss": ckpt["ctc_loss"],
        "conv_ctc_loss": ckpt.get("conv_ctc_loss"),
        "va_loss": ckpt.get("va_loss"),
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


def run_stage_d6_ultimate_nested_oof(
    *,
    lm_ckpt: Path,
    d5_ckpt: Path,
    d5_eval_dir: Path,
    out_dir: Path,
) -> dict:
    """Ultimate 6-Model Dual-Conformer + BiLSTM + Conv1d Strict Nested 2-Fold OOF Ensemble."""
    from scripts.evaluation.evaluate_cslt_generalization_gap import paired_bootstrap_wer_diff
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
    from src.student_model.evaluation.neural_gloss_lm import rescore_nbest_hypotheses

    t0 = time.perf_counter()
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
    d2_cal_rows = json.loads(D2V2_CAL_PREDS.read_text(encoding="utf-8"))

    t_d5 = read_calibrated_temp(d5_eval_dir, 1.8)
    print(f"[Stage D6 Ultimate OOF] Caching Dev-1077 logits for 6 models (T_d5={t_d5})...", flush=True)

    d2_items = cache_dev_logits(D2V2_CKPT, "holistic77", str(SKELETONS77_DIR), GLOBAL_INDEX, device)
    d5_items = cache_dev_logits(d5_ckpt, "holistic77", str(SKELETONS77_DIR), GLOBAL_INDEX, device)
    sc42_items = cache_dev_logits(STAGE_C_S42_CKPT, "holistic77", str(SKELETONS77_DIR), GLOBAL_INDEX, device)
    d3_items = cache_dev_logits(D3_CKPT, "holistic77", str(SKELETONS77_DIR), GLOBAL_INDEX, device)
    e2_items = cache_dev_logits(E2_CKPT, "hand42", None, GLOBAL_INDEX, device)
    e0_items = cache_dev_logits(E0_CKPT, "hand42", None, GLOBAL_INDEX, device)
    lm = load_neural_lm(lm_ckpt, device)

    n_samples = len(d2_items)
    refs = [it["ref_ids"] for it in d2_items]
    fold0 = [i for i in range(n_samples) if i % 2 == 0]
    fold1 = [i for i in range(n_samples) if i % 2 == 1]

    # Dual-Conformer focus (2L E2-init + 3L E0-init) + BiLSTM (s42 & s123) + E0 Conv1d (+ E2)
    candidate_specs = [
        ("conf2_50_50", [d2_items, d5_items], [1.8, t_d5], [0.50, 0.50]),
        ("conf2_d2_d5_sc_e0_35_35_15_15", [d2_items, d5_items, sc42_items, e0_items], [1.8, t_d5, 1.9, 1.0], [0.35, 0.35, 0.15, 0.15]),
        ("conf2_d2_d5_sc_e0_30_30_20_20", [d2_items, d5_items, sc42_items, e0_items], [1.8, t_d5, 1.9, 1.0], [0.30, 0.30, 0.20, 0.20]),
        ("div5_30_30_12_12_16", [d2_items, d5_items, sc42_items, d3_items, e0_items], [1.8, t_d5, 1.9, 1.9, 1.0], [0.30, 0.30, 0.12, 0.12, 0.16]),
        ("div5_28_28_14_14_16", [d2_items, d5_items, sc42_items, d3_items, e0_items], [1.8, t_d5, 1.9, 1.9, 1.0], [0.28, 0.28, 0.14, 0.14, 0.16]),
        ("div5_35_25_12_12_16", [d2_items, d5_items, sc42_items, d3_items, e0_items], [1.8, t_d5, 1.9, 1.9, 1.0], [0.35, 0.25, 0.12, 0.12, 0.16]),
        ("div5_25_35_12_12_16", [d2_items, d5_items, sc42_items, d3_items, e0_items], [1.8, t_d5, 1.9, 1.9, 1.0], [0.25, 0.35, 0.12, 0.12, 0.16]),
        ("div6_28_28_12_12_06_14", [d2_items, d5_items, sc42_items, d3_items, e2_items, e0_items], [1.8, t_d5, 1.9, 1.9, 1.8, 1.0], [0.28, 0.28, 0.12, 0.12, 0.06, 0.14]),
        ("div6_25_25_14_14_06_16", [d2_items, d5_items, sc42_items, d3_items, e2_items, e0_items], [1.8, t_d5, 1.9, 1.9, 1.8, 1.0], [0.25, 0.25, 0.14, 0.14, 0.06, 0.16]),
    ]
    bias_grid = (-0.65, -0.55, -0.45)
    lm_weights = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)
    word_bonuses = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2)

    pool = []
    for cfg_id, item_list, temps, ws in candidate_specs:
        ens_items = build_logprob_ensemble(item_list, ws, temps)
        for bias in bias_grid:
            nbests = []
            flat_seqs = []
            offsets = []
            for it in ens_items:
                cal = calibrate_ctc_logits(it["logits"], blank_id=2004, temperature=1.0, blank_bias=bias)
                nb = ctc_prefix_beam_nbest_decode(
                    cal, blank_id=2004, beam_width=24, nbest_size=24, token_top_k=15, allowed_token_ids=allowed
                )
                nbests.append(nb)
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
                f"[D6 Pool] {cfg_id:30s} b={bias:+.2f} | ac_all={ac_wer_all:.4f}% "
                f"(f0={ac_wer_f0:.4f}%, f1={ac_wer_f1:.4f}%) | oracle@24={oracle_wer:.4f}%",
                flush=True,
            )
            pool.append({
                "cfg_id": cfg_id, "weights": ws, "temps": temps, "blank_bias": bias,
                "nbests": nbests, "lm_scores": lm_scores, "ac_hyps": ac_hyps,
                "ac_wer_f0": ac_wer_f0, "ac_wer_f1": ac_wer_f1, "ac_wer_all": ac_wer_all, "oracle_wer": oracle_wer,
            })

    # Tier 1: Strict Nested 2-Fold OOF Pure Acoustic
    best_ac_f0 = min(pool, key=lambda e: e["ac_wer_f0"])
    best_ac_f1 = min(pool, key=lambda e: e["ac_wer_f1"])
    oof_ac_hyps = [None] * n_samples
    for i in fold1:
        oof_ac_hyps[i] = best_ac_f0["ac_hyps"][i]
    for i in fold0:
        oof_ac_hyps[i] = best_ac_f1["ac_hyps"][i]
    oof_ac_rows = [sentence_errors(it["vid"], it["ref_ids"], h, id_to_gloss, it["input_len"]) for it, h in zip(d2_items, oof_ac_hyps)]
    oof_ac_summary = summarize_errors(oof_ac_rows)

    # Tier 2: Strict Nested 2-Fold OOF + Neural Gloss LM MAP
    def fit_map_on_fold(train_idx: list[int]) -> dict:
        r_tr = [refs[i] for i in train_idx]
        best = None
        for entry in pool:
            nbs, lms = entry["nbests"], entry["lm_scores"]
            for lmw in lm_weights:
                for wb in word_bonuses:
                    hyps = [rescore_nbest_hypotheses(nbs[i], lms[i], lm_weight=lmw, word_bonus=wb) for i in train_idx]
                    w = float(calculate_wer(r_tr, hyps))
                    if best is None or w < best["fit_wer"]:
                        best = {
                            "entry": entry, "cfg_id": entry["cfg_id"], "weights": entry["weights"],
                            "blank_bias": entry["blank_bias"], "lm_weight": lmw, "word_bonus": wb, "fit_wer": w,
                        }
        return best

    fit_f0 = fit_map_on_fold(fold0)
    fit_f1 = fit_map_on_fold(fold1)
    oof_map_hyps = [None] * n_samples
    for i in fold1:
        oof_map_hyps[i] = rescore_nbest_hypotheses(
            fit_f0["entry"]["nbests"][i], fit_f0["entry"]["lm_scores"][i],
            lm_weight=fit_f0["lm_weight"], word_bonus=fit_f0["word_bonus"],
        )
    for i in fold0:
        oof_map_hyps[i] = rescore_nbest_hypotheses(
            fit_f1["entry"]["nbests"][i], fit_f1["entry"]["lm_scores"][i],
            lm_weight=fit_f1["lm_weight"], word_bonus=fit_f1["word_bonus"],
        )
    oof_map_rows = [sentence_errors(it["vid"], it["ref_ids"], h, id_to_gloss, it["input_len"]) for it, h in zip(d2_items, oof_map_hyps)]
    oof_map_summary = summarize_errors(oof_map_rows)

    atomic_write_json(out_dir / "d6_nested_oof_pure_acoustic_predictions.json", oof_ac_rows)
    atomic_write_json(out_dir / "d6_nested_oof_neural_lm_predictions.json", oof_map_rows)

    summary = {
        "evaluation_protocol": "strict_nested_2fold_oof_zero_dev_leakage",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "model_temps": {"d2v2_conf2": 1.8, "d5_conf3_e0init": t_d5, "stage_c_s42": 1.9, "d3_s123": 1.9, "e2": 1.8, "e0": 1.0},
        "pool_records": [
            {k: e[k] for k in ("cfg_id", "weights", "blank_bias", "ac_wer_all", "ac_wer_f0", "ac_wer_f1", "oracle_wer")}
            for e in pool
        ],
        "tier1_nested_oof_pure_acoustic_beam24": {
            "fold0_fit_for_fold1": {"cfg_id": best_ac_f0["cfg_id"], "blank_bias": best_ac_f0["blank_bias"], "fit_wer": best_ac_f0["ac_wer_f0"]},
            "fold1_fit_for_fold0": {"cfg_id": best_ac_f1["cfg_id"], "blank_bias": best_ac_f1["blank_bias"], "fit_wer": best_ac_f1["ac_wer_f1"]},
            "summary": oof_ac_summary,
            "bootstrap_vs_e0": paired_bootstrap_wer_diff(e0_rows, oof_ac_rows, seed=42),
            "bootstrap_vs_stage_c": paired_bootstrap_wer_diff(sc_rows, oof_ac_rows, seed=42),
            "bootstrap_vs_d2v2_single": paired_bootstrap_wer_diff(d2_cal_rows, oof_ac_rows, seed=42),
        },
        "tier2_nested_oof_neural_lm_map": {
            "fold0_fit_for_fold1": {k: v for k, v in fit_f0.items() if k != "entry"},
            "fold1_fit_for_fold0": {k: v for k, v in fit_f1.items() if k != "entry"},
            "summary": oof_map_summary,
            "paired_vs_d2v2_single": compare_predictions(d2_cal_rows, oof_map_rows),
            "bootstrap_vs_e0": paired_bootstrap_wer_diff(e0_rows, oof_map_rows, seed=42),
            "bootstrap_vs_stage_c": paired_bootstrap_wer_diff(sc_rows, oof_map_rows, seed=42),
            "bootstrap_vs_d2v2_single": paired_bootstrap_wer_diff(d2_cal_rows, oof_map_rows, seed=42),
            "bootstrap_vs_tier1_acoustic": paired_bootstrap_wer_diff(oof_ac_rows, oof_map_rows, seed=42),
        },
    }
    atomic_write_json(out_dir / "stage_d6_ultimate_nested_oof_summary.json", summary)
    print(
        f"\n[Stage D6 ULTIMATE DONE — STRICT NESTED 2-FOLD OOF]\n"
        f"  Tier 1 Pure Acoustic (beam=24): {oof_ac_summary['wer']:.4f}% (err={oof_ac_summary['errors']})\n"
        f"  Tier 2 + Neural LM MAP:         {oof_map_summary['wer']:.4f}% (err={oof_map_summary['errors']})\n",
        flush=True,
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="20261128_d5_lowram")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lm-checkpoint", type=Path, default=DEFAULT_LM_CKPT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.smoke:
        sdir = args.smoke_dir or (PROJECT_ROOT / f"output/smoke_stage_d5_{args.tag}")
        cmd = build_stage_d5_cmd(sdir, seed=123, smoke=True)
        rc = run_logged(cmd, sdir / "smoke.log")
        if rc != 0:
            sys.exit(rc)
        audit = verify_smoke_d5(sdir)
        print("Stage D5 smoke PASSED:", json.dumps(audit, indent=2), flush=True)
        return

    if not args.lm_checkpoint.is_file():
        raise FileNotFoundError(f"Required Stage D1 Neural Gloss LM checkpoint not found: {args.lm_checkpoint}")

    manifest_path = PROJECT_ROOT / f"work_dir/CSL/stage_d5_queue_{args.tag}_manifest.json"
    if args.resume and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"tag": args.tag, "created_at": utc_now(), "stages": {}}

    def save_manifest():
        manifest["updated_at"] = utc_now()
        atomic_write_json(manifest_path, manifest)

    d5_dir = PROJECT_ROOT / f"work_dir/CSL/stage_d5_conformer3_e0init_seed123_{args.tag}"
    d5_eval_dir = PROJECT_ROOT / f"output/stage_d5_conformer3_e0init_eval_{args.tag}"
    d6_dir = PROJECT_ROOT / f"output/stage_d6_ultimate_nested_oof_{args.tag}"

    # ── Stage D5: 3-Layer Conformer-lite (E0 independent lineage, seed=123) ──
    if manifest["stages"].get("stage_d5", {}).get("status") != "completed":
        resume_ckpt = None
        if args.resume:
            latest = find_latest_epoch_ckpt(d5_dir)
            if latest is not None:
                resume_ckpt = latest[1]
                print(f"[Stage D5] Resuming from {resume_ckpt}", flush=True)
        manifest["stages"]["stage_d5"] = {"status": "running", "work_dir": str(d5_dir), "started_at": utc_now()}
        save_manifest()
        rc = run_logged(
            build_stage_d5_cmd(d5_dir, resume_ckpt=resume_ckpt, epochs=args.epochs, seed=123),
            d5_dir / "train.log",
        )
        if rc != 0:
            manifest["stages"]["stage_d5"]["status"] = f"failed_rc_{rc}"
            save_manifest()
            sys.exit(rc)
        manifest["stages"]["stage_d5"]["status"] = "completed"
        manifest["stages"]["stage_d5"]["completed_at"] = utc_now()
        save_manifest()

    if manifest["stages"].get("stage_d5_eval", {}).get("status") != "completed":
        d5_best = d5_dir / "best_model_by_dev_wer.pt"
        manifest["stages"]["stage_d5_eval"] = {"status": "running", "output_dir": str(d5_eval_dir), "started_at": utc_now()}
        save_manifest()
        rc = run_logged(build_eval_cmd(d5_best, d5_eval_dir), d5_eval_dir / "eval.log")
        if rc != 0:
            manifest["stages"]["stage_d5_eval"]["status"] = f"failed_rc_{rc}"
            save_manifest()
            sys.exit(rc)
        manifest["stages"]["stage_d5_eval"]["status"] = "completed"
        manifest["stages"]["stage_d5_eval"]["completed_at"] = utc_now()
        save_manifest()

    # ── Stage D6: Ultimate 6-Model Dual-Conformer + BiLSTM + Conv1d Strict Nested OOF ──
    if manifest["stages"].get("stage_d6_ultimate_nested_oof", {}).get("status") != "completed":
        manifest["stages"]["stage_d6_ultimate_nested_oof"] = {"status": "running", "output_dir": str(d6_dir), "started_at": utc_now()}
        save_manifest()
        run_stage_d6_ultimate_nested_oof(
            lm_ckpt=args.lm_checkpoint,
            d5_ckpt=d5_dir / "best_model_by_dev_wer.pt",
            d5_eval_dir=d5_eval_dir,
            out_dir=d6_dir,
        )
        manifest["stages"]["stage_d6_ultimate_nested_oof"]["status"] = "completed"
        manifest["stages"]["stage_d6_ultimate_nested_oof"]["completed_at"] = utc_now()
        save_manifest()

    print("\n=== ALL STAGE D5-D6 STAGES COMPLETED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()
