#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage D7-v2 (Option A): Born-Again Pure-Skeleton Self-Distillation pipeline.

Warm-starts from the Task-1 D5 Trajectory Soup (35.04% Dev OOF, exact 30.83M
``transformer 3L + geom_asym`` architecture, 47.19 MiB FP16 ONNX) and distills
from the clean pure-skeleton zero-lag ensemble teacher (``ProbMix(0.35 * D6_6Model +
0.65 * MSKA_Fused(T=1.5))``, ``blank_bias=0.0``, pure 512d MSKA skeleton features,
zero SlowFastSign RGB, zero concat KD-drop).

Pipeline stages:
  1. ``stage_d7v2_train``: 10-epoch low-LR cosine Born-Again refinement
     (``lr=1.0e-4 -> 2e-6``, ``--no_ema_warmup``, ``concat=0.0``)
  2. ``stage_d7v2_soup``: Same-trajectory Checkpoint Soup
     (``--top-k 5 --min-epoch 3 --bn-mode ema_bn``)
  3. ``stage_d7v2_nested_oof_eval``: 2-Stage Decoupled Strict Nested 2-Fold Dev-1077 OOF
     with wide compact blank-bias grid ``(-0.55, -0.45, -0.35, -0.30, -0.25)``
  4. ``stage_d7v2_onnx_export``: Parameterized FP16 ONNX export (< 50.0 MiB) + Dev-20 parity

Supports ``--smoke`` (32-microbatch CUDA audit + real ONNX FP16 dynamic export) and ``--resume``.
Strictly NEVER accesses ``subset == "test"``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
from typing import Sequence

import onnx
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import run_stage_d7_queue as d7_queue
from scripts.train.run_stage_d7_queue import (
    DEFAULT_GLOSS_LM_MANIFEST,
    DEFAULT_GLOSS_LM_ONNX,
    SKELETONS77_DIR,
    find_latest_epoch_ckpt,
    run_logged,
    utc_now,
)
from src.common.teacher_cache import atomic_write_json


D5_SOUP_WARMSTART_CKPT = (
    PROJECT_ROOT / "output/stage_d7_p1_d5_trajectory_soup/best_trajectory_soup_bn_recal.pt"
)
BORN_AGAIN_SEQUENCE_KD_CACHE = (
    PROJECT_ROOT / "processed/csl_daily/born_again_d6_mska_seq_train/sequence_cache.json"
)
BORN_AGAIN_TEACHER_CACHE_ROOT = (
    PROJECT_ROOT / "processed/csl_daily/born_again_d6_mska_fp16"
)

D7V2_OOF_BLANK_BIASES: tuple[float, ...] = (-0.55, -0.45, -0.35, -0.30, -0.25)

REQUIRED_POSITIVE_D7V2_SMOKE_LOSS_KEYS: tuple[str, ...] = (
    "ctc_loss",
    "conv_ctc_loss",
    "va_loss",
    "kd_loss",
    "feat_kd_loss",
    "hybrid_window_kd_loss",
)


def build_stage_d7v2_cmd(
    work_dir: Path,
    *,
    resume_ckpt: Path | None = None,
    epochs: int = 10,
    seed: int = 42,
    smoke: bool = False,
) -> list[str]:
    """Build Stage D7-v2 Born-Again Pure-Skeleton train_cslt.py CLI command.

    IMPORTANT: Never emits ``--teacher_cache_root``, ``--fused_teacher_cache_root``,
    ``--hand_teacher_cache_root``, ``--kd_weight``, ``--hand_kd_weight``,
    ``--aux_ctc_weight``, ``--ce_weight``, or ``--load_hand42_model_checkpoint``
    together with ``--kd_type ctc_sequence``.
    """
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
        "--lr", "1.0e-4",
        "--encoder_lr_scale", "0.25",
        "--anchor_lr_scale", "0.5",
        "--adapter_lr_scale", "0.5",
        "--sequence_head_lr_scale", "1.0",
        "--weight_decay", "2.0e-2",
        "--batch_size", "2",
        "--accumulation_steps", "16",
        "--num_workers", "0",
        "--cache_limit", "0",
        "--torch_threads", "1",
        "--cuda_memory_fraction", "0.70",
        "--fp16",
        "--amp_init_scale", "1024.0",
        "--require_cuda",
        "--ctc_normalization", "token",
        "--lr_scheduler", "cosine",
        "--warmup_epochs", "0" if smoke else "1",
        "--min_lr", "2e-6",
        "--ema_decay", "0.999",
        "--ema_bn_decay", "0.995",
        "--no_ema_warmup",
        "--conv_ctc_weight", "0.5",
        "--va_weight", "0.08",
        "--va_final_weight", "0.02",
        "--va_temperature", "8.0",
        "--local_gloss_weight", "0.05",
        "--local_gloss_min_confidence", "0.3",
        "--local_gloss_freq_power", "0.25",
        "--concat_augment_probability", "0.0",
        "--kd_type", "ctc_sequence",
        "--sequence_kd_cache", str(BORN_AGAIN_SEQUENCE_KD_CACHE),
        "--fused_kd_weight", "0.50",
        "--feat_kd_cache_root", str(BORN_AGAIN_TEACHER_CACHE_ROOT),
        "--feat_kd_weight", "0.35",
        "--teacher_feature_dim", "512",
        "--hybrid_window_kd_weight", "0.35",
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
        cmd.extend(["--load_model_checkpoint", str(D5_SOUP_WARMSTART_CKPT)])
    if smoke:
        cmd.extend(["--max_train_batches", "32"])
    else:
        cmd.extend(["--early_stopping_patience", "4", "--early_stopping_start_epoch", "4"])
    return cmd


def build_stage_d7v2_soup_cmd(d7v2_dir: Path, soup_dir: Path) -> list[str]:
    """Invoke same-trajectory soup for the 10-epoch Born-Again trajectory."""
    return [
        sys.executable, "-u", "-X", "utf8",
        str(PROJECT_ROOT / "scripts/evaluation/run_trajectory_soup.py"),
        "--work-dir", str(d7v2_dir),
        "--top-k", "5",
        "--min-epoch", "3",
        "--bn-mode", "ema_bn",
        "--output-dir", str(soup_dir),
    ]


def run_stage_d7v2_nested_oof_eval(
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
    """Reuse Stage D7 2-Stage Nested OOF with wide compact D7V2_OOF_BLANK_BIASES."""
    prev_biases = d7_queue.D7_OOF_BLANK_BIASES
    d7_queue.D7_OOF_BLANK_BIASES = D7V2_OOF_BLANK_BIASES
    try:
        return d7_queue.run_stage_d7_nested_oof_eval(
            winning_ckpt=winning_ckpt,
            single_best_ckpt=single_best_ckpt,
            lm_onnx_path=lm_onnx_path,
            lm_manifest_path=lm_manifest_path,
            out_dir=out_dir,
            beam_width=beam_width,
            nbest_size=nbest_size,
            token_top_k=token_top_k,
        )
    finally:
        d7_queue.D7_OOF_BLANK_BIASES = prev_biases


def verify_smoke_d7v2(work_dir: Path) -> dict:
    """Verify 32-microbatch Stage D7-v2 CUDA smoke run + real ONNX FP16 dynamic export."""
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
        raise RuntimeError("Expected non-empty loss_state_dict in Stage D7-v2 checkpoint")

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
    for key in REQUIRED_POSITIVE_D7V2_SMOKE_LOSS_KEYS:
        val = ckpt.get(key)
        if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0:
            raise RuntimeError(f"Expected finite positive {key}, got {val!r}")
        losses[key] = float(val)

    lg_val = ckpt.get("local_gloss_loss")
    if lg_val is None or not isinstance(lg_val, (int, float)) or not math.isfinite(float(lg_val)) or float(lg_val) < 0.0:
        raise RuntimeError(f"Expected finite non-negative local_gloss_loss, got {lg_val!r}")
    losses["local_gloss_loss"] = float(lg_val)

    aux_aed_val = float(ckpt.get("aux_aed_loss", 0.0))
    if aux_aed_val != 0.0:
        raise RuntimeError(f"Expected aux_aed_loss == 0.0 in Stage D7-v2, got {aux_aed_val!r}")
    losses["aux_aed_loss"] = aux_aed_val

    lsd_prefixes = {k.split(".")[0] for k in loss_sd}
    for req_mod in ("feat_kd_proj", "local_gloss"):
        if req_mod not in lsd_prefixes:
            raise RuntimeError(f"Missing expected training-only module '{req_mod}' in loss_state_dict")
    if "aux_aed" in lsd_prefixes:
        raise RuntimeError("Unexpected aux_aed module in Stage D7-v2 loss_state_dict")

    feat_proj_weight = loss_sd.get("feat_kd_proj.weight")
    if feat_proj_weight is None or tuple(feat_proj_weight.shape) != (512, 512):
        raise RuntimeError(
            f"Expected pure-skeleton 512->512 feat_kd_proj.weight, got {None if feat_proj_weight is None else tuple(feat_proj_weight.shape)}"
        )

    cw = loss_sd.get("local_gloss.class_weights")
    if cw is None or not torch.isfinite(cw).all().item() or float(cw.max().item()) <= 1.0:
        raise RuntimeError("Expected finite smoothed inverse-frequency local_gloss.class_weights in loss_state_dict")
    lg_diag = ckpt.get("local_gloss_diagnostics") or {}
    if int(lg_diag.get("total_tokens", 0)) <= 0:
        raise RuntimeError(f"Expected local_gloss_diagnostics total_tokens > 0, got {lg_diag}")
    if int(lg_diag.get("accepted_tokens", 0)) > 0 and losses["local_gloss_loss"] <= 0.0:
        raise RuntimeError(f"Accepted {lg_diag['accepted_tokens']} local_gloss tokens but local_gloss_loss <= 0")

    dev0_path = work_dir / "dev_metrics_epoch_0.json"
    dev1_path = work_dir / "dev_metrics_epoch_1.json"
    dev0_wer = json.loads(dev0_path.read_text(encoding="utf-8"))["ctc"]["wer"] if dev0_path.is_file() else None
    dev1_wer = json.loads(dev1_path.read_text(encoding="utf-8"))["ctc"]["wer"] if dev1_path.is_file() else None
    if dev0_wer is None or not (34.5 <= float(dev0_wer) <= 36.5):
        raise RuntimeError(
            f"Expected epoch0_dev_wer to reproduce D5 Soup (~35.59% uncal), got {dev0_wer!r}"
        )

    # Real ONNX FP16 dynamic export audit
    onnx_out_dir = work_dir / "onnx_smoke"
    onnx_manifest = export_d5_onnx(
        onnx_out_dir,
        checkpoint_path=smoke_ckpt,
        model_stem="smoke_stage_d7v2_born_again",
    )

    detected_cfg = onnx_manifest["architecture"]
    expected_arch = {
        "sequence_head": "transformer",
        "seq_hidden": 256,
        "seq_layers": 3,
        "holistic_context_head": "geom_asym",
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
    if fp16_mib >= 50.0:
        raise RuntimeError(f"Stage D7-v2 FP16 ONNX too large: {fp16_mib:.3f} MiB (budget < 50.0 MiB)")

    for req_len in ("16", "64", "96", "208"):
        if req_len not in onnx_manifest["dynamic_length_parity"]:
            raise RuntimeError(f"Missing dynamic length parity check for T={req_len}")

    dev20_mm = int(onnx_manifest["dev20_parity"]["fp16_greedy_mismatches"])
    if dev20_mm != 0:
        raise RuntimeError(f"Expected 0/20 Dev-20 FP16 greedy mismatches, got {dev20_mm}/20")

    audit = {
        "status": "passed",
        "created_at_utc": utc_now(),
        "work_dir": str(work_dir.resolve()),
        "smoke_checkpoint": str(smoke_ckpt.resolve()),
        "warmstart_checkpoint": str(D5_SOUP_WARMSTART_CKPT.resolve()),
        "detected_cfg": detected_cfg,
        "total_parameters": int(onnx_manifest["total_parameters"]),
        "amp_overflow_total": amp_overflows,
        "ema_num_updates": int(ema["num_updates"]),
        "loss_state_dict_tensors": len(loss_sd),
        "loss_state_dict_modules": sorted(lsd_prefixes),
        "feat_kd_proj_shape": list(feat_proj_weight.shape),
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="20261202_d7v2")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lm-onnx", type=Path, default=DEFAULT_GLOSS_LM_ONNX)
    parser.add_argument("--lm-manifest", type=Path, default=DEFAULT_GLOSS_LM_MANIFEST)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.smoke:
        sdir = args.smoke_dir or (PROJECT_ROOT / f"output/smoke_stage_d7v2_{args.tag}")
        cmd = build_stage_d7v2_cmd(sdir, seed=args.seed, smoke=True)
        rc = run_logged(cmd, sdir / "smoke.log")
        if rc != 0:
            return rc
        audit = verify_smoke_d7v2(sdir)
        print("Stage D7-v2 smoke PASSED:", json.dumps(audit, indent=2), flush=True)
        return 0

    if not args.lm_onnx.is_file():
        raise FileNotFoundError(f"Required Pocket ONNX Gloss LM not found: {args.lm_onnx}")
    if not args.lm_manifest.is_file():
        raise FileNotFoundError(f"Required Pocket ONNX Gloss LM manifest not found: {args.lm_manifest}")

    manifest_path = PROJECT_ROOT / f"work_dir/CSL/stage_d7v2_born_again_{args.tag}_manifest.json"
    if args.resume and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"tag": args.tag, "created_at": utc_now(), "stages": {}}

    def save_manifest() -> None:
        manifest["updated_at"] = utc_now()
        atomic_write_json(manifest_path, manifest)

    d7v2_dir = PROJECT_ROOT / f"work_dir/CSL/stage_d7v2_born_again_seed{args.seed}_{args.tag}"
    d7v2_soup_dir = PROJECT_ROOT / f"output/stage_d7v2_soup_{args.tag}"
    d7v2_oof_dir = PROJECT_ROOT / f"output/stage_d7v2_eval_{args.tag}"
    d7v2_onnx_dir = PROJECT_ROOT / f"output/stage_d7v2_onnx_export_{args.tag}"

    # ── Stage 1: Stage D7-v2 Born-Again Training ──
    if manifest["stages"].get("stage_d7v2_train", {}).get("status") != "completed":
        resume_ckpt = None
        if args.resume:
            latest = find_latest_epoch_ckpt(d7v2_dir)
            if latest is not None:
                resume_ckpt = latest[1]
                print(f"[Stage D7-v2 Train] Resuming from {resume_ckpt}", flush=True)
        manifest["stages"]["stage_d7v2_train"] = {
            "status": "running",
            "work_dir": str(d7v2_dir),
            "started_at": utc_now(),
        }
        save_manifest()
        rc = run_logged(
            build_stage_d7v2_cmd(d7v2_dir, resume_ckpt=resume_ckpt, epochs=args.epochs, seed=args.seed),
            d7v2_dir / "queue_train.log",
        )
        if rc != 0:
            manifest["stages"]["stage_d7v2_train"]["status"] = f"failed_rc_{rc}"
            save_manifest()
            return rc
        manifest["stages"]["stage_d7v2_train"]["status"] = "completed"
        manifest["stages"]["stage_d7v2_train"]["completed_at"] = utc_now()
        save_manifest()

    # ── Stage 2: Same-Trajectory Checkpoint Soup (ema_bn, min_epoch=3) ──
    if manifest["stages"].get("stage_d7v2_soup", {}).get("status") != "completed":
        manifest["stages"]["stage_d7v2_soup"] = {
            "status": "running",
            "output_dir": str(d7v2_soup_dir),
            "started_at": utc_now(),
        }
        save_manifest()
        rc = run_logged(build_stage_d7v2_soup_cmd(d7v2_dir, d7v2_soup_dir), d7v2_soup_dir / "soup.log")
        if rc != 0:
            manifest["stages"]["stage_d7v2_soup"]["status"] = f"failed_rc_{rc}"
            save_manifest()
            return rc
        manifest["stages"]["stage_d7v2_soup"]["status"] = "completed"
        manifest["stages"]["stage_d7v2_soup"]["completed_at"] = utc_now()
        save_manifest()

    # Resolve winning checkpoint (adopted soup vs single best)
    soup_summary = json.loads((d7v2_soup_dir / "soup_summary.json").read_text(encoding="utf-8"))
    single_best_ckpt = d7v2_dir / "best_model_by_dev_wer.pt"
    if soup_summary.get("winning_soup", {}).get("adopted_over_anchor"):
        winning_ckpt = Path(soup_summary["winning_soup"]["best_checkpoint"])
    else:
        winning_ckpt = single_best_ckpt

    # ── Stage 3: 2-Stage Decoupled Strict Nested 2-Fold Dev-1077 OOF ──
    if manifest["stages"].get("stage_d7v2_nested_oof_eval", {}).get("status") != "completed":
        manifest["stages"]["stage_d7v2_nested_oof_eval"] = {
            "status": "running",
            "output_dir": str(d7v2_oof_dir),
            "winning_checkpoint": str(winning_ckpt),
            "started_at": utc_now(),
        }
        save_manifest()
        oof_payload = run_stage_d7v2_nested_oof_eval(
            winning_ckpt=winning_ckpt,
            single_best_ckpt=single_best_ckpt,
            lm_onnx_path=args.lm_onnx,
            lm_manifest_path=args.lm_manifest,
            out_dir=d7v2_oof_dir,
        )
        manifest["stages"]["stage_d7v2_nested_oof_eval"]["status"] = "completed"
        manifest["stages"]["stage_d7v2_nested_oof_eval"]["dev_gates"] = oof_payload["dev_gates"]
        manifest["stages"]["stage_d7v2_nested_oof_eval"]["completed_at"] = utc_now()
        save_manifest()
        del oof_payload
        gc.collect()

    # ── Stage 4: Parameterized FP16 ONNX Export (< 50 MiB) + Dev-20 Parity ──
    if manifest["stages"].get("stage_d7v2_onnx_export", {}).get("status") != "completed":
        from scripts.deploy.export_onnx_models import export_d5_onnx

        oof_data = json.loads((d7v2_oof_dir / "nested_oof_summary.json").read_text(encoding="utf-8"))
        manifest["stages"]["stage_d7v2_onnx_export"] = {
            "status": "running",
            "output_dir": str(d7v2_onnx_dir),
            "checkpoint": str(winning_ckpt),
            "started_at": utc_now(),
        }
        save_manifest()
        onnx_manifest = export_d5_onnx(
            d7v2_onnx_dir,
            checkpoint_path=winning_ckpt,
            model_stem="csl_daily_holistic77_conformer3_d7v2",
            decoder_cfg=oof_data["frozen_acoustic_config"],
        )
        manifest["stages"]["stage_d7v2_onnx_export"]["status"] = "completed"
        manifest["stages"]["stage_d7v2_onnx_export"]["model_asset"] = onnx_manifest["model_asset"]
        manifest["stages"]["stage_d7v2_onnx_export"]["model_mib"] = onnx_manifest["model_mib"]
        manifest["stages"]["stage_d7v2_onnx_export"]["completed_at"] = utc_now()
        save_manifest()

    print("\n=== ALL STAGE D7-V2 BORN-AGAIN DEV & ONNX STAGES COMPLETED SUCCESSFULLY ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
