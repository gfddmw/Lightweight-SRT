#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Serial queue & CUDA smoke preflight for Stage B (holistic77 full-context) -> Stage C (hybrid KD)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.teacher_cache import atomic_write_json

E2_ANCHOR_CKPT = PROJECT_ROOT / "work_dir/CSL/e2_bilstm_vac_seed42_20261123_lowram/best_model_by_dev_wer.pt"
E2_CAL_PREDS = PROJECT_ROOT / "output/e2_bilstm_vac_eval_20261123_lowram/dev_predictions_calibrated_grid_best.json"
SKELETONS77_DIR = PROJECT_ROOT / "processed/csl_daily/skeletons77"
SEQUENCE_KD_CACHE = PROJECT_ROOT / "processed/csl_daily/mska_sequence_train_20261111/sequence_cache.json"
MSKA_FUSED_CACHE = PROJECT_ROOT / "processed/csl_daily/mska_teacher_all_fp32_rawlen/fused"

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


def common_base_args(work_dir: Path, epochs: int, seed: int, smoke: bool) -> list[str]:
    cmd = [
        sys.executable, "-u", "-X", "utf8",
        str(PROJECT_ROOT / "src/student_model/train_cslt.py"),
        "--skeleton_layout", "holistic77",
        "--skeleton_dir", str(SKELETONS77_DIR),
        "--holistic_parts", "hands",
        "--holistic_context_head", "geom_asym",
        "--holistic_context_dropout", "0.15",
        "--sequence_head", "bilstm",
        "--seq_hidden", "256",
        "--seq_layers", "2",
        "--seq_dropout", "0.2",
        "--encoder_dropout", "0.1",
        "--optimizer", "adamw",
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
        "--va_temperature", "8.0",
        "--local_gloss_weight", "0.05",
        "--local_gloss_min_confidence", "0.3",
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
    if smoke:
        cmd.extend(["--max_train_batches", "32"])
    else:
        cmd.extend(["--early_stopping_patience", "5", "--early_stopping_start_epoch", "8"])
    return cmd


def build_stage_b_cmd(
    work_dir: Path,
    *,
    init_hand42_ckpt: Path = E2_ANCHOR_CKPT,
    resume_ckpt: Path | None = None,
    epochs: int = 25,
    seed: int = 42,
    smoke: bool = False,
) -> list[str]:
    cmd = common_base_args(work_dir, epochs=epochs, seed=seed, smoke=smoke)
    if resume_ckpt is not None:
        cmd.extend(["--resume_checkpoint", str(resume_ckpt)])
    else:
        cmd.extend(["--load_hand42_model_checkpoint", str(init_hand42_ckpt)])
    cmd.extend([
        "--lr", "5e-4",
        "--encoder_lr_scale", "0.2",
        "--anchor_lr_scale", "0.5",
        "--adapter_lr_scale", "0.4",
        "--sequence_head_lr_scale", "0.5",
        "--va_weight", "0.15",
        "--va_final_weight", "0.02",
        "--temporal_augment_probability", "1.0",
        "--temporal_length_min", "0.75",
        "--temporal_length_max", "1.25",
        "--temporal_infeasible_policy", "preserve",
    ])
    return cmd


def build_stage_c_cmd(
    work_dir: Path,
    *,
    init_stage_b_ckpt: Path,
    resume_ckpt: Path | None = None,
    epochs: int = 20,
    seed: int = 42,
    smoke: bool = False,
) -> list[str]:
    cmd = common_base_args(work_dir, epochs=epochs, seed=seed, smoke=smoke)
    if resume_ckpt is not None:
        cmd.extend(["--resume_checkpoint", str(resume_ckpt)])
    else:
        cmd.extend(["--load_model_checkpoint", str(init_stage_b_ckpt)])
    cmd.extend([
        "--lr", "2.5e-4",
        "--encoder_lr_scale", "0.25",
        "--anchor_lr_scale", "0.6",
        "--adapter_lr_scale", "0.5",
        "--sequence_head_lr_scale", "0.6",
        "--va_weight", "0.08",
        "--va_final_weight", "0.01",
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
        "--temporal_augment_probability", "0.5",
        "--temporal_length_min", "0.8",
        "--temporal_length_max", "1.2",
        "--temporal_infeasible_policy", "preserve",
    ])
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
        "--anchor-predictions", str(E2_CAL_PREDS),
    ]


def verify_smoke(work_dir: Path) -> dict:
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
    dev0 = json.loads((work_dir / "dev_metrics_epoch_0.json").read_text(encoding="utf-8"))
    dev1 = json.loads((work_dir / "dev_metrics_epoch_1.json").read_text(encoding="utf-8"))
    audit = {
        "status": "passed",
        "work_dir": str(work_dir.resolve()),
        "amp_overflow_total": ckpt["amp_overflow_total"],
        "ema_num_updates": ema["num_updates"],
        "ema_bn_buffer_decay": ema.get("bn_buffer_decay"),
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="20261126_lowram")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage-b-epochs", type=int, default=25)
    parser.add_argument("--stage-c-epochs", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-b", action="store_true")
    parser.add_argument("--smoke-c", action="store_true")
    parser.add_argument("--smoke-dir", type=Path, default=None)
    parser.add_argument("--smoke-c-init", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.smoke_b:
        sdir = args.smoke_dir or (PROJECT_ROOT / f"output/smoke_stage_b_{args.tag}")
        cmd = build_stage_b_cmd(sdir, seed=args.seed, smoke=True)
        rc = run_logged(cmd, sdir / "smoke.log")
        if rc != 0:
            sys.exit(rc)
        audit = verify_smoke(sdir)
        print("Stage B smoke PASSED:", json.dumps(audit, indent=2))
        return

    if args.smoke_c:
        if not args.smoke_c_init:
            raise ValueError("--smoke-c requires --smoke-c-init pointing to a holistic77 BiLSTM+geom_asym checkpoint")
        sdir = args.smoke_dir or (PROJECT_ROOT / f"output/smoke_stage_c_{args.tag}")
        cmd = build_stage_c_cmd(sdir, init_stage_b_ckpt=args.smoke_c_init, seed=args.seed, smoke=True)
        rc = run_logged(cmd, sdir / "smoke.log")
        if rc != 0:
            sys.exit(rc)
        audit = verify_smoke(sdir)
        print("Stage C smoke PASSED:", json.dumps(audit, indent=2))
        return

    b_dir = PROJECT_ROOT / f"work_dir/CSL/stage_b_holistic77_asym_seed{args.seed}_{args.tag}"
    b_eval_dir = PROJECT_ROOT / f"output/stage_b_eval_seed{args.seed}_{args.tag}"
    c_dir = PROJECT_ROOT / f"work_dir/CSL/stage_c_hybrid_kd_seed{args.seed}_{args.tag}"
    c_eval_dir = PROJECT_ROOT / f"output/stage_c_eval_seed{args.seed}_{args.tag}"
    manifest_path = PROJECT_ROOT / f"work_dir/CSL/stage_b_c_seed{args.seed}_{args.tag}_manifest.json"
    queue_log = PROJECT_ROOT / f"work_dir/CSL/stage_b_c_seed{args.seed}_{args.tag}_queue.log"

    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if (args.resume and manifest_path.exists())
        else {"tag": args.tag, "seed": args.seed, "stages": {}}
    )

    def save_m():
        manifest["updated_at"] = utc_now()
        atomic_write_json(manifest_path, manifest)

    # 1. Stage B Training
    if manifest["stages"].get("stage_b", {}).get("status") != "completed":
        res_ckpt = None
        if args.resume:
            latest = find_latest_epoch_ckpt(b_dir)
            if latest:
                res_ckpt = latest[1]
                print(f"[Queue] Resuming Stage B from {res_ckpt.name}", flush=True)
        cmd_b = build_stage_b_cmd(b_dir, resume_ckpt=res_ckpt, epochs=args.stage_b_epochs, seed=args.seed)
        manifest["stages"]["stage_b"] = {"status": "running", "work_dir": str(b_dir), "started_at": utc_now()}
        save_m()
        rc = run_logged(cmd_b, queue_log)
        if rc != 0:
            manifest["stages"]["stage_b"]["status"] = "failed"
            manifest["stages"]["stage_b"]["returncode"] = rc
            save_m()
            sys.exit(rc)
        manifest["stages"]["stage_b"]["status"] = "completed"
        save_m()

    b_best = b_dir / "best_model_by_dev_wer.pt"
    # 2. Stage B 3-Tier Evaluation
    if manifest["stages"].get("stage_b_eval", {}).get("status") != "completed":
        manifest["stages"]["stage_b_eval"] = {"status": "running", "output_dir": str(b_eval_dir), "started_at": utc_now()}
        save_m()
        rc = run_logged(build_eval_cmd(b_best, b_eval_dir), queue_log)
        if rc != 0:
            manifest["stages"]["stage_b_eval"]["status"] = "failed"
            save_m()
            sys.exit(rc)
        manifest["stages"]["stage_b_eval"]["status"] = "completed"
        save_m()

    # 3. Stage C Hybrid Distillation Training
    if manifest["stages"].get("stage_c", {}).get("status") != "completed":
        res_ckpt = None
        if args.resume:
            latest = find_latest_epoch_ckpt(c_dir)
            if latest:
                res_ckpt = latest[1]
                print(f"[Queue] Resuming Stage C from {res_ckpt.name}", flush=True)
        cmd_c = build_stage_c_cmd(c_dir, init_stage_b_ckpt=b_best, resume_ckpt=res_ckpt, epochs=args.stage_c_epochs, seed=args.seed)
        manifest["stages"]["stage_c"] = {"status": "running", "work_dir": str(c_dir), "started_at": utc_now()}
        save_m()
        rc = run_logged(cmd_c, queue_log)
        if rc != 0:
            manifest["stages"]["stage_c"]["status"] = "failed"
            manifest["stages"]["stage_c"]["returncode"] = rc
            save_m()
            sys.exit(rc)
        manifest["stages"]["stage_c"]["status"] = "completed"
        save_m()

    c_best = c_dir / "best_model_by_dev_wer.pt"
    # 4. Stage C 3-Tier Evaluation
    if manifest["stages"].get("stage_c_eval", {}).get("status") != "completed":
        manifest["stages"]["stage_c_eval"] = {"status": "running", "output_dir": str(c_eval_dir), "started_at": utc_now()}
        save_m()
        rc = run_logged(build_eval_cmd(c_best, c_eval_dir), queue_log)
        if rc != 0:
            manifest["stages"]["stage_c_eval"]["status"] = "failed"
            save_m()
            sys.exit(rc)
        manifest["stages"]["stage_c_eval"]["status"] = "completed"
        save_m()

    print(f"[Queue] ALL STAGES (B -> B_eval -> C -> C_eval) COMPLETED! Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
