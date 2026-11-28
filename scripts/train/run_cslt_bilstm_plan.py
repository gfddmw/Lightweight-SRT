#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Launcher and smoke-test verifier for E1-E4 BiLSTM + Regularization + VAC experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INIT = PROJECT_ROOT / "work_dir/CSL/local_gloss_20261113/local/best_model_by_dev_wer.pt"
MSKA_FUSED_CACHE = PROJECT_ROOT / "processed/csl_daily/mska_teacher_all_fp32_rawlen/fused"


def build_train_command(args) -> list[str]:
    exp = args.exp
    epochs = args.epochs
    if epochs is None:
        epochs = {"e1": 20, "e2": 30, "e3": 20, "e4": 40}[exp]
    if args.smoke:
        epochs = 1

    cmd = [
        sys.executable,
        "-u",
        "-X",
        "utf8",
        str(PROJECT_ROOT / "src/student_model/train_cslt.py"),
        "--skeleton_layout", "hand42",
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
        "--warmup_epochs", "0" if args.smoke else "2",
        "--min_lr", "1e-6",
        "--ema_decay", "0.999",
        "--encoder_dropout", "0.1",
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
        "--seed", str(args.seed),
        "--epochs", str(epochs),
        "--work_dir", str(args.work_dir),
    ]

    if not args.smoke:
        cmd.extend([
            "--early_stopping_patience", "5",
            "--early_stopping_start_epoch", "8",
        ])
    else:
        cmd.extend(["--max_train_batches", "32"])

    if exp != "e3":
        cmd.extend([
            "--temporal_augment_probability", "1.0",
            "--temporal_length_min", "0.7",
            "--temporal_length_max", "1.3",
            "--temporal_infeasible_policy", "preserve",
        ])

    if exp == "e1":
        if args.resume_checkpoint:
            cmd.extend(["--resume_checkpoint", str(args.resume_checkpoint)])
        else:
            init_ckpt = args.init_checkpoint or DEFAULT_INIT
            cmd.extend(["--load_model_checkpoint", str(init_ckpt)])
        cmd.extend([
            "--sequence_head", "none",
            "--lr", "3e-4",
            "--encoder_lr_scale", "0.3333333333333333",
            "--adapter_lr_scale", "1.0",
        ])
    elif exp == "e2":
        if args.resume_checkpoint:
            cmd.extend(["--resume_checkpoint", str(args.resume_checkpoint)])
        else:
            init_ckpt = args.init_checkpoint or DEFAULT_INIT
            cmd.extend(["--load_model_checkpoint", str(init_ckpt)])
        cmd.extend([
            "--sequence_head", "bilstm",
            "--seq_hidden", "256",
            "--seq_layers", "2",
            "--seq_dropout", "0.2",
            "--conv_ctc_weight", "1.0",
            "--va_weight", str(args.va_weight),
            "--va_temperature", "8.0",
            "--lr", "1e-3",
            "--encoder_lr_scale", "0.1",
            "--adapter_lr_scale", "0.3",
            "--sequence_head_lr_scale", "1.0",
        ])
    elif exp == "e3":
        if args.resume_checkpoint:
            cmd.extend(["--resume_checkpoint", str(args.resume_checkpoint)])
        else:
            if not args.init_checkpoint:
                raise ValueError("E3 requires --init-checkpoint pointing to E2 best_model_by_dev_wer.pt")
            cmd.extend(["--load_model_checkpoint", str(args.init_checkpoint)])
        cmd.extend([
            "--sequence_head", "bilstm",
            "--seq_hidden", "256",
            "--seq_layers", "2",
            "--seq_dropout", "0.2",
            "--conv_ctc_weight", "1.0",
            "--va_weight", str(args.va_weight),
            "--va_temperature", "8.0",
            "--fused_teacher_cache_root", str(MSKA_FUSED_CACHE),
            "--kd_type", "native_frame",
            "--fused_kd_weight", "0.5",
            "--kd_temperature", "2.0",
            "--lr", "3e-4",
            "--encoder_lr_scale", "0.3333333333333333",
            "--adapter_lr_scale", "0.5",
            "--sequence_head_lr_scale", "1.0",
        ])
    elif exp == "e4":
        if args.resume_checkpoint:
            cmd.extend(["--resume_checkpoint", str(args.resume_checkpoint)])
        cmd.extend([
            "--sequence_head", "bilstm",
            "--seq_hidden", "256",
            "--seq_layers", "2",
            "--seq_dropout", "0.2",
            "--conv_ctc_weight", "1.0",
            "--va_weight", str(args.va_weight),
            "--va_temperature", "8.0",
            "--lr", "1e-3",
            "--encoder_lr_scale", "1.0",
            "--adapter_lr_scale", "1.0",
            "--sequence_head_lr_scale", "1.0",
        ])
    else:
        raise ValueError(f"Unknown experiment: {exp}")

    return cmd


def state_sha256(state_dict: dict) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state_dict.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str((value.dtype, tuple(value.shape))).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def verify_smoke_output(work_dir: Path, init_checkpoint: Path | None) -> dict:
    epoch1_ckpts = list(work_dir.glob("epoch_1_loss_*.pt"))
    if len(epoch1_ckpts) != 1:
        raise RuntimeError(f"Expected 1 epoch_1 checkpoint in {work_dir}, found {len(epoch1_ckpts)}")
    ckpt = torch.load(epoch1_ckpts[0], map_location="cpu", weights_only=True)
    if ckpt.get("amp_overflow_total", 0) != 0:
        raise RuntimeError(f"Smoke had AMP overflows: {ckpt.get('amp_overflow_total')}")
    model_state = ckpt["model_state_dict"]
    if not all(torch.isfinite(v).all().item() for v in model_state.values() if v.is_floating_point()):
        raise RuntimeError("Non-finite model parameters after smoke")
    ema_state = ckpt.get("ema_state_dict")
    if not ema_state or ema_state.get("num_updates", 0) < 2:
        raise RuntimeError(f"Expected >= 2 EMA updates in smoke, got {ema_state and ema_state.get('num_updates')}")
    if not all(
        torch.isfinite(v).all().item()
        for v in ema_state["module_state_dict"].values()
        if v.is_floating_point()
    ):
        raise RuntimeError("Non-finite EMA parameters after smoke")

    changed_from_init = None
    if init_checkpoint is not None:
        raw_init = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
        init_state = raw_init.get("model_state_dict", raw_init) if isinstance(raw_init, dict) else raw_init
        shared_keys = [k for k in init_state if k in model_state and init_state[k].is_floating_point()]
        max_delta = max(
            float((model_state[k].float() - init_state[k].float()).abs().max().item())
            for k in shared_keys
        )
        changed_from_init = max_delta > 0.0
        if not changed_from_init:
            raise RuntimeError("Model weights did not change during smoke updates")

    dev0 = json.loads((work_dir / "dev_metrics_epoch_0.json").read_text(encoding="utf-8"))
    dev1 = json.loads((work_dir / "dev_metrics_epoch_1.json").read_text(encoding="utf-8"))
    summary = {
        "status": "passed",
        "work_dir": str(work_dir.resolve()),
        "amp_overflow_total": ckpt["amp_overflow_total"],
        "ema_num_updates": ema_state["num_updates"],
        "changed_from_init": changed_from_init,
        "epoch0_dev_wer": dev0["ctc"]["wer"],
        "epoch1_dev_wer": dev1["ctc"]["wer"],
        "epoch1_train_ctc": ckpt["ctc_loss"],
        "epoch1_train_conv_ctc": ckpt.get("conv_ctc_loss", 0.0),
        "epoch1_train_va": ckpt.get("va_loss", 0.0),
        "model_sha256": state_sha256(model_state),
        "ema_sha256": state_sha256(ema_state["module_state_dict"]),
    }
    (work_dir / "smoke_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True, choices=("e1", "e2", "e3", "e4"))
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--va-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args(argv)

    cmd = build_train_command(args)
    if args.print_only:
        print(" ".join(cmd))
        return

    continuing_in_place = bool(
        args.resume_checkpoint
        and args.resume_checkpoint.resolve().parent == args.work_dir.resolve()
    )
    if not continuing_in_place and args.work_dir.exists() and any(args.work_dir.iterdir()):
        raise ValueError(f"Work dir already exists and is non-empty: {args.work_dir}")

    print("Running command:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)

    if args.smoke:
        init_ckpt = args.init_checkpoint or (DEFAULT_INIT if args.exp in ("e1", "e2") else None)
        audit = verify_smoke_output(args.work_dir, init_ckpt)
        print("Smoke audit PASSED:", json.dumps(audit, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
