#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Serial queue runner for E1 (regularization + EMA) followed by E2 (BiLSTM + VAC).

Supports --resume to skip completed stages and automatically resume interrupted
training stages from their latest epoch_N_loss_*.pt checkpoint.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_TAG = "20261123_lowram"
MANIFEST_PATH = PROJECT_ROOT / f"work_dir/CSL/bilstm_plan_{RUN_TAG}_manifest.json"
ANCHOR_CALIBRATED_PREDS = PROJECT_ROOT / "work_dir/CSL/local_gloss_20261113/local/dev_predictions_epoch_6.json"
EPOCH_CKPT_RE = re.compile(r"^epoch_(\d+)_loss_.*\.pt$")


def save_manifest(data: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST_PATH.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, MANIFEST_PATH)


def find_latest_epoch_checkpoint(work_dir: Path) -> Path | None:
    if not work_dir.is_dir():
        return None
    matches = []
    for path in work_dir.iterdir():
        if not path.is_file():
            continue
        m = EPOCH_CKPT_RE.match(path.name)
        if m:
            matches.append((int(m.group(1)), path))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0])
    return matches[-1][1]


def run_step(stage_name: str, cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    header = f"\n=== [{datetime.now(timezone.utc).isoformat()}] STAGE={stage_name} CMD: {' '.join(cmd)} ===\n"
    print(header, flush=True)
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(header)
        log_file.flush()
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
            log_file.flush()
        rc = proc.wait()
        footer = f"\n=== STAGE={stage_name} EXIT CODE: {rc} ===\n"
        print(footer, flush=True)
        log_file.write(footer)
        log_file.flush()
        return rc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip completed stages and resume interrupted training from latest epoch checkpoint",
    )
    parser.add_argument(
        "--print-only",
        action="store_true",
        help="Print planned commands without executing",
    )
    args = parser.parse_args(argv)

    py = sys.executable
    e1_dir = PROJECT_ROOT / f"work_dir/CSL/e1_reg_ema_seed42_{RUN_TAG}"
    e2_dir = PROJECT_ROOT / f"work_dir/CSL/e2_bilstm_vac_seed42_{RUN_TAG}"
    e1_eval_dir = PROJECT_ROOT / f"output/e1_reg_ema_eval_{RUN_TAG}"
    e2_eval_dir = PROJECT_ROOT / f"output/e2_bilstm_vac_eval_{RUN_TAG}"
    log_root = PROJECT_ROOT / f"output/bilstm_plan_queue_{RUN_TAG}"

    if args.resume and MANIFEST_PATH.is_file():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        manifest["runner_pid"] = os.getpid()
        manifest["resumed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["status"] = "running"
    else:
        manifest = {
            "runner_pid": os.getpid(),
            "run_tag": RUN_TAG,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "running",
            "stages": {
                "e1_train": {"status": "pending", "work_dir": str(e1_dir)},
                "e1_eval": {"status": "pending", "output_dir": str(e1_eval_dir)},
                "e2_train": {"status": "pending", "work_dir": str(e2_dir)},
                "e2_eval": {"status": "pending", "output_dir": str(e2_eval_dir)},
            },
        }

    stages = [
        (
            "e1_train",
            e1_dir,
            [
                py, "-u", "-X", "utf8",
                str(PROJECT_ROOT / "scripts/train/run_cslt_bilstm_plan.py"),
                "--exp", "e1",
                "--work-dir", str(e1_dir),
                "--epochs", "20",
                "--seed", "42",
            ],
            log_root / "e1_train.log",
        ),
        (
            "e1_eval",
            None,
            [
                py, "-u", "-X", "utf8",
                str(PROJECT_ROOT / "scripts/evaluation/evaluate_cslt_generalization_gap.py"),
                "--checkpoint", str(e1_dir / "best_model_by_dev_wer.pt"),
                "--output-dir", str(e1_eval_dir),
                "--num-workers", "0",
                "--cache-limit", "0",
                "--ctc-temperature", "1.0",
                "--ctc-blank-bias", "0.0",
                "--calibrate-grid",
                "--anchor-predictions", str(ANCHOR_CALIBRATED_PREDS),
            ],
            log_root / "e1_eval.log",
        ),
        (
            "e2_train",
            e2_dir,
            [
                py, "-u", "-X", "utf8",
                str(PROJECT_ROOT / "scripts/train/run_cslt_bilstm_plan.py"),
                "--exp", "e2",
                "--work-dir", str(e2_dir),
                "--epochs", "30",
                "--va-weight", "0.5",
                "--seed", "42",
            ],
            log_root / "e2_train.log",
        ),
        (
            "e2_eval",
            None,
            [
                py, "-u", "-X", "utf8",
                str(PROJECT_ROOT / "scripts/evaluation/evaluate_cslt_generalization_gap.py"),
                "--checkpoint", str(e2_dir / "best_model_by_dev_wer.pt"),
                "--output-dir", str(e2_eval_dir),
                "--num-workers", "0",
                "--cache-limit", "0",
                "--ctc-temperature", "1.0",
                "--ctc-blank-bias", "0.0",
                "--calibrate-grid",
                "--anchor-predictions", str(ANCHOR_CALIBRATED_PREDS),
            ],
            log_root / "e2_eval.log",
        ),
    ]

    if args.print_only:
        for stage_name, train_dir, base_cmd, _ in stages:
            st = manifest["stages"][stage_name]["status"]
            if args.resume and st == "completed":
                print(f"[SKIP completed] {stage_name}")
                continue
            cmd = list(base_cmd)
            if args.resume and train_dir is not None:
                latest = find_latest_epoch_checkpoint(train_dir)
                if latest is not None:
                    cmd.extend(["--resume-checkpoint", str(latest)])
            print(f"[RUN] {stage_name}: {' '.join(cmd)}")
        return

    save_manifest(manifest)

    for stage_name, train_dir, base_cmd, log_path in stages:
        if args.resume and manifest["stages"][stage_name].get("status") == "completed":
            print(f"Skipping already completed stage: {stage_name}", flush=True)
            continue

        cmd = list(base_cmd)
        if args.resume and train_dir is not None:
            latest = find_latest_epoch_checkpoint(train_dir)
            if latest is not None:
                cmd.extend(["--resume-checkpoint", str(latest)])
                manifest["stages"][stage_name]["resumed_from"] = str(latest)
                print(f"Resuming {stage_name} from {latest}", flush=True)

        manifest["stages"][stage_name]["status"] = "running"
        manifest["stages"][stage_name]["started_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["stages"][stage_name]["log_path"] = str(log_path)
        save_manifest(manifest)

        rc = run_step(stage_name, cmd, log_path)
        manifest["stages"][stage_name]["exit_code"] = rc
        manifest["stages"][stage_name]["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        if rc != 0:
            manifest["stages"][stage_name]["status"] = "failed"
            manifest["status"] = "failed"
            manifest["failed_stage"] = stage_name
            save_manifest(manifest)
            raise SystemExit(rc)
        manifest["stages"][stage_name]["status"] = "completed"
        save_manifest(manifest)

    manifest["status"] = "completed"
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    save_manifest(manifest)
    print("\nALL STAGES (E1 + E1_EVAL + E2 + E2_EVAL) COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
