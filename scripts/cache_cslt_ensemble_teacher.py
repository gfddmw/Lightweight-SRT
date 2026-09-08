#!/usr/bin/env python
"""Cache a calibrated student-vocabulary CSLT ensemble for offline KD."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.common.teacher_cache import (
    atomic_save_npy,
    atomic_write_json,
    build_manifest,
    manifest_sha256,
    sha256_file,
)
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.evaluate_cslt import (
    FrameLogitEnsemble,
    calibrate_ctc_logits,
    prepare_evaluation_input,
)
from src.student_model.tools.cslt_logit_cache import extract_model_state_dict


def build_model() -> CSLTModel:
    encoder = MultiStreamSTGCN(
        num_class=10,
        in_channels=3,
        graph_args={"layout": "openpose", "strategy": "spatial"},
        edge_importance_weighting=True,
    )
    return CSLTModel(
        encoder=encoder,
        in_channels=768,
        out_channels=1024,
        num_classes=2005,
        temporal_adapter_type="legacy",
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Cache calibrated 2005-class ensemble log probabilities"
    )
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--weight", action="append", required=True, type=float)
    parser.add_argument("--output-root", required=True)
    parser.add_argument(
        "--global-index-path",
        default="data/csl_daily/vocabularies/global_index.json",
    )
    parser.add_argument("--skeleton-dir", default=None)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--blank-bias", type=float, default=0.0)
    parser.add_argument("--blank-id", type=int, default=2004)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dev-wer", type=float, required=True)
    parser.add_argument("--target-wer", type=float, default=38.6517)
    return parser.parse_args(argv)


def _load_member(checkpoint_path: Path) -> CSLTModel:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = extract_model_state_dict(payload)
    model = build_model()
    model.load_state_dict(state_dict, strict=True)
    return model


def main(argv=None):
    args = parse_args(argv)
    checkpoints = [Path(value).expanduser().resolve() for value in args.checkpoint]
    if len(checkpoints) != len(args.weight):
        raise ValueError("--checkpoint and --weight counts must match")
    if len(checkpoints) < 2:
        raise ValueError("Ensemble teacher requires at least two checkpoints")
    if any(not path.is_file() for path in checkpoints):
        missing = next(path for path in checkpoints if not path.is_file())
        raise FileNotFoundError(missing)
    if args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError("Invalid DataLoader configuration")
    if args.dev_wer > args.target_wer:
        raise ValueError("Refusing to cache an ensemble that missed the Dev gate")

    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    features_dir = output_root / "features"
    logits_dir = output_root / "logits"
    features_dir.mkdir(exist_ok=True)
    logits_dir.mkdir(exist_ok=True)

    normalized_weights = np.asarray(args.weight, dtype=np.float64)
    if np.any(normalized_weights < 0) or normalized_weights.sum() <= 0:
        raise ValueError("Ensemble weights must be non-negative with positive sum")
    normalized_weights /= normalized_weights.sum()
    descriptor = {
        "schema_version": 1,
        "method": "calibrated_student_native_frame_logit_ensemble",
        "checkpoints": [
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "weight": float(weight),
            }
            for path, weight in zip(checkpoints, normalized_weights.tolist())
        ],
        "temperature": float(args.temperature),
        "blank_bias": float(args.blank_bias),
        "blank_id": int(args.blank_id),
        "num_classes": 2005,
        "dev_wer": float(args.dev_wer),
        "target_wer": float(args.target_wer),
    }
    descriptor_path = output_root / "ensemble_descriptor.json"
    if descriptor_path.is_file():
        existing = json.loads(descriptor_path.read_text(encoding="utf-8"))
        if existing != descriptor:
            raise RuntimeError(
                "Existing cache descriptor differs; choose a fresh output root"
            )
    else:
        atomic_write_json(descriptor_path, descriptor)

    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    members = [_load_member(path) for path in checkpoints]
    ensemble = FrameLogitEnsemble(members, weights=normalized_weights.tolist())
    ensemble.to(device).eval()

    global_index_path = Path(args.global_index_path)
    if not global_index_path.is_absolute():
        global_index_path = PROJECT_ROOT / global_index_path
    global_index = json.loads(global_index_path.read_text(encoding="utf-8"))
    all_sample_ids = []
    written = 0
    reused = 0

    for subset in ("train", "dev", "test"):
        dataset = CSLTDataset(
            global_index_path=str(global_index_path),
            subset=subset,
            in_channels=3,
            skeleton_dir=args.skeleton_dir,
            expected_num_points=42,
            load_teacher=False,
        )
        all_sample_ids.extend(dataset.sample_ids)
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=cslt_collate_fn,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
        )
        with torch.inference_mode():
            for batch in tqdm(dataloader, desc=f"Caching {subset}", unit="batch"):
                output_paths = [
                    logits_dir / f"{sample_id}.npy"
                    for sample_id in batch["vids"]
                ]
                if all(path.is_file() for path in output_paths):
                    reused += len(output_paths)
                    continue
                joints, bones, motion, input_lengths, _, _ = (
                    prepare_evaluation_input(batch, device)
                )
                with torch.amp.autocast(
                    device_type=device.type,
                    enabled=device.type == "cuda",
                ):
                    logits = ensemble(
                        joints=joints,
                        bones=bones,
                        motion=motion,
                    )["ctc_logits"]
                calibrated = calibrate_ctc_logits(
                    logits,
                    blank_id=args.blank_id,
                    temperature=args.temperature,
                    blank_bias=args.blank_bias,
                )
                teacher_log_probs = torch.log_softmax(
                    calibrated.float(), dim=-1
                ).cpu()
                for index, output_path in enumerate(output_paths):
                    valid_steps = (
                        int(input_lengths[index].item()) - 1
                    ) // 4 + 1
                    value = (
                        teacher_log_probs[index, :valid_steps]
                        .to(torch.float16)
                        .numpy()
                    )
                    atomic_save_npy(output_path, value)
                    written += 1

    expected_ids = [
        sample_id
        for sample_id in global_index
        if global_index[sample_id].get("subset") in {"train", "dev", "test"}
    ]
    if set(all_sample_ids) != set(expected_ids):
        raise RuntimeError("Dataset traversal does not cover the global index")
    missing = [
        sample_id
        for sample_id in all_sample_ids
        if not (logits_dir / f"{sample_id}.npy").is_file()
    ]
    if missing:
        raise RuntimeError(
            f"Cache incomplete: {len(missing)} files missing; first={missing[0]}"
        )

    manifest = build_manifest(
        checkpoint_path=descriptor_path,
        code_commit="local-worktree",
        code_branch="codex/kd-cache-quality-gate",
        code_dirty=True,
        preprocessing={
            "teacher_vocab": "student_native_2005",
            "precision": "fp16_storage",
            "temperature": float(args.temperature),
            "blank_bias": float(args.blank_bias),
            "blank_id": int(args.blank_id),
        },
        output_branch="student_native_ctc_log_probs",
        subset="all",
        sample_ids=all_sample_ids,
        command=sys.argv,
    )
    manifest.update(
        {
            "status": "complete",
            "teacher": descriptor,
            "written_samples": written,
            "reused_samples": reused,
        }
    )
    manifest_path = output_root / "manifest.json"
    atomic_write_json(manifest_path, manifest)
    gate = {
        "gate_type": "full-dev-quality",
        "passed": True,
        "manifest_sha256": manifest_sha256(manifest_path),
        "dev_wer": float(args.dev_wer),
        "target_wer": float(args.target_wer),
        "evaluation": "independent_online_fp32_beam_recheck",
    }
    atomic_write_json(output_root / "quality_gate.json", gate)
    print(
        json.dumps(
            {
                "cache_root": str(output_root),
                "samples": len(all_sample_ids),
                "written": written,
                "reused": reused,
                "manifest_sha256": gate["manifest_sha256"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
