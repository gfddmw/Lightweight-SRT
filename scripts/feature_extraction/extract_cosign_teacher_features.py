#!/usr/bin/env python
"""Export a fresh CoSign holistic77 teacher cache for CSL-Daily KD."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.common.teacher_cache import (
    atomic_save_npy,
    atomic_write_json,
    build_manifest,
    create_fresh_cache,
    git_provenance,
    sha256_file,
)
from src.teacher_model.cosign_teacher import (
    DEFAULT_BLANK_ID,
    DEFAULT_NUM_CLASSES,
    build_cosign_from_checkpoint,
)


COSIGN_SOURCE_COMMIT = "b74d810e78db21bec6840dd7ce6a4021c2b49911"
COSIGN_SOURCE_ROOT = PROJECT_ROOT / "src" / "teacher_model" / "CoSign"
OUTPUT_BRANCH = "contextual_encoder"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export CoSign holistic77 features/logits into a new immutable cache"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-root", required=True, help="Must not already exist")
    parser.add_argument("--subset", choices=("train", "dev", "test", "all"), required=True)
    parser.add_argument(
        "--global-index",
        default="data/csl_daily/vocabularies/global_index.json",
    )
    parser.add_argument(
        "--gloss-vocab",
        default="data/csl_daily/vocabularies/gloss_vocab.json",
    )
    parser.add_argument(
        "--skeleton-dir",
        default="processed/csl_daily/skeletons77",
    )
    parser.add_argument(
        "--hand42-skeleton-dir",
        default="processed/csl_daily/skeletons",
        help="Use an empty string to disable the higher-quality hand overlay",
    )
    parser.add_argument("--teacher-num-classes", type=int, default=DEFAULT_NUM_CLASSES)
    parser.add_argument("--teacher-blank-id", type=int, default=DEFAULT_BLANK_ID)
    parser.add_argument("--teacher-feature-dim", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp16", action="store_true")
    return parser


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


def _resolve_project_path(path: str | Path) -> Path:
    path = Path(path)
    return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def _source_commit(source_root: Path) -> str:
    if not source_root.is_dir():
        raise FileNotFoundError(f"Bundled CoSign source is missing: {source_root}")
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source_root, text=True
    ).strip()


def enrich_cosign_manifest(
    manifest: dict[str, Any],
    *,
    gloss_vocab_path: str | Path,
    feature_dim: int,
    num_classes: int,
    blank_id: int,
) -> dict[str, Any]:
    """Attach the immutable CoSign/KD contract to a generic cache manifest."""
    gloss_vocab_path = Path(gloss_vocab_path).resolve()
    if not gloss_vocab_path.is_file():
        raise FileNotFoundError(f"Gloss vocabulary not found: {gloss_vocab_path}")
    enriched = copy.deepcopy(manifest)
    enriched["teacher"] = {
        "family": "CoSign",
        "variant": "CoSign-2s-holistic77",
        "source_root": str(COSIGN_SOURCE_ROOT.resolve()),
        "source_commit": COSIGN_SOURCE_COMMIT,
        "num_classes": int(num_classes),
        "blank_id": int(blank_id),
        "feature_dim": int(feature_dim),
        "gloss_vocab": {
            "path": str(gloss_vocab_path),
            "sha256": sha256_file(gloss_vocab_path),
        },
    }
    enriched["preprocessing"].update(
        {
            "input_layout": "holistic77",
            "input_channels": ["x", "y"],
            "model_channels": ["x", "y", "forward_dx", "forward_dy", "backward_dx", "backward_dy"],
            "part_order": ["body9", "left_hand21", "right_hand21", "face20", "mouth6"],
            "part_splits": [9, 30, 51, 71, 77],
            "normalization": "part-relative; body anchored at initial shoulder midpoint",
            "boundary_padding": "checkpoint-configured replicate padding",
            "hand42_overlay": True,
        }
    )
    return enriched


def validate_cosign_arrays(
    features: np.ndarray,
    logits: np.ndarray,
    *,
    feature_dim: int,
    num_classes: int,
) -> None:
    if features.ndim != 2 or features.shape[1] != int(feature_dim):
        raise ValueError(f"Invalid CoSign features shape: {features.shape}")
    if logits.ndim != 2 or logits.shape[1] != int(num_classes):
        raise ValueError(f"Invalid CoSign logits shape: {logits.shape}")
    if features.shape[0] != logits.shape[0]:
        raise ValueError(
            f"CoSign feature/logit lengths differ: {features.shape[0]} != {logits.shape[0]}"
        )
    if not np.isfinite(features).all() or not np.isfinite(logits).all():
        raise ValueError("CoSign cache arrays must be finite")


def tensors_to_cache_results(
    output: dict[str, torch.Tensor],
    sample_ids: Sequence[str],
    input_lengths: Sequence[int] | torch.Tensor,
) -> dict[str, dict[str, Any]]:
    lengths = output["lengths"].detach().cpu().tolist()
    inputs = (
        input_lengths.detach().cpu().tolist()
        if isinstance(input_lengths, torch.Tensor)
        else list(input_lengths)
    )
    if len(sample_ids) != len(lengths) or len(sample_ids) != len(inputs):
        raise ValueError("CoSign output batch metadata lengths do not match")
    features = output["features"].detach().float().cpu().numpy()
    logits = output["logits"].detach().float().cpu().numpy()
    results: dict[str, dict[str, Any]] = {}
    for batch_index, (sample_id, valid_length, input_length) in enumerate(
        zip(sample_ids, lengths, inputs)
    ):
        valid_length = int(valid_length)
        results[str(sample_id)] = {
            "features": np.ascontiguousarray(features[batch_index, :valid_length]),
            "logits": np.ascontiguousarray(logits[batch_index, :valid_length]),
            "input_length": int(input_length),
            "teacher_length": valid_length,
        }
    return results


def _selected_subsets(subset: str) -> tuple[str, ...]:
    return ("train", "dev", "test") if subset == "all" else (subset,)


def _build_datasets(args: argparse.Namespace) -> list[CSLTDataset]:
    datasets = []
    remaining = args.limit
    for subset in _selected_subsets(args.subset):
        dataset = CSLTDataset(
            global_index_path=args.global_index,
            subset=subset,
            in_channels=3,
            skeleton_dir=args.skeleton_dir,
            hand42_skeleton_dir=args.hand42_skeleton_dir or None,
            expected_num_points=77,
            load_teacher=False,
            teacher_num_classes=args.teacher_num_classes,
        )
        if remaining is not None:
            keep = max(0, min(len(dataset), remaining))
            dataset.sample_ids = dataset.sample_ids[:keep]
            remaining -= keep
        datasets.append(dataset)
        if remaining == 0:
            break
    return datasets


def main() -> int:
    args = parse_args()
    checkpoint = _resolve_project_path(args.checkpoint)
    gloss_vocab = _resolve_project_path(args.gloss_vocab)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"CoSign checkpoint not found: {checkpoint}")
    if args.teacher_blank_id != args.teacher_num_classes - 1:
        raise ValueError("Native CoSign cache requires blank_id == num_classes - 1")
    source_commit = _source_commit(COSIGN_SOURCE_ROOT)
    if source_commit != COSIGN_SOURCE_COMMIT:
        raise RuntimeError(
            f"Bundled CoSign source commit changed: {source_commit}; expected {COSIGN_SOURCE_COMMIT}"
        )

    datasets = _build_datasets(args)
    sample_ids = [sample_id for dataset in datasets for sample_id in dataset.sample_ids]
    if not sample_ids:
        raise RuntimeError("No samples selected for CoSign cache extraction")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    model, checkpoint_metadata = build_cosign_from_checkpoint(checkpoint, map_location="cpu")
    if model.num_classes != args.teacher_num_classes:
        raise RuntimeError(
            f"Checkpoint classes={model.num_classes}, requested={args.teacher_num_classes}"
        )
    if model.hidden_size != args.teacher_feature_dim:
        raise RuntimeError(
            f"Checkpoint feature dim={model.hidden_size}, requested={args.teacher_feature_dim}"
        )
    model.to(device).eval()

    layout = create_fresh_cache(args.output_root)
    provenance = git_provenance(PROJECT_ROOT)
    manifest = build_manifest(
        checkpoint_path=checkpoint,
        code_commit=provenance["commit"],
        code_branch=provenance["branch"],
        code_dirty=provenance["dirty"],
        preprocessing={"compute_precision": "fp16" if args.fp16 else "fp32"},
        output_branch=OUTPUT_BRANCH,
        subset=args.subset,
        sample_ids=sample_ids,
        command=sys.argv,
    )
    manifest = enrich_cosign_manifest(
        manifest,
        gloss_vocab_path=gloss_vocab,
        feature_dim=model.hidden_size,
        num_classes=model.num_classes,
        blank_id=args.teacher_blank_id,
    )
    manifest["teacher"]["checkpoint_metadata"] = checkpoint_metadata
    manifest["preprocessing"]["hand42_overlay"] = bool(args.hand42_skeleton_dir)
    manifest["paths"] = {
        "features": "features",
        "logits": "logits",
        "global_index": str(_resolve_project_path(args.global_index)),
        "skeletons": str(_resolve_project_path(args.skeleton_dir)),
        "hand42_skeletons": (
            str(_resolve_project_path(args.hand42_skeleton_dir))
            if args.hand42_skeleton_dir
            else None
        ),
    }
    atomic_write_json(layout["root"] / "manifest.json", manifest)

    samples: dict[str, dict[str, Any]] = {}
    completed = 0
    amp_enabled = bool(args.fp16 and device.type == "cuda")
    with torch.inference_mode():
        for dataset in datasets:
            loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                collate_fn=cslt_collate_fn,
                pin_memory=device.type == "cuda",
            )
            for batch in loader:
                joints = batch["joints"].to(device, non_blocking=True)
                input_lengths = batch["input_lengths"].to(device, non_blocking=True)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=amp_enabled,
                ):
                    output = model(joints, input_lengths)
                results = tensors_to_cache_results(
                    output, batch["vids"], batch["input_lengths"]
                )
                for sample_id, result in results.items():
                    features = result.pop("features")
                    logits = result.pop("logits")
                    validate_cosign_arrays(
                        features,
                        logits,
                        feature_dim=model.hidden_size,
                        num_classes=model.num_classes,
                    )
                    atomic_save_npy(layout["features"] / f"{sample_id}.npy", features)
                    atomic_save_npy(layout["logits"] / f"{sample_id}.npy", logits)
                    samples[sample_id] = {
                        **result,
                        "feature_shape": list(features.shape),
                        "logit_shape": list(logits.shape),
                    }
                    completed += 1
                    print(
                        f"[{completed}/{len(sample_ids)}] {sample_id}: "
                        f"input={result['input_length']} teacher={result['teacher_length']}",
                        flush=True,
                    )

    manifest["status"] = "complete"
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["samples"] = samples
    atomic_write_json(layout["root"] / "manifest.json", manifest)
    print(f"CoSign cache complete: {layout['root']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
