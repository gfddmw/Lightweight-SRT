#!/usr/bin/env python
"""Validate online/cache fidelity and full-dev quality for a CoSign cache."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.common.teacher_cache import (
    atomic_write_json,
    compare_logits,
    corpus_wer,
    ctc_greedy_decode,
    ctc_prefix_beam_decode,
    manifest_sha256,
    sha256_file,
)
from src.teacher_model.cosign_teacher import build_cosign_from_checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate a fresh CoSign teacher cache")
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--mode", choices=("pilot", "full-dev"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--pilot-count", type=int, default=30)
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--beam-token-top-k", type=int, default=50)
    parser.add_argument("--max-greedy-wer", type=float, default=45.0)
    parser.add_argument("--max-beam-wer", type=float, default=45.0)
    return parser


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


def load_manifest(cache_root: Path) -> tuple[Path, dict[str, Any]]:
    manifest_path = cache_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"CoSign cache manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Cache is not complete: status={manifest.get('status')!r}")
    teacher = manifest.get("teacher", {})
    if teacher.get("family") != "CoSign":
        raise RuntimeError(f"Expected a CoSign cache, found {teacher.get('family')!r}")
    checkpoint = Path(manifest["checkpoint"]["path"])
    if not checkpoint.is_file() or sha256_file(checkpoint) != manifest["checkpoint"]["sha256"]:
        raise RuntimeError("CoSign checkpoint is missing or no longer matches the manifest")
    vocabulary = teacher.get("gloss_vocab", {})
    vocabulary_path = Path(vocabulary.get("path", ""))
    if not vocabulary_path.is_file() or sha256_file(vocabulary_path) != vocabulary.get("sha256"):
        raise RuntimeError("CoSign gloss vocabulary is missing or no longer matches the manifest")
    if int(teacher["blank_id"]) != int(teacher["num_classes"]) - 1:
        raise RuntimeError("Invalid native CoSign blank/class contract in manifest")
    return manifest_path, manifest


def load_native_reference(metadata: dict[str, Any], *, blank_id: int) -> list[int]:
    reference = [int(token) for token in metadata["gloss_ids"]]
    if blank_id in reference:
        raise ValueError("Native CSL-Daily reference contains the CoSign CTC blank ID")
    if any(token < 0 or token >= blank_id for token in reference):
        raise ValueError("Native CSL-Daily reference contains an out-of-range gloss ID")
    return reference


def _load_global_index(manifest: dict[str, Any]) -> dict[str, Any]:
    path = Path(manifest["paths"]["global_index"])
    if not path.is_file():
        raise FileNotFoundError(f"Global index recorded by cache is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_full_dev(
    args: argparse.Namespace,
    cache_root: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    global_index = _load_global_index(manifest)
    dev_ids = [
        sample_id
        for sample_id, metadata in global_index.items()
        if metadata.get("subset") == "dev"
    ]
    cached_ids = set(manifest["sample_ids"])
    missing = [sample_id for sample_id in dev_ids if sample_id not in cached_ids]
    if missing:
        raise RuntimeError(
            f"CoSign cache does not contain complete dev: missing {len(missing)}, first={missing[0]}"
        )
    teacher = manifest["teacher"]
    num_classes = int(teacher["num_classes"])
    blank_id = int(teacher["blank_id"])
    references: list[list[int]] = []
    greedy_hypotheses: list[list[int]] = []
    beam_hypotheses: list[list[int]] = []
    for index, sample_id in enumerate(dev_ids, start=1):
        logits_path = cache_root / "logits" / f"{sample_id}.npy"
        if not logits_path.is_file():
            raise FileNotFoundError(f"Missing cached CoSign logits: {logits_path}")
        logits = np.load(logits_path, allow_pickle=False)
        if (
            logits.ndim != 2
            or logits.shape[1] != num_classes
            or not np.isfinite(logits).all()
        ):
            raise RuntimeError(f"Invalid cached CoSign logits for {sample_id}: {logits.shape}")
        references.append(load_native_reference(global_index[sample_id], blank_id=blank_id))
        greedy_hypotheses.append(ctc_greedy_decode(logits, blank=blank_id))
        beam_hypotheses.append(
            ctc_prefix_beam_decode(
                logits,
                blank=blank_id,
                beam_width=args.beam_width,
                token_top_k=args.beam_token_top_k,
            )
        )
        if index % 25 == 0 or index == len(dev_ids):
            print(f"Decoded CoSign dev [{index}/{len(dev_ids)}]", flush=True)
    greedy_wer = corpus_wer(references, greedy_hypotheses)
    beam_wer = corpus_wer(references, beam_hypotheses)
    return {
        "gate_type": "full-dev-quality",
        "passed": bool(
            greedy_wer <= args.max_greedy_wer and beam_wer <= args.max_beam_wer
        ),
        "teacher_family": "CoSign",
        "sample_count": len(dev_ids),
        "num_classes": num_classes,
        "blank_id": blank_id,
        "greedy_wer": greedy_wer,
        "beam_wer": beam_wer,
        "thresholds": {
            "max_greedy_wer": args.max_greedy_wer,
            "max_beam_wer": args.max_beam_wer,
        },
        "beam": {
            "width": args.beam_width,
            "token_top_k": args.beam_token_top_k,
            "language_model": None,
        },
    }


def _dataset_for_manifest_subset(manifest: dict[str, Any], subset: str) -> CSLTDataset:
    paths = manifest["paths"]
    return CSLTDataset(
        global_index_path=paths["global_index"],
        subset=subset,
        in_channels=3,
        skeleton_dir=paths["skeletons"],
        hand42_skeleton_dir=paths.get("hand42_skeletons"),
        expected_num_points=77,
        load_teacher=False,
        teacher_num_classes=int(manifest["teacher"]["num_classes"]),
    )


def validate_pilot(
    args: argparse.Namespace,
    cache_root: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    sample_ids = list(manifest["sample_ids"])
    if len(sample_ids) != args.pilot_count:
        raise RuntimeError(
            f"Pilot must contain exactly {args.pilot_count} samples, found {len(sample_ids)}"
        )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    model, _ = build_cosign_from_checkpoint(
        manifest["checkpoint"]["path"], map_location="cpu"
    )
    model.to(device).eval()
    global_index = _load_global_index(manifest)
    datasets: dict[str, CSLTDataset] = {}
    positions: dict[str, dict[str, int]] = {}
    comparisons: dict[str, Any] = {}
    amp_enabled = (
        manifest.get("preprocessing", {}).get("compute_precision") == "fp16"
        and device.type == "cuda"
    )
    with torch.inference_mode():
        for index, sample_id in enumerate(sample_ids, start=1):
            subset = global_index[sample_id]["subset"]
            if subset not in datasets:
                datasets[subset] = _dataset_for_manifest_subset(manifest, subset)
                positions[subset] = {
                    value: position
                    for position, value in enumerate(datasets[subset].sample_ids)
                }
            sample = datasets[subset]._load_sample(positions[subset][sample_id])
            batch = cslt_collate_fn([sample])
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                output = model(
                    batch["joints"].to(device),
                    batch["input_lengths"].to(device),
                )
            valid_length = int(output["lengths"][0])
            online = output["logits"][0, :valid_length].float().cpu().numpy()
            cached = np.load(
                cache_root / "logits" / f"{sample_id}.npy", allow_pickle=False
            )
            comparison = compare_logits(online, cached, atol=args.atol, rtol=args.rtol)
            comparisons[sample_id] = comparison
            print(
                f"[{index}/{len(sample_ids)}] {sample_id}: "
                f"pass={comparison['passed']} max_abs={comparison['max_abs_diff']:.8g}",
                flush=True,
            )
    passed = all(value["passed"] for value in comparisons.values())
    return {
        "gate_type": "pilot-online-cache",
        "passed": passed,
        "teacher_family": "CoSign",
        "sample_count": len(sample_ids),
        "atol": args.atol,
        "rtol": args.rtol,
        "max_abs_diff": max(value["max_abs_diff"] for value in comparisons.values()),
        "comparisons": comparisons,
    }


def main() -> int:
    args = parse_args()
    cache_root = Path(args.cache_root).resolve()
    gate_path = cache_root / "quality_gate.json"
    if gate_path.exists():
        raise FileExistsError(f"Quality gate already exists; refusing overwrite: {gate_path}")
    manifest_path, manifest = load_manifest(cache_root)
    result = (
        validate_pilot(args, cache_root, manifest)
        if args.mode == "pilot"
        else validate_full_dev(args, cache_root, manifest)
    )
    result.update(
        {
            "validated_at_utc": datetime.now(timezone.utc).isoformat(),
            "cache_root": str(cache_root),
            "manifest_sha256": manifest_sha256(manifest_path),
            "checkpoint_sha256": manifest["checkpoint"]["sha256"],
            "code": manifest["code"],
        }
    )
    atomic_write_json(gate_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit("CoSign teacher cache quality gate FAILED")
    print("CoSign teacher cache quality gate PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
