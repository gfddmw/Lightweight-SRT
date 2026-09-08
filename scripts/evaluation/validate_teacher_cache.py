#!/usr/bin/env python
"""Validate CorrNet cache fidelity first, then score complete dev quality."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.corrnet_teacher import load_annotations, select_sample_ids
from src.common.teacher_cache import (
    atomic_write_json,
    compare_logits,
    corpus_wer,
    ctc_greedy_decode,
    ctc_prefix_beam_decode,
    manifest_sha256,
    sha256_file,
)


DEFAULT_CORRNET_GLOSS_DICT = (
    PROJECT_ROOT
    / "src"
    / "teacher_model"
    / "CorrNet"
    / "preprocess"
    / "CSL-Daily"
    / "gloss_dict.npy"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate a fresh CorrNet cache")
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--mode", choices=("pilot", "full-dev"), required=True)
    parser.add_argument(
        "--teacher-arch",
        choices=("corrnet", "corrnet_plus"),
        default="corrnet",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--pilot-count", type=int, default=30)
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--beam-token-top-k", type=int, default=50)
    parser.add_argument("--max-greedy-wer", type=float, default=45.0)
    parser.add_argument("--max-beam-wer", type=float, default=45.0)
    parser.add_argument(
        "--gloss-dict",
        default=None,
        help="Defaults to the cache-pinned CorrNet+ dictionary or legacy CorrNet dictionary",
    )
    return parser


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


def runner_class_for_arch(teacher_arch: str):
    if teacher_arch == "corrnet":
        from src.common.corrnet_teacher import CorrNetRunner

        return CorrNetRunner
    if teacher_arch == "corrnet_plus":
        from src.common.corrnet_plus_teacher import CorrNetPlusRunner

        return CorrNetPlusRunner
    raise ValueError(f"Unsupported teacher architecture: {teacher_arch!r}")


def resolve_inference_precision(*, teacher_arch: str, manifest: dict) -> str | None:
    if teacher_arch != "corrnet_plus":
        return None
    return manifest.get("preprocessing", {}).get("compute_precision", "fp16")


def resolve_gloss_dict_path(
    *,
    teacher_arch: str,
    explicit_path: str | Path | None,
    manifest: dict,
) -> Path:
    if explicit_path is not None:
        path = Path(explicit_path).resolve()
    elif teacher_arch == "corrnet_plus":
        try:
            path = Path(manifest["teacher"]["gloss_dict"]["path"]).resolve()
        except (KeyError, TypeError) as error:
            raise RuntimeError(
                "CorrNet+ validation requires a manifest-pinned gloss dictionary"
            ) from error
    else:
        path = DEFAULT_CORRNET_GLOSS_DICT.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Teacher gloss dictionary not found: {path}")
    return path


def load_manifest(cache_root: Path) -> tuple[Path, dict]:
    manifest_path = cache_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Cache manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Cache is not complete: status={manifest.get('status')!r}")
    checkpoint = Path(manifest["checkpoint"]["path"])
    actual_sha = sha256_file(checkpoint)
    if actual_sha != manifest["checkpoint"]["sha256"]:
        raise RuntimeError("Teacher checkpoint SHA256 no longer matches the cache manifest")
    teacher_metadata = manifest.get("teacher")
    if isinstance(teacher_metadata, dict) and "gloss_dict" in teacher_metadata:
        gloss_metadata = teacher_metadata["gloss_dict"]
        gloss_path = Path(gloss_metadata["path"])
        if not gloss_path.is_file():
            raise FileNotFoundError(
                f"Teacher gloss dictionary recorded by cache is missing: {gloss_path}"
            )
        if sha256_file(gloss_path) != gloss_metadata["sha256"]:
            raise RuntimeError("Teacher gloss dictionary SHA256 does not match cache manifest")
    return manifest_path, manifest


def load_reference_ids(annotation: dict, gloss_dict: dict) -> list[int]:
    tokens = annotation["gloss"].split()
    missing = [token for token in tokens if token not in gloss_dict]
    if missing:
        raise KeyError(f"Reference glosses absent from CorrNet dictionary: {missing[:5]}")
    return [int(gloss_dict[token][0]) for token in tokens]


def validate_pilot(args: argparse.Namespace, cache_root: Path, manifest: dict) -> dict:
    sample_ids = manifest["sample_ids"]
    if len(sample_ids) != args.pilot_count:
        raise RuntimeError(
            f"Pilot must contain exactly {args.pilot_count} samples, found {len(sample_ids)}"
    )
    video_dir = Path(manifest["paths"]["videos"])
    runner_class = runner_class_for_arch(args.teacher_arch)
    runner_kwargs = dict(
        project_root=PROJECT_ROOT,
        checkpoint_path=manifest["checkpoint"]["path"],
        device=args.device,
    )
    if args.teacher_arch == "corrnet_plus":
        runner_kwargs["gloss_dict_path"] = resolve_gloss_dict_path(
            teacher_arch=args.teacher_arch,
            explicit_path=args.gloss_dict,
            manifest=manifest,
        )
        runner_kwargs["precision"] = resolve_inference_precision(
            teacher_arch=args.teacher_arch,
            manifest=manifest,
        )
    runner = runner_class(**runner_kwargs)
    comparisons = {}
    all_passed = True
    for index, sample_id in enumerate(sample_ids, start=1):
        online = runner.infer_video(video_dir / f"{sample_id}.mp4")["logits"]
        cached = np.load(cache_root / "logits" / f"{sample_id}.npy", allow_pickle=False)
        comparison = compare_logits(online, cached, atol=args.atol, rtol=args.rtol)
        comparisons[sample_id] = comparison
        all_passed = all_passed and comparison["passed"]
        print(
            f"[{index}/{len(sample_ids)}] {sample_id}: pass={comparison['passed']} "
            f"max_abs={comparison['max_abs_diff']:.8g}",
            flush=True,
        )
    return {
        "gate_type": "pilot-online-cache",
        "passed": all_passed,
        "sample_count": len(sample_ids),
        "atol": args.atol,
        "rtol": args.rtol,
        "max_abs_diff": max(value["max_abs_diff"] for value in comparisons.values()),
        "comparisons": comparisons,
    }


def validate_full_dev(args: argparse.Namespace, cache_root: Path, manifest: dict) -> dict:
    annotations = load_annotations(manifest["paths"]["annotations"])
    dev_ids = select_sample_ids(annotations, "dev")
    cached_ids = set(manifest["sample_ids"])
    missing = [sample_id for sample_id in dev_ids if sample_id not in cached_ids]
    if missing:
        raise RuntimeError(
            f"Cache does not contain complete dev: missing {len(missing)}, first={missing[0]}"
        )
    gloss_dict_path = resolve_gloss_dict_path(
        teacher_arch=args.teacher_arch,
        explicit_path=args.gloss_dict,
        manifest=manifest,
    )
    gloss_dict = np.load(gloss_dict_path, allow_pickle=True).item()
    references: list[list[int]] = []
    greedy_hypotheses: list[list[int]] = []
    beam_hypotheses: list[list[int]] = []
    for index, sample_id in enumerate(dev_ids, start=1):
        logits_path = cache_root / "logits" / f"{sample_id}.npy"
        if not logits_path.is_file():
            raise FileNotFoundError(f"Missing cached logits: {logits_path}")
        logits = np.load(logits_path, allow_pickle=False)
        if logits.ndim != 2 or logits.shape[1] != 2001 or not np.isfinite(logits).all():
            raise RuntimeError(f"Invalid cached logits for {sample_id}: shape={logits.shape}")
        references.append(load_reference_ids(annotations[sample_id], gloss_dict))
        greedy_hypotheses.append(ctc_greedy_decode(logits, blank=0))
        beam_hypotheses.append(
            ctc_prefix_beam_decode(
                logits,
                blank=0,
                beam_width=args.beam_width,
                token_top_k=args.beam_token_top_k,
            )
        )
        if index % 25 == 0 or index == len(dev_ids):
            print(f"Decoded dev [{index}/{len(dev_ids)}]", flush=True)
    greedy_wer = corpus_wer(references, greedy_hypotheses)
    beam_wer = corpus_wer(references, beam_hypotheses)
    passed = greedy_wer <= args.max_greedy_wer and beam_wer <= args.max_beam_wer
    return {
        "gate_type": "full-dev-quality",
        "passed": passed,
        "sample_count": len(dev_ids),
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


def main() -> int:
    args = parse_args()
    cache_root = Path(args.cache_root).resolve()
    gate_path = cache_root / "quality_gate.json"
    if gate_path.exists():
        raise FileExistsError(f"Quality gate already exists; refusing overwrite: {gate_path}")
    manifest_path, manifest = load_manifest(cache_root)
    if args.mode == "pilot":
        result = validate_pilot(args, cache_root, manifest)
    else:
        result = validate_full_dev(args, cache_root, manifest)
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
        raise SystemExit("Teacher cache quality gate FAILED")
    print("Teacher cache quality gate PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
