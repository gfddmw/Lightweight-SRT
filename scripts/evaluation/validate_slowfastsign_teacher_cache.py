#!/usr/bin/env python
"""Run the full-dev quality gate for a SlowFastSign teacher cache."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.teacher_cache import (  # noqa: E402
    atomic_write_json,
    ctc_greedy_decode,
    ctc_prefix_beam_decode,
    edit_distance,
    is_supported_slowfastsign_preprocessing,
    manifest_sha256,
    sha256_file,
)


EXPECTED_FEATURE_DIM = 1024
EXPECTED_NUM_CLASSES = 2005
EXPECTED_BLANK_ID = 2004


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate a complete SlowFastSign dev or all-split cache on the full "
            "CSL-Daily dev set."
        )
    )
    parser.add_argument("--cache-root", required=True)
    parser.add_argument(
        "--global-index-path",
        default="data/csl_daily/vocabularies/global_index.json",
    )
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--token-top-k", type=int, default=50)
    parser.add_argument("--max-greedy-wer", type=float, default=35.0)
    parser.add_argument("--max-beam-wer", type=float, default=27.5)
    parser.add_argument("--log-every", type=int, default=50)
    return parser


def _load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _verify_recorded_file(metadata: Mapping[str, Any], label: str) -> None:
    path = Path(str(metadata.get("path", "")))
    if not path.is_file():
        raise FileNotFoundError(f"Recorded {label} is missing: {path}")
    if sha256_file(path) != metadata.get("sha256"):
        raise RuntimeError(f"Recorded {label} SHA256 does not match manifest")


def _validate_manifest(cache_root: Path, dev_ids: list[str]) -> dict[str, Any]:
    manifest = _load_json(cache_root / "manifest.json")
    if not isinstance(manifest, dict):
        raise TypeError("manifest.json must contain an object")
    cache_subset = manifest.get("subset")
    if manifest.get("status") != "complete" or cache_subset not in {"dev", "all"}:
        raise RuntimeError(
            "quality validation requires a complete cache extracted with --subset dev or --subset all"
        )
    if manifest.get("limited"):
        raise RuntimeError("a --limit smoke cache cannot pass the full-dev quality gate")
    preprocessing = manifest.get("preprocessing", {})
    if not is_supported_slowfastsign_preprocessing(preprocessing):
        raise RuntimeError(
            "quality validation requires the official CSL-Daily preprocessing contract "
            "for frames or a fully recorded MP4-derived input"
        )
    teacher = manifest.get("teacher")
    if not isinstance(teacher, dict) or teacher.get("family") != "slowfastsign":
        raise RuntimeError("manifest is not a SlowFastSign teacher cache")
    _verify_recorded_file(manifest.get("checkpoint", {}), "checkpoint")
    _verify_recorded_file(teacher.get("gloss_dict", {}), "teacher gloss dictionary")
    _verify_recorded_file(teacher.get("gloss_vocab", {}), "student gloss vocabulary")
    output = manifest.get("output", {})
    if (
        output.get("feature_dim") != EXPECTED_FEATURE_DIM
        or output.get("num_classes") != EXPECTED_NUM_CLASSES
        or output.get("blank_id") != EXPECTED_BLANK_ID
    ):
        raise RuntimeError(
            "manifest output must be [T,1024] features and [T,2005] logits with blank 2004"
        )
    cached_ids = set(manifest.get("sample_ids", []))
    missing = [sample_id for sample_id in dev_ids if sample_id not in cached_ids]
    if missing:
        raise RuntimeError(
            f"cache manifest is missing {len(missing)} dev samples; first={missing[0]}"
        )
    return manifest


def evaluate_dev_cache(
    cache_root: str | Path,
    global_index: Mapping[str, Mapping[str, Any]],
    *,
    beam_width: int = 10,
    token_top_k: int = 50,
    log_every: int = 0,
) -> dict[str, Any]:
    cache_root = Path(cache_root).resolve()
    dev_ids = sorted(
        str(sample_id)
        for sample_id, metadata in global_index.items()
        if metadata.get("subset") == "dev"
    )
    if not dev_ids:
        raise ValueError("global index contains no dev samples")
    manifest = _validate_manifest(cache_root, dev_ids)
    greedy_errors = 0
    beam_errors = 0
    reference_tokens = 0
    for position, sample_id in enumerate(dev_ids, start=1):
        feature_path = cache_root / "features" / f"{sample_id}.npy"
        logit_path = cache_root / "logits" / f"{sample_id}.npy"
        if not feature_path.is_file() or not logit_path.is_file():
            missing = feature_path if not feature_path.is_file() else logit_path
            raise FileNotFoundError(f"Missing cached teacher tensor: {missing}")
        features = np.load(feature_path, mmap_mode="r", allow_pickle=False)
        logits = np.load(logit_path, mmap_mode="r", allow_pickle=False)
        if features.ndim != 2 or features.shape[1] != EXPECTED_FEATURE_DIM:
            raise ValueError(f"{sample_id}: invalid feature shape {features.shape}")
        if logits.ndim != 2 or logits.shape[1] != EXPECTED_NUM_CLASSES:
            raise ValueError(f"{sample_id}: invalid logit shape {logits.shape}")
        if features.shape[0] <= 0 or features.shape[0] != logits.shape[0]:
            raise ValueError(
                f"{sample_id}: invalid feature/logit time lengths "
                f"{features.shape[0]} and {logits.shape[0]}"
            )
        if not np.isfinite(features).all() or not np.isfinite(logits).all():
            raise ValueError(f"{sample_id}: cached tensor contains NaN or infinity")
        reference = [int(token) for token in global_index[sample_id].get("gloss_ids", [])]
        if not reference:
            raise ValueError(f"{sample_id}: dev reference is empty")
        greedy = ctc_greedy_decode(logits, blank=EXPECTED_BLANK_ID)
        beam = ctc_prefix_beam_decode(
            np.array(logits, dtype=np.float32, copy=True),
            blank=EXPECTED_BLANK_ID,
            beam_width=beam_width,
            token_top_k=token_top_k,
        )
        greedy_errors += edit_distance(reference, greedy)
        beam_errors += edit_distance(reference, beam)
        reference_tokens += len(reference)
        if log_every and (position == 1 or position % log_every == 0 or position == len(dev_ids)):
            print(f"[{position}/{len(dev_ids)}] validated {sample_id}", flush=True)
    return {
        "sample_count": len(dev_ids),
        "reference_token_count": reference_tokens,
        "greedy_errors": greedy_errors,
        "beam_errors": beam_errors,
        "greedy_wer": 100.0 * greedy_errors / reference_tokens,
        "beam_wer": 100.0 * beam_errors / reference_tokens,
        "beam_width": int(beam_width),
        "token_top_k": int(token_top_k),
        "blank_id": EXPECTED_BLANK_ID,
        "cache_subset": manifest["subset"],
        "input_source": manifest["preprocessing"]["input"],
    }


def make_quality_gate(
    manifest_path: str | Path,
    metrics: Mapping[str, Any],
    *,
    max_greedy_wer: float,
    max_beam_wer: float,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path).resolve()
    greedy_passed = float(metrics["greedy_wer"]) <= float(max_greedy_wer)
    beam_passed = float(metrics["beam_wer"]) <= float(max_beam_wer)
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    training_eligible = manifest.get("subset") == "all"
    return {
        "gate_type": "full-dev-quality",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest_sha256(manifest_path),
        "passed": bool(greedy_passed and beam_passed),
        "cache_subset": manifest.get("subset"),
        "input_source": manifest.get("preprocessing", {}).get("input"),
        "training_eligible": training_eligible,
        "thresholds": {
            "max_greedy_wer": float(max_greedy_wer),
            "max_beam_wer": float(max_beam_wer),
        },
        "checks": {
            "greedy_wer": greedy_passed,
            "beam_wer": beam_passed,
            "complete_dev_cache": True,
            "complete_all_split_cache": training_eligible,
            "tensor_contract": True,
            "provenance_hashes": True,
        },
        "metrics": dict(metrics),
    }


def main() -> int:
    args = build_parser().parse_args()
    cache_root = Path(args.cache_root)
    if not cache_root.is_absolute():
        cache_root = PROJECT_ROOT / cache_root
    cache_root = cache_root.resolve()
    index_path = Path(args.global_index_path)
    if not index_path.is_absolute():
        index_path = PROJECT_ROOT / index_path
    global_index = _load_json(index_path.resolve())
    if not isinstance(global_index, dict):
        raise TypeError("global_index.json must contain an object keyed by sample id")
    gate_path = cache_root / "quality_gate.json"
    if gate_path.exists():
        raise FileExistsError(f"Quality gate already exists; refusing overwrite: {gate_path}")
    metrics = evaluate_dev_cache(
        cache_root,
        global_index,
        beam_width=args.beam_width,
        token_top_k=args.token_top_k,
        log_every=args.log_every,
    )
    gate = make_quality_gate(
        cache_root / "manifest.json",
        metrics,
        max_greedy_wer=args.max_greedy_wer,
        max_beam_wer=args.max_beam_wer,
    )
    atomic_write_json(gate_path, gate)
    print(json.dumps(gate, ensure_ascii=False, indent=2), flush=True)
    return 0 if gate["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
