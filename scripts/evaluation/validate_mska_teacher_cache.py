#!/usr/bin/env python
"""Run full-Dev WER and exact-time gates for one MSKA cache branch."""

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

from src.common.mska_teacher import student_output_length  # noqa: E402
from src.common.teacher_cache import (  # noqa: E402
    atomic_write_json,
    ctc_greedy_decode,
    ctc_prefix_beam_decode,
    edit_distance,
    is_supported_mska_preprocessing,
    manifest_sha256,
    sha256_file,
    validate_mska_dataset_manifest,
    validate_mska_tensor_file,
)


EXPECTED_FEATURE_DIM = 512
EXPECTED_NUM_CLASSES = 2005
EXPECTED_BLANK_ID = 2004
EXPECTED_BRANCHES = {
    "hand-left-right-posterior-mean",
    "official-fused-head-logits",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate one MSKA hand or fused cache on the complete CSL-Daily Dev split."
    )
    parser.add_argument("--cache-root", required=True, help="Path ending in hand or fused")
    parser.add_argument(
        "--global-index-path",
        default="data/csl_daily/vocabularies/global_index.json",
    )
    parser.add_argument("--student-skeleton-dir", default="processed/csl_daily/skeletons")
    parser.add_argument("--beam-width", type=int, default=5)
    parser.add_argument("--token-top-k", type=int, default=50)
    parser.add_argument("--max-greedy-wer", type=float, default=35.0)
    parser.add_argument("--max-beam-wer", type=float, default=30.0)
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


def _validate_manifest(
    cache_root: Path,
    supplied_global_index: Mapping[str, Mapping[str, Any]],
    supplied_skeleton_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = _load_json(cache_root / "manifest.json")
    if not isinstance(manifest, dict):
        raise TypeError("manifest.json must contain an object")
    if manifest.get("status") != "complete" or manifest.get("subset") not in {"dev", "all"}:
        raise RuntimeError(
            "quality validation requires a complete cache extracted with --subset dev or --subset all"
        )
    if manifest.get("limited"):
        raise RuntimeError("a --limit smoke cache cannot pass the full-dev quality gate")
    if not is_supported_mska_preprocessing(manifest.get("preprocessing")):
        raise RuntimeError("quality validation requires the supported MSKA temporal/input contract")
    teacher = manifest.get("teacher")
    if not isinstance(teacher, dict) or teacher.get("family") != "mska-slr":
        raise RuntimeError("manifest is not an MSKA-SLR teacher cache")
    if manifest.get("output_branch") not in EXPECTED_BRANCHES:
        raise RuntimeError("manifest does not identify a supported MSKA output branch")
    canonical_index, recorded_skeleton_root = validate_mska_dataset_manifest(manifest)
    if dict(supplied_global_index) != canonical_index:
        raise RuntimeError("supplied global index does not match the cache's canonical index")
    if supplied_skeleton_root.resolve() != recorded_skeleton_root.resolve():
        raise RuntimeError("supplied student skeleton root does not match the cache manifest")
    dev_ids = sorted(
        sample_id
        for sample_id, metadata in canonical_index.items()
        if metadata.get("subset") == "dev"
    )
    _verify_recorded_file(manifest.get("checkpoint", {}), "checkpoint")
    _verify_recorded_file(teacher.get("config", {}), "MSKA config")
    _verify_recorded_file(teacher.get("gloss_dict", {}), "teacher gloss dictionary")
    _verify_recorded_file(teacher.get("gloss_vocab", {}), "student gloss vocabulary")
    annotations = teacher.get("annotations")
    if not isinstance(annotations, list) or not annotations:
        raise RuntimeError("manifest has no MSKA annotation provenance")
    for index, metadata in enumerate(annotations):
        _verify_recorded_file(metadata, f"MSKA annotation {index}")
    output = manifest.get("output", {})
    if (
        output.get("feature_dim") != EXPECTED_FEATURE_DIM
        or output.get("num_classes") != EXPECTED_NUM_CLASSES
        or output.get("blank_id") != EXPECTED_BLANK_ID
    ):
        raise RuntimeError(
            "manifest output must be [T,512] features and [T,2005] logits with blank 2004"
        )
    manifest_ids = manifest.get("sample_ids", [])
    expected_ids = (
        set(canonical_index)
        if manifest.get("subset") == "all"
        else set(dev_ids)
    )
    if (
        not isinstance(manifest_ids, list)
        or len(manifest_ids) != len(set(manifest_ids))
        or set(manifest_ids) != expected_ids
    ):
        raise RuntimeError("cache manifest does not exactly cover its canonical subset")
    temporal = manifest.get("temporal_lengths")
    if not isinstance(temporal, dict):
        raise RuntimeError("manifest has no per-sample temporal_lengths")
    missing_temporal = [sample_id for sample_id in dev_ids if sample_id not in temporal]
    if missing_temporal:
        raise RuntimeError(
            f"manifest temporal lengths are missing {len(missing_temporal)} dev samples; "
            f"first={missing_temporal[0]}"
        )
    tensor_records = manifest.get("tensor_records")
    if not isinstance(tensor_records, dict):
        raise RuntimeError("manifest has no immutable tensor records")
    missing_tensor_records = [sample_id for sample_id in dev_ids if sample_id not in tensor_records]
    if missing_tensor_records:
        raise RuntimeError(
            f"manifest tensor records are missing {len(missing_tensor_records)} dev samples; "
            f"first={missing_tensor_records[0]}"
        )
    return manifest, canonical_index


def evaluate_dev_cache(
    cache_root: str | Path,
    global_index: Mapping[str, Mapping[str, Any]],
    *,
    skeleton_root: str | Path,
    beam_width: int = 5,
    token_top_k: int = 50,
    log_every: int = 0,
) -> dict[str, Any]:
    cache_root = Path(cache_root).resolve()
    skeleton_root = Path(skeleton_root).resolve()
    if not skeleton_root.is_dir():
        raise FileNotFoundError(f"student skeleton directory not found: {skeleton_root}")
    manifest, canonical_index = _validate_manifest(
        cache_root,
        global_index,
        skeleton_root,
    )
    dev_ids = sorted(
        str(sample_id)
        for sample_id, metadata in canonical_index.items()
        if metadata.get("subset") == "dev"
    )
    greedy_errors = 0
    beam_errors = 0
    reference_tokens = 0
    mismatch_count = 0
    for position, sample_id in enumerate(dev_ids, start=1):
        skeleton_path = skeleton_root / f"{sample_id}.npy"
        feature_path = cache_root / "features" / f"{sample_id}.npy"
        logit_path = cache_root / "logits" / f"{sample_id}.npy"
        for path in (skeleton_path, feature_path, logit_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing MSKA validation tensor: {path}")
        skeleton = np.load(skeleton_path, mmap_mode="r", allow_pickle=False)
        if skeleton.ndim != 3 or skeleton.shape[0] <= 0:
            raise ValueError(f"{sample_id}: invalid student skeleton shape {skeleton.shape}")
        expected_time = student_output_length(int(skeleton.shape[0]))
        records = manifest["tensor_records"][sample_id]
        try:
            features = validate_mska_tensor_file(
                feature_path,
                records.get("features", {}),
                expected_shape=(expected_time, EXPECTED_FEATURE_DIM),
                label=f"features/{sample_id}.npy",
            )
            logits = validate_mska_tensor_file(
                logit_path,
                records.get("logits", {}),
                expected_shape=(expected_time, EXPECTED_NUM_CLASSES),
                label=f"logits/{sample_id}.npy",
            )
        except RuntimeError as error:
            if "shape mismatch" in str(error):
                mismatch_count += 1
                raise ValueError(f"{sample_id}: time length/shape mismatch: {error}") from error
            raise
        record = manifest["temporal_lengths"][sample_id]
        recorded_values = (
            int(record.get("raw_frames", -1)),
            int(record.get("student_output_steps", -1)),
            int(record.get("teacher_output_steps", -1)),
        )
        actual_values = (int(skeleton.shape[0]), expected_time, int(logits.shape[0]))
        if recorded_values != actual_values:
            mismatch_count += 1
            raise ValueError(
                f"{sample_id}: recorded/student/teacher time length mismatch: "
                f"recorded={recorded_values}, actual={actual_values}"
            )
        reference = [int(token) for token in canonical_index[sample_id].get("gloss_ids", [])]
        if not reference:
            raise ValueError(f"{sample_id}: Dev reference is empty")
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
        if log_every and (
            position == 1 or position % log_every == 0 or position == len(dev_ids)
        ):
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
        "beam_search": "dependency-free prefix beam with per-frame token pruning",
        "beam_wer_is_approximate": int(token_top_k) < EXPECTED_NUM_CLASSES,
        "blank_id": EXPECTED_BLANK_ID,
        "cache_subset": manifest["subset"],
        "output_branch": manifest["output_branch"],
        "input_source": manifest["preprocessing"]["input"],
        "exact_time_alignment": mismatch_count == 0,
        "time_alignment_mismatches": mismatch_count,
    }


def make_quality_gate(
    manifest_path: str | Path,
    metrics: Mapping[str, Any],
    *,
    max_greedy_wer: float,
    max_beam_wer: float,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path).resolve()
    manifest = _load_json(manifest_path)
    greedy_passed = float(metrics["greedy_wer"]) <= float(max_greedy_wer)
    beam_passed = float(metrics["beam_wer"]) <= float(max_beam_wer)
    time_passed = bool(metrics.get("exact_time_alignment")) and int(
        metrics.get("time_alignment_mismatches", -1)
    ) == 0
    complete_all = manifest.get("subset") == "all"
    passed = bool(greedy_passed and beam_passed and time_passed)
    return {
        "gate_type": "full-dev-quality",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest_sha256(manifest_path),
        "passed": passed,
        "cache_subset": manifest.get("subset"),
        "output_branch": manifest.get("output_branch"),
        "input_source": manifest.get("preprocessing", {}).get("input"),
        "training_eligible": bool(passed and complete_all),
        "thresholds": {
            "max_greedy_wer": float(max_greedy_wer),
            "max_beam_wer": float(max_beam_wer),
        },
        "checks": {
            "greedy_wer": greedy_passed,
            "beam_wer": beam_passed,
            "exact_time_alignment": time_passed,
            "complete_dev_cache": True,
            "complete_all_split_cache": complete_all,
            "canonical_global_index": True,
            "tensor_contract": True,
            "tensor_hashes": True,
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
    skeleton_root = Path(args.student_skeleton_dir)
    if not skeleton_root.is_absolute():
        skeleton_root = PROJECT_ROOT / skeleton_root
    global_index = _load_json(index_path.resolve())
    if not isinstance(global_index, dict):
        raise TypeError("global_index.json must contain an object keyed by sample id")
    gate_path = cache_root / "quality_gate.json"
    if gate_path.exists():
        raise FileExistsError(f"Quality gate already exists; refusing overwrite: {gate_path}")
    metrics = evaluate_dev_cache(
        cache_root,
        global_index,
        skeleton_root=skeleton_root.resolve(),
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
