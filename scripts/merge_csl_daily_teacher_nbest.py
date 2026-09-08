#!/usr/bin/env python
"""Compose independent teacher N-best caches with per-sample quality weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.teacher_cache import atomic_write_json, manifest_sha256
from src.student_model.distillation.sequence_nbest_kd import (
    NBEST_CACHE_SCHEMA_VERSION,
    SequenceNBestCache,
    combine_teacher_nbest_records,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge filtered N-best caches without averaging frame logits"
    )
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Named teacher N-best cache; repeat for each teacher",
    )
    parser.add_argument("--output-root", required=True)
    return parser


def parse_source_specs(specs: Sequence[str]) -> dict[str, Path]:
    sources: dict[str, Path] = {}
    for spec in specs:
        name, separator, raw_path = str(spec).partition("=")
        name = name.strip()
        raw_path = raw_path.strip()
        if not separator or not name or not raw_path:
            raise ValueError("Each --source must use NAME=PATH")
        if name in sources:
            raise ValueError(f"Duplicate teacher name: {name}")
        sources[name] = Path(raw_path).resolve()
    if len(sources) < 2:
        raise ValueError("At least two teacher caches are required")
    return sources


def _load_manifest(root: Path) -> dict:
    path = root / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"N-best cache manifest not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("schema_version") != NBEST_CACHE_SCHEMA_VERSION:
        raise RuntimeError(f"Unsupported N-best cache schema: {root}")
    if manifest.get("status") != "complete":
        raise RuntimeError(f"N-best cache is not complete: {root}")
    return manifest


def merge_cache_roots(
    sources: Mapping[str, str | Path],
    output_root: str | Path,
) -> dict:
    if len(sources) < 2:
        raise ValueError("At least two teacher caches are required")
    resolved_sources = {
        str(name): Path(path).resolve() for name, path in sources.items()
    }
    manifests = {
        name: _load_manifest(root) for name, root in resolved_sources.items()
    }
    first_manifest = next(iter(manifests.values()))
    sample_ids = list(first_manifest.get("sample_ids", []))
    if not sample_ids:
        raise RuntimeError("Source N-best caches contain no samples")
    first_config = first_manifest.get("build_config", {})
    student_vocab_hash = first_config.get("student_vocab_sha256")
    student_blank_id = first_config.get("student_blank_id")
    for name, manifest in manifests.items():
        config = manifest.get("build_config", {})
        if list(manifest.get("sample_ids", [])) != sample_ids:
            raise RuntimeError(f"Teacher cache sample IDs do not match: {name}")
        if config.get("student_vocab_sha256") != student_vocab_hash:
            raise RuntimeError(f"Teacher cache student vocabulary does not match: {name}")
        if config.get("student_blank_id") != student_blank_id:
            raise RuntimeError(f"Teacher cache student blank id does not match: {name}")

    output_root = Path(output_root).resolve()
    if output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")
    samples_dir = output_root / "samples"
    samples_dir.mkdir(parents=True, exist_ok=False)
    caches = {
        name: SequenceNBestCache(root, sample_ids)
        for name, root in resolved_sources.items()
    }
    accepted = 0
    teacher_counts = {name: 0 for name in resolved_sources}
    for sample_id in sample_ids:
        source_records = {
            name: cache.get(sample_id) for name, cache in caches.items()
        }
        record = combine_teacher_nbest_records(source_records)
        record["sample_id"] = sample_id
        if record["accepted"]:
            accepted += 1
            for teacher in record["teachers"]:
                teacher_counts[teacher["name"]] += 1
        atomic_write_json(samples_dir / f"{sample_id}.json", record)

    source_records = [
        {
            "name": name,
            "path": str(resolved_sources[name]),
            "manifest_sha256": manifest_sha256(
                resolved_sources[name] / "manifest.json"
            ),
            "source_teacher_manifest_sha256": manifests[name].get(
                "source_teacher_manifest_sha256"
            ),
        }
        for name in resolved_sources
    ]
    combined_source_hash = hashlib.sha256(
        json.dumps(source_records, sort_keys=True).encode("utf-8")
    ).hexdigest()
    manifest = {
        "schema_version": NBEST_CACHE_SCHEMA_VERSION,
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "per_sample_quality_weighted_teacher_nbest",
        "source_teacher_manifest_sha256": combined_source_hash,
        "source_caches": source_records,
        "sample_count": len(sample_ids),
        "sample_ids": sample_ids,
        "build_config": {
            "student_vocab_sha256": student_vocab_hash,
            "student_blank_id": student_blank_id,
            "combination": "quality_weighted_sequence_candidates",
        },
        "statistics": {
            "accepted_samples": accepted,
            "rejected_samples": len(sample_ids) - accepted,
            "acceptance_rate": accepted / len(sample_ids),
            "accepted_by_teacher": teacher_counts,
        },
    }
    atomic_write_json(output_root / "manifest.json", manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sources = parse_source_specs(args.source)
    manifest = merge_cache_roots(sources, args.output_root)
    print(json.dumps(manifest["statistics"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
