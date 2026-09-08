#!/usr/bin/env python
"""Decode a validated CorrNet+ logit cache into filtered N-best sequences."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.teacher_cache import (
    atomic_write_json,
    manifest_sha256,
    sha256_file,
    validate_cache_for_training,
)
from src.student_model.architecture.logit_loss import build_teacher_to_student_class_map
from src.student_model.distillation.sequence_nbest_kd import (
    NBEST_CACHE_SCHEMA_VERSION,
    build_confidence_filtered_record,
)
from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_nbest_decode


DEFAULT_GLOBAL_INDEX = PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json"
DEFAULT_STUDENT_VOCAB = PROJECT_ROOT / "data/csl_daily/vocabularies/gloss_vocab.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a confidence-filtered CorrNet+ N-best sequence KD cache"
    )
    parser.add_argument("--teacher-cache-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--global-index-path", default=str(DEFAULT_GLOBAL_INDEX))
    parser.add_argument("--student-vocab-path", default=str(DEFAULT_STUDENT_VOCAB))
    parser.add_argument(
        "--teacher-vocab-mode",
        choices=("mapped", "native"),
        default="mapped",
        help=(
            "Use mapped for CorrNet's external vocabulary or native when the "
            "teacher already uses the student's vocabulary"
        ),
    )
    parser.add_argument(
        "--teacher-blank-id",
        type=int,
        default=None,
        help="Teacher CTC blank id (default: cache manifest value for native, 0 for mapped)",
    )
    parser.add_argument(
        "--teacher-gloss-dict",
        default=None,
        help="Defaults to the gloss dictionary pinned by the teacher cache manifest",
    )
    parser.add_argument("--subset", choices=("train", "dev", "test", "all"), default="train")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--nbest-size", type=int, default=4)
    parser.add_argument("--token-top-k", type=int, default=20)
    parser.add_argument("--posterior-temperature", type=float, default=1.0)
    parser.add_argument("--min-top1-posterior", type=float, default=0.5)
    parser.add_argument("--min-score-margin", type=float, default=0.01)
    parser.add_argument("--min-target-similarity", type=float, default=0.75)
    parser.add_argument("--min-hypothesis-posterior", type=float, default=0.05)
    parser.add_argument("--student-blank-id", type=int, default=2004)
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser


def _sample_ids_sha256(sample_ids: Sequence[str]) -> str:
    payload = json.dumps(list(sample_ids), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_config(
    *,
    source_teacher_manifest_sha256: str,
    subset: str,
    sample_ids: Sequence[str],
    beam_width: int,
    nbest_size: int,
    token_top_k: int,
    posterior_temperature: float,
    min_top1_posterior: float,
    min_score_margin: float,
    min_target_similarity: float,
    min_hypothesis_posterior: float,
    student_blank_id: int,
    teacher_gloss_dict_sha256: str | None = None,
    student_vocab_sha256: str | None = None,
    teacher_vocab_mode: str = "mapped",
    teacher_blank_id: int = 0,
) -> dict[str, Any]:
    return {
        "schema_version": NBEST_CACHE_SCHEMA_VERSION,
        "source_teacher_manifest_sha256": source_teacher_manifest_sha256,
        "subset": str(subset),
        "sample_count": len(sample_ids),
        "sample_ids_sha256": _sample_ids_sha256(sample_ids),
        "decoder": {
            "type": "ctc_prefix_beam_nbest",
            "beam_width": int(beam_width),
            "nbest_size": int(nbest_size),
            "token_top_k": int(token_top_k),
        },
        "confidence_filter": {
            "posterior_temperature": float(posterior_temperature),
            "min_top1_posterior": float(min_top1_posterior),
            "min_score_margin": float(min_score_margin),
            "min_target_similarity": float(min_target_similarity),
            "min_hypothesis_posterior": float(min_hypothesis_posterior),
        },
        "student_blank_id": int(student_blank_id),
        "teacher_vocab_mode": str(teacher_vocab_mode),
        "teacher_blank_id": int(teacher_blank_id),
        "teacher_gloss_dict_sha256": teacher_gloss_dict_sha256,
        "student_vocab_sha256": student_vocab_sha256,
    }


def validate_build_config(existing: dict[str, Any], requested: dict[str, Any]) -> None:
    if existing != requested:
        raise RuntimeError(
            "Existing N-best cache build configuration does not match this request; "
            "use a new output root"
        )


def build_record_from_logits(
    logits: np.ndarray,
    *,
    target_student_ids: Sequence[int],
    teacher_to_student_map: Sequence[int],
    beam_width: int,
    nbest_size: int,
    token_top_k: int,
    posterior_temperature: float,
    min_top1_posterior: float,
    min_score_margin: float,
    min_target_similarity: float,
    min_hypothesis_posterior: float,
    student_blank_id: int,
    teacher_blank_id: int = 0,
) -> dict[str, Any]:
    logits = np.asarray(logits)
    if logits.ndim != 2 or logits.shape[0] <= 0:
        raise ValueError("Teacher logits must have shape [T, C] with T > 0")
    nbest = ctc_prefix_beam_nbest_decode(
        logits,
        blank_id=teacher_blank_id,
        beam_width=beam_width,
        nbest_size=nbest_size,
        token_top_k=token_top_k,
    )
    record = build_confidence_filtered_record(
        nbest,
        target_student_ids=target_student_ids,
        teacher_to_student_map=teacher_to_student_map,
        teacher_length=int(logits.shape[0]),
        posterior_temperature=posterior_temperature,
        min_top1_posterior=min_top1_posterior,
        min_score_margin=min_score_margin,
        min_target_similarity=min_target_similarity,
        min_hypothesis_posterior=min_hypothesis_posterior,
        student_blank_id=student_blank_id,
    )
    record["teacher_length"] = int(logits.shape[0])
    return record


_WORKER_CLASS_MAP: list[int] | None = None
_WORKER_OPTIONS: dict[str, Any] | None = None


def _initialize_worker(class_map: Sequence[int], options: dict[str, Any]) -> None:
    global _WORKER_CLASS_MAP, _WORKER_OPTIONS
    _WORKER_CLASS_MAP = [int(value) for value in class_map]
    _WORKER_OPTIONS = dict(options)


def _decode_task(task: tuple[str, str, list[int]]) -> tuple[str, dict[str, Any]]:
    sample_id, logits_path, target_ids = task
    if _WORKER_CLASS_MAP is None or _WORKER_OPTIONS is None:
        raise RuntimeError("N-best worker was not initialized")
    logits = np.load(logits_path, allow_pickle=False)
    record = build_record_from_logits(
        logits,
        target_student_ids=target_ids,
        teacher_to_student_map=_WORKER_CLASS_MAP,
        **_WORKER_OPTIONS,
    )
    record["sample_id"] = sample_id
    return sample_id, record


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _select_samples(global_index: dict[str, Any], subset: str) -> list[tuple[str, list[int]]]:
    selected = []
    for sample_id, metadata in global_index.items():
        if subset != "all" and metadata.get("subset") != subset:
            continue
        selected.append((str(sample_id), [int(token) for token in metadata["gloss_ids"]]))
    return selected


def _resolve_teacher_gloss_dict(args: argparse.Namespace, source_manifest: dict[str, Any]) -> Path:
    if args.teacher_gloss_dict is not None:
        path = Path(args.teacher_gloss_dict).resolve()
    else:
        try:
            path = Path(source_manifest["teacher"]["gloss_dict"]["path"]).resolve()
        except (KeyError, TypeError) as error:
            raise RuntimeError(
                "Teacher cache does not pin a gloss dictionary; pass --teacher-gloss-dict"
            ) from error
    if not path.is_file():
        raise FileNotFoundError(f"Teacher gloss dictionary not found: {path}")
    return path


def _prepare_output(
    root: Path, *, config: dict[str, Any], resume: bool
) -> tuple[Path, set[str]]:
    config_path = root / "build_config.json"
    samples_dir = root / "samples"
    if root.exists():
        if not resume:
            raise FileExistsError(
                f"Output root already exists; pass --resume or use a new path: {root}"
            )
        if not config_path.is_file() or not samples_dir.is_dir():
            raise RuntimeError("Existing output root is not a resumable N-best cache")
        validate_build_config(_load_json(config_path), config)
    else:
        root.mkdir(parents=True, exist_ok=False)
        samples_dir.mkdir()
        atomic_write_json(config_path, config)
    completed = {path.stem for path in samples_dir.glob("*.json")}
    return samples_dir, completed


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    if args.nbest_size <= 0 or args.nbest_size > args.beam_width:
        raise ValueError("nbest_size must be positive and cannot exceed beam_width")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("max_samples must be positive")

    global_index_path = Path(args.global_index_path).resolve()
    student_vocab_path = Path(args.student_vocab_path).resolve()
    global_index = _load_json(global_index_path)
    selected = _select_samples(global_index, args.subset)
    if args.max_samples is not None:
        selected = selected[: args.max_samples]
    if not selected:
        raise RuntimeError(f"No samples selected for subset {args.subset!r}")
    sample_ids = [sample_id for sample_id, _ in selected]

    source = validate_cache_for_training(
        args.teacher_cache_root,
        sample_ids,
        require_features=False,
        require_logits=True,
    )
    student_vocab = _load_json(student_vocab_path)
    if args.teacher_vocab_mode == "native":
        teacher_metadata = source["manifest"].get("teacher", {})
        manifest_blank_id = teacher_metadata.get("blank_id")
        teacher_blank_id = (
            int(args.teacher_blank_id)
            if args.teacher_blank_id is not None
            else int(manifest_blank_id)
        )
        if manifest_blank_id is not None and teacher_blank_id != int(manifest_blank_id):
            raise RuntimeError("Native teacher blank id does not match cache manifest")
        teacher_classes = int(
            teacher_metadata.get("num_classes", args.student_blank_id + 1)
        )
        if teacher_classes != args.student_blank_id + 1:
            raise RuntimeError("Native teacher vocabulary size does not match student")
        cached_vocab_hash = teacher_metadata.get("gloss_vocab", {}).get("sha256")
        student_vocab_hash = sha256_file(student_vocab_path)
        if cached_vocab_hash is not None and cached_vocab_hash != student_vocab_hash:
            raise RuntimeError("Native teacher vocabulary does not match student vocabulary")
        teacher_gloss_path = None
        class_map = list(range(teacher_classes))
    else:
        teacher_blank_id = (
            int(args.teacher_blank_id) if args.teacher_blank_id is not None else 0
        )
        teacher_gloss_path = _resolve_teacher_gloss_dict(args, source["manifest"])
        teacher_gloss_dict = np.load(teacher_gloss_path, allow_pickle=True).item()
        class_map = build_teacher_to_student_class_map(
            teacher_gloss_dict,
            student_vocab,
            teacher_blank=teacher_blank_id,
            student_blank=args.student_blank_id,
        ).tolist()

    source_hash = manifest_sha256(source["manifest_path"])
    config = build_config(
        source_teacher_manifest_sha256=source_hash,
        subset=args.subset,
        sample_ids=sample_ids,
        beam_width=args.beam_width,
        nbest_size=args.nbest_size,
        token_top_k=args.token_top_k,
        posterior_temperature=args.posterior_temperature,
        min_top1_posterior=args.min_top1_posterior,
        min_score_margin=args.min_score_margin,
        min_target_similarity=args.min_target_similarity,
        min_hypothesis_posterior=args.min_hypothesis_posterior,
        student_blank_id=args.student_blank_id,
        teacher_gloss_dict_sha256=(
            sha256_file(teacher_gloss_path) if teacher_gloss_path is not None else None
        ),
        student_vocab_sha256=sha256_file(student_vocab_path),
        teacher_vocab_mode=args.teacher_vocab_mode,
        teacher_blank_id=teacher_blank_id,
    )
    output_root = Path(args.output_root).resolve()
    samples_dir, completed = _prepare_output(
        output_root, config=config, resume=args.resume
    )
    options = {
        "beam_width": args.beam_width,
        "nbest_size": args.nbest_size,
        "token_top_k": args.token_top_k,
        "posterior_temperature": args.posterior_temperature,
        "min_top1_posterior": args.min_top1_posterior,
        "min_score_margin": args.min_score_margin,
        "min_target_similarity": args.min_target_similarity,
        "min_hypothesis_posterior": args.min_hypothesis_posterior,
        "student_blank_id": args.student_blank_id,
        "teacher_blank_id": teacher_blank_id,
    }
    tasks = [
        (sample_id, str(source["logits"] / f"{sample_id}.npy"), target_ids)
        for sample_id, target_ids in selected
        if sample_id not in completed
    ]
    existing_manifest_path = output_root / "manifest.json"
    if not tasks and existing_manifest_path.is_file():
        existing_manifest = _load_json(existing_manifest_path)
        if (
            existing_manifest.get("status") == "complete"
            and existing_manifest.get("sample_ids") == sample_ids
            and existing_manifest.get("build_config") == config
        ):
            print("N-best cache is already complete; manifest left unchanged.")
            print(
                json.dumps(
                    existing_manifest.get("statistics", {}),
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
    print(
        f"N-best cache: selected={len(selected)}, existing={len(selected) - len(tasks)}, "
        f"pending={len(tasks)}, workers={args.workers}"
    )

    if args.workers == 1:
        _initialize_worker(class_map, options)
        results = map(_decode_task, tasks)
        executor = None
    else:
        executor = ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_initialize_worker,
            initargs=(class_map, options),
        )
        results = executor.map(_decode_task, tasks, chunksize=8)
    try:
        for completed_count, (sample_id, record) in enumerate(results, start=1):
            atomic_write_json(samples_dir / f"{sample_id}.json", record)
            if completed_count % 100 == 0 or completed_count == len(tasks):
                print(f"Decoded {completed_count}/{len(tasks)} pending samples")
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    reason_counts: Counter[str] = Counter()
    accepted = 0
    retained_hypotheses = 0
    for sample_id in sample_ids:
        record = _load_json(samples_dir / f"{sample_id}.json")
        reason_counts[str(record.get("reason", "invalid"))] += 1
        if record.get("accepted"):
            accepted += 1
            retained_hypotheses += len(record.get("hypotheses", []))
    manifest = {
        "schema_version": NBEST_CACHE_SCHEMA_VERSION,
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_teacher_manifest_sha256": source_hash,
        "subset": args.subset,
        "sample_count": len(sample_ids),
        "sample_ids": sample_ids,
        "build_config": config,
        "statistics": {
            "accepted_samples": accepted,
            "rejected_samples": len(sample_ids) - accepted,
            "acceptance_rate": accepted / len(sample_ids),
            "retained_hypotheses": retained_hypotheses,
            "reason_counts": dict(sorted(reason_counts.items())),
        },
    }
    atomic_write_json(output_root / "manifest.json", manifest)
    print(json.dumps(manifest["statistics"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
