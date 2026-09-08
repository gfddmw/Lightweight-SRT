#!/usr/bin/env python
"""Extract an immutable CorrNet+ feature/logit cache from CSL-Daily videos."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.corrnet_plus_teacher import (
    INFERENCE_PRECISIONS,
    OFFICIAL_SOURCE_COMMIT,
    OUTPUT_BRANCH,
    PREPROCESSING,
    CorrNetPlusRunner,
    temporal_padding_spec,
)
from src.common.corrnet_teacher import (
    load_annotations,
    select_sample_ids,
)
from src.common.teacher_cache import (
    atomic_save_npy,
    atomic_write_json,
    build_manifest,
    create_fresh_cache,
    git_provenance,
    sha256_file,
)


DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "weights" / "teacher" / "corrnet_plus_csl_daily_dev_28_60.pt"
)
DEFAULT_GLOSS_DICT = (
    PROJECT_ROOT
    / "src"
    / "teacher_model"
    / "CorrNet_Plus"
    / "CorrNet_Plus_CSLR"
    / "preprocess"
    / "CSL-Daily"
    / "gloss_dict.npy"
)
SOURCE_REPOSITORY = PROJECT_ROOT / "src" / "teacher_model" / "CorrNet_Plus"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract CorrNet+ features/logits into a brand-new cache root"
    )
    parser.add_argument("--output-root", required=True, help="Must not already exist")
    parser.add_argument(
        "--annotations",
        default=str(PROJECT_ROOT / "data" / "CSL" / "csl-daily.json"),
    )
    parser.add_argument(
        "--video-dir",
        default=str(PROJECT_ROOT / "data" / "CSL" / "video"),
    )
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--gloss-dict", default=str(DEFAULT_GLOSS_DICT))
    parser.add_argument("--subset", choices=("train", "dev", "test", "all"), required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--precision",
        choices=INFERENCE_PRECISIONS,
        default="fp16",
        help="CUDA inference precision; use fp32 for paper-style re-evaluation",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume a compatible cache whose manifest status is extracting; "
            "valid feature/logit pairs are verified and skipped"
        ),
    )
    return parser


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


def pinned_source_commit(source_root: str | Path) -> str:
    root = Path(source_root).resolve()
    if not (root / ".git").exists():
        raise FileNotFoundError(f"CorrNet+ git checkout not found: {root}")
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()
    if commit != OFFICIAL_SOURCE_COMMIT:
        raise RuntimeError(
            f"CorrNet+ source commit is {commit}, expected {OFFICIAL_SOURCE_COMMIT}"
        )
    return commit


def enrich_corrnet_plus_manifest(
    manifest: dict,
    *,
    gloss_dict_path: str | Path,
    source_root: str | Path,
    source_commit: str,
    precision: str = "fp16",
) -> dict:
    gloss_path = Path(gloss_dict_path).resolve()
    if not gloss_path.is_file():
        raise FileNotFoundError(f"CorrNet+ gloss dictionary not found: {gloss_path}")
    manifest["teacher"] = {
        "family": "CorrNet+",
        "source_root": str(Path(source_root).resolve()),
        "source_commit": source_commit,
        "gloss_dict": {
            "path": str(gloss_path),
            "sha256": sha256_file(gloss_path),
        },
    }
    manifest["preprocessing"] = {
        **PREPROCESSING,
        "compute_precision": precision,
    }
    return manifest


def validate_resume_manifest(
    manifest: dict,
    *,
    checkpoint: str | Path,
    gloss_dict: str | Path,
    source_commit: str,
    precision: str,
    subset: str,
    sample_ids: list[str],
    annotations_path: str | Path,
    video_dir: str | Path,
) -> None:
    if manifest.get("schema_version") != 2:
        raise RuntimeError("resume manifest schema is incompatible")
    if manifest.get("status") != "extracting":
        raise RuntimeError(
            "resume requires manifest status='extracting'; "
            f"got {manifest.get('status')!r}"
        )

    checkpoint_path = Path(checkpoint).resolve()
    recorded_checkpoint = manifest.get("checkpoint", {})
    if recorded_checkpoint.get("sha256") != sha256_file(checkpoint_path):
        raise RuntimeError("resume checkpoint SHA256 does not match")

    teacher = manifest.get("teacher", {})
    if teacher.get("family") != "CorrNet+":
        raise RuntimeError("resume teacher family is not CorrNet+")
    if teacher.get("source_commit") != source_commit:
        raise RuntimeError("resume CorrNet+ source commit does not match")
    recorded_gloss = teacher.get("gloss_dict", {})
    if recorded_gloss.get("sha256") != sha256_file(Path(gloss_dict).resolve()):
        raise RuntimeError("resume gloss dictionary SHA256 does not match")

    preprocessing = manifest.get("preprocessing", {})
    recorded_precision = preprocessing.get("compute_precision", "fp16")
    if recorded_precision != precision:
        raise RuntimeError(
            f"resume precision mismatch: {recorded_precision!r} != {precision!r}"
        )
    for key, expected in PREPROCESSING.items():
        if preprocessing.get(key) != expected:
            raise RuntimeError(f"resume preprocessing mismatch for {key}")
    if manifest.get("output_branch") != OUTPUT_BRANCH:
        raise RuntimeError("resume output branch does not match")
    if manifest.get("subset") != subset:
        raise RuntimeError("resume subset does not match")
    if manifest.get("sample_count") != len(sample_ids):
        raise RuntimeError("resume sample count does not match")
    if manifest.get("sample_ids") != list(sample_ids):
        raise RuntimeError("resume sample list does not match")

    paths = manifest.get("paths", {})
    if Path(paths.get("annotations", "")).resolve() != Path(
        annotations_path
    ).resolve():
        raise RuntimeError("resume annotations path does not match")
    if Path(paths.get("videos", "")).resolve() != Path(video_dir).resolve():
        raise RuntimeError("resume video path does not match")


def open_resume_cache(root: str | Path) -> tuple[dict[str, Path], dict]:
    root_path = Path(root).resolve()
    manifest_path = root_path / "manifest.json"
    features = root_path / "features"
    logits = root_path / "logits"
    if not root_path.is_dir():
        raise FileNotFoundError(f"Resume cache root not found: {root_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Resume manifest not found: {manifest_path}")
    if not features.is_dir() or not logits.is_dir():
        raise FileNotFoundError(
            f"Resume cache requires features/ and logits/: {root_path}"
        )
    if (root_path / "quality_gate.json").exists():
        raise RuntimeError(
            "Refusing to resume a cache that already has quality_gate.json"
        )
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    return {
        "root": root_path,
        "features": features,
        "logits": logits,
    }, manifest


def cached_sample_metadata(
    feature_path: str | Path,
    logit_path: str | Path,
    *,
    frame_count: int,
) -> dict[str, int | list[int]] | None:
    feature_path = Path(feature_path)
    logit_path = Path(logit_path)
    if not feature_path.is_file() or not logit_path.is_file():
        return None
    if frame_count <= 0:
        return None
    try:
        features = np.load(feature_path, mmap_mode="r", allow_pickle=False)
        logits = np.load(logit_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None
    expected_length = temporal_padding_spec(frame_count).output_length
    valid = (
        features.ndim == 2
        and logits.ndim == 2
        and features.shape == (expected_length, 1024)
        and logits.shape == (expected_length, 2001)
        and np.issubdtype(features.dtype, np.floating)
        and np.issubdtype(logits.dtype, np.floating)
        and bool(np.isfinite(features).all())
        and bool(np.isfinite(logits).all())
    )
    if not valid:
        return None
    return {
        "frame_count": int(frame_count),
        "teacher_length": int(expected_length),
        "feature_shape": list(features.shape),
        "logit_shape": list(logits.shape),
    }


def video_frame_count(video_path: str | Path) -> int:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        if frame_count > 0:
            return frame_count
        frame_count = 0
        while True:
            success, _frame = capture.read()
            if not success:
                break
            frame_count += 1
    finally:
        capture.release()
    if frame_count <= 0:
        raise RuntimeError(f"Video contains no readable frames: {video_path}")
    return frame_count


def main() -> int:
    args = parse_args()
    checkpoint = Path(args.checkpoint).resolve()
    gloss_dict = Path(args.gloss_dict).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Teacher checkpoint not found: {checkpoint}")
    if not gloss_dict.is_file():
        raise FileNotFoundError(f"Teacher gloss dictionary not found: {gloss_dict}")

    source_commit = pinned_source_commit(SOURCE_REPOSITORY)
    annotations = load_annotations(args.annotations)
    sample_ids = select_sample_ids(annotations, args.subset, args.limit)
    video_dir = Path(args.video_dir).resolve()
    missing_videos = [
        sample_id
        for sample_id in sample_ids
        if not (video_dir / f"{sample_id}.mp4").is_file()
    ]
    if missing_videos:
        raise FileNotFoundError(
            f"Missing {len(missing_videos)} selected videos; first: {missing_videos[0]}"
        )

    if args.resume:
        layout, manifest = open_resume_cache(args.output_root)
        validate_resume_manifest(
            manifest,
            checkpoint=checkpoint,
            gloss_dict=gloss_dict,
            source_commit=source_commit,
            precision=args.precision,
            subset=args.subset,
            sample_ids=sample_ids,
            annotations_path=args.annotations,
            video_dir=video_dir,
        )
        manifest.setdefault("resume_history", []).append(
            {
                "resumed_at_utc": datetime.now(timezone.utc).isoformat(),
                "command": list(sys.argv),
            }
        )
        manifest.pop("completed_at_utc", None)
        manifest.pop("samples", None)
        print(f"Resuming compatible cache: {layout['root']}")
    else:
        layout = create_fresh_cache(args.output_root)
        provenance = git_provenance(PROJECT_ROOT)
        manifest = build_manifest(
            checkpoint_path=checkpoint,
            code_commit=provenance["commit"],
            code_branch=provenance["branch"],
            code_dirty=provenance["dirty"],
            preprocessing=PREPROCESSING,
            output_branch=OUTPUT_BRANCH,
            subset=args.subset,
            sample_ids=sample_ids,
            command=sys.argv,
        )
        enrich_corrnet_plus_manifest(
            manifest,
            gloss_dict_path=gloss_dict,
            source_root=SOURCE_REPOSITORY,
            source_commit=source_commit,
            precision=args.precision,
        )
        manifest["paths"] = {
            "features": "features",
            "logits": "logits",
            "annotations": str(Path(args.annotations).resolve()),
            "videos": str(video_dir),
        }
    atomic_write_json(layout["root"] / "manifest.json", manifest)

    print(f"Cache root: {layout['root']}")
    print(f"Checkpoint SHA256: {manifest['checkpoint']['sha256']}")
    print(f"CorrNet+ source: {source_commit}")
    print(f"Gloss dictionary SHA256: {manifest['teacher']['gloss_dict']['sha256']}")
    print(f"Samples: {len(sample_ids)} ({args.subset})")
    runner = None
    samples: dict[str, dict[str, int | list[int]]] = {}
    skipped = 0
    for index, sample_id in enumerate(sample_ids, start=1):
        video_path = video_dir / f"{sample_id}.mp4"
        feature_path = layout["features"] / f"{sample_id}.npy"
        logit_path = layout["logits"] / f"{sample_id}.npy"
        existing = None
        if args.resume and feature_path.is_file() and logit_path.is_file():
            existing = cached_sample_metadata(
                feature_path,
                logit_path,
                frame_count=video_frame_count(video_path),
            )
        if existing is not None:
            samples[sample_id] = existing
            skipped += 1
            print(
                f"[{index}/{len(sample_ids)}] {sample_id}: "
                f"skip valid cached pair, teacher_steps={existing['teacher_length']}",
                flush=True,
            )
            continue
        if runner is None:
            runner = CorrNetPlusRunner(
                project_root=PROJECT_ROOT,
                checkpoint_path=checkpoint,
                gloss_dict_path=gloss_dict,
                device=args.device,
                precision=args.precision,
            )
        result = runner.infer_video(video_path)
        atomic_save_npy(feature_path, result["features"])
        atomic_save_npy(logit_path, result["logits"])
        samples[sample_id] = {
            "frame_count": result["frame_count"],
            "teacher_length": result["teacher_length"],
            "feature_shape": list(result["features"].shape),
            "logit_shape": list(result["logits"].shape),
        }
        print(
            f"[{index}/{len(sample_ids)}] {sample_id}: "
            f"frames={result['frame_count']} "
            f"teacher_steps={result['teacher_length']}",
            flush=True,
        )

    manifest["status"] = "complete"
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["samples"] = samples
    atomic_write_json(layout["root"] / "manifest.json", manifest)
    print(
        "Extraction complete; manifest status=complete; "
        f"resumed_skips={skipped}; extracted={len(sample_ids) - skipped}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
