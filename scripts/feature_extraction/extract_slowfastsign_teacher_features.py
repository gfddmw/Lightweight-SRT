#!/usr/bin/env python
"""Extract a fail-closed SlowFastSign feature/logit cache for CSL-Daily."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.slowfastsign_teacher import (  # noqa: E402
    FEATURE_DIM,
    OFFICIAL_TOP_CROP_ROWS,
    STUDENT_BLANK_ID,
    STUDENT_NUM_CLASSES,
    SlowFastSignTeacher,
    slowfastsign_source_commit,
)
from src.common.teacher_cache import (  # noqa: E402
    atomic_save_npy,
    atomic_write_json,
    build_manifest,
    create_fresh_cache,
    git_provenance,
    sha256_file,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract fused [T,1024] SlowFastSign features and student-native "
            "[T,2005] logits into an immutable teacher cache."
        )
    )
    parser.add_argument("--teacher-root", required=True, help="Official SignAI-ML checkout")
    parser.add_argument("--checkpoint", required=True, help="Official CSL-Daily checkpoint")
    parser.add_argument(
        "--teacher-gloss-dict",
        required=True,
        help="Official preprocess/CSL-Daily/gloss_dict.npy",
    )
    parser.add_argument(
        "--student-gloss-vocab",
        default="data/csl_daily/vocabularies/gloss_vocab.json",
    )
    parser.add_argument(
        "--global-index-path",
        default="data/csl_daily/vocabularies/global_index.json",
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--video-dir",
        default="data/CSL/video",
        help="CSL-Daily MP4 root containing <sample_id>.mp4 (default input source)",
    )
    source_group.add_argument(
        "--frames-dir",
        default=None,
        help="Official CSL-Daily frames_256x256 root containing one directory per sample",
    )
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--subset", choices=("all", "train", "dev", "test"), default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--resize-size", type=int, default=256)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--top-crop-rows", type=int, default=OFFICIAL_TOP_CROP_ROWS)
    parser.add_argument("--student-num-classes", type=int, default=STUDENT_NUM_CLASSES)
    parser.add_argument("--student-blank-id", type=int, default=STUDENT_BLANK_ID)
    parser.add_argument(
        "--slowfast-config",
        default="SLOWFAST_64x2_R101_50_50.yaml",
        help="Config filename under slowfast_modules/configs, or an absolute path",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Smoke-test only: extract the first N selected samples",
    )
    parser.add_argument("--log-every", type=int, default=25)
    return parser


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_global_index(path: str | Path) -> dict[str, dict[str, Any]]:
    path = _resolve(path)
    if not path.is_file():
        raise FileNotFoundError(f"CSL-Daily global index not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        index = json.load(stream)
    if not isinstance(index, dict):
        raise TypeError("global_index.json must contain an object keyed by sample id")
    return index


def select_sample_ids(
    global_index: Mapping[str, Mapping[str, Any]],
    subset: str,
    *,
    limit: int | None = None,
) -> list[str]:
    if subset not in {"all", "train", "dev", "test"}:
        raise ValueError(f"unsupported subset: {subset}")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    selected = sorted(
        str(sample_id)
        for sample_id, metadata in global_index.items()
        if subset == "all" or metadata.get("subset") == subset
    )
    if not selected:
        raise ValueError(f"global index contains no samples for subset={subset}")
    return selected if limit is None else selected[:limit]


def validate_frame_directories(frames_dir: Path, sample_ids: Sequence[str]) -> None:
    image_suffixes = {".jpg", ".jpeg", ".png"}
    for sample_id in sample_ids:
        sample_directory = frames_dir / sample_id
        if not sample_directory.is_dir():
            raise FileNotFoundError(
                f"Official CSL-Daily frame directory missing for {sample_id}: "
                f"{sample_directory}"
            )
        if not any(
            path.is_file() and path.suffix.lower() in image_suffixes
            for path in sample_directory.iterdir()
        ):
            raise FileNotFoundError(
                f"Official CSL-Daily frame directory has no images for {sample_id}: "
                f"{sample_directory}"
            )


def validate_video_files(video_dir: Path, sample_ids: Sequence[str]) -> None:
    for sample_id in sample_ids:
        video_path = video_dir / f"{sample_id}.mp4"
        if not video_path.is_file():
            raise FileNotFoundError(f"CSL-Daily video missing: {video_path}")


def make_manifest(
    *,
    checkpoint_path: str | Path,
    teacher_root: str | Path,
    teacher_gloss_path: str | Path,
    student_gloss_path: str | Path,
    frames_dir: str | Path | None = None,
    video_dir: str | Path | None = None,
    subset: str,
    sample_ids: Sequence[str],
    command: Sequence[str],
    precision: str,
    resize_size: int,
    input_size: int,
    top_crop_rows: int,
    source_commit: str,
    code_provenance: Mapping[str, Any],
    student_num_classes: int = STUDENT_NUM_CLASSES,
    student_blank_id: int = STUDENT_BLANK_ID,
    limited: bool = False,
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path).resolve()
    teacher_root = Path(teacher_root).resolve()
    teacher_gloss_path = Path(teacher_gloss_path).resolve()
    student_gloss_path = Path(student_gloss_path).resolve()
    if (frames_dir is None) == (video_dir is None):
        raise ValueError("exactly one of frames_dir or video_dir must be provided")
    resolved_frames_dir = Path(frames_dir).resolve() if frames_dir is not None else None
    resolved_video_dir = Path(video_dir).resolve() if video_dir is not None else None
    for label, path in (
        ("teacher gloss dictionary", teacher_gloss_path),
        ("student gloss vocabulary", student_gloss_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
    preprocessing = {
        "frame_size": [int(resize_size), int(resize_size)],
        "top_crop_rows": int(top_crop_rows),
        "post_crop_resize": [int(resize_size), int(resize_size)],
        "center_crop": [int(input_size), int(input_size)],
        "normalization": "(x/255-0.45)/0.225",
        "temporal_padding": "official BaseFeeder.collate_fn boundary replication",
    }
    if resolved_frames_dir is not None:
        preprocessing.update(
            {
                "input": "official-csl-daily-frames-256x256",
                "source_root": str(resolved_frames_dir),
            }
        )
    else:
        preprocessing.update(
            {
                "input": "mp4-derived-csl-daily-video",
                "source_root": str(resolved_video_dir),
                "decoder": "OpenCV VideoCapture BGR->RGB",
                "decoded_frame_resize": [int(resize_size), int(resize_size)],
                "decoded_frame_resize_interpolation": "INTER_LANCZOS4",
                "video_extension": ".mp4",
            }
        )
    manifest = build_manifest(
        checkpoint_path=checkpoint_path,
        code_commit=str(code_provenance.get("commit", "unknown")),
        code_branch=str(code_provenance.get("branch", "unknown")),
        code_dirty=bool(code_provenance.get("dirty", False)),
        preprocessing=preprocessing,
        output_branch="sequence_logits[0] + classifier[0] pre-hook",
        subset=subset,
        sample_ids=sample_ids,
        command=command,
    )
    manifest.update(
        {
            "limited": bool(limited),
            "teacher": {
                "family": "slowfastsign",
                "source_root": str(teacher_root),
                "source_commit": source_commit,
                "architecture": "SlowFast R101 + TemporalSlowFastFuse + BiLSTM",
                "gloss_dict": {
                    "path": str(teacher_gloss_path),
                    "sha256": sha256_file(teacher_gloss_path),
                },
                "gloss_vocab": {
                    "path": str(student_gloss_path),
                    "sha256": sha256_file(student_gloss_path),
                },
            },
            "output": {
                "dtype": "float16" if precision == "fp16" else "float32",
                "feature_shape": ["T", FEATURE_DIM],
                "feature_dim": FEATURE_DIM,
                "logit_shape": ["T", int(student_num_classes)],
                "num_classes": int(student_num_classes),
                "blank_id": int(student_blank_id),
                "teacher_blank_id": 0,
                "unmapped_student_class_fill": -10_000.0,
            },
        }
    )
    return manifest


def validate_extracted_arrays(
    features: np.ndarray,
    logits: np.ndarray,
    *,
    sample_id: str,
    feature_dim: int = FEATURE_DIM,
    num_classes: int = STUDENT_NUM_CLASSES,
) -> None:
    features = np.asarray(features)
    logits = np.asarray(logits)
    if features.ndim != 2 or features.shape[1] != feature_dim:
        raise ValueError(
            f"{sample_id}: expected teacher features [T,{feature_dim}], got {features.shape}"
        )
    if logits.ndim != 2 or logits.shape[1] != num_classes:
        raise ValueError(
            f"{sample_id}: expected teacher logits [T,{num_classes}], got {logits.shape}"
        )
    if features.shape[0] != logits.shape[0]:
        raise ValueError(
            f"{sample_id}: teacher feature/logit time lengths differ: "
            f"{features.shape[0]} != {logits.shape[0]}"
        )
    if features.shape[0] <= 0:
        raise ValueError(f"{sample_id}: teacher output is empty")
    if not np.isfinite(features).all() or not np.isfinite(logits).all():
        raise ValueError(f"{sample_id}: teacher output contains NaN or infinity")


def run_extraction(args: argparse.Namespace) -> Path:
    if (
        int(args.resize_size) != 256
        or int(args.input_size) != 224
        or int(args.top_crop_rows) != OFFICIAL_TOP_CROP_ROWS
    ):
        raise ValueError(
            "SlowFastSign CSL-Daily extraction requires official spatial preprocessing: "
            "--resize-size 256 --input-size 224 --top-crop-rows 40"
        )
    teacher_root = _resolve(args.teacher_root)
    checkpoint = _resolve(args.checkpoint)
    teacher_gloss = _resolve(args.teacher_gloss_dict)
    student_gloss = _resolve(args.student_gloss_vocab)
    global_index_path = _resolve(args.global_index_path)
    frames_dir = _resolve(args.frames_dir) if args.frames_dir is not None else None
    video_dir = None if frames_dir is not None else _resolve(args.video_dir)
    output_root = _resolve(args.output_root)
    global_index = load_global_index(global_index_path)
    sample_ids = select_sample_ids(global_index, args.subset, limit=args.limit)
    static_inputs = (
        ("SlowFastSign checkout", teacher_root, "dir"),
        ("teacher checkpoint", checkpoint, "file"),
        ("teacher gloss dictionary", teacher_gloss, "file"),
        ("student gloss vocabulary", student_gloss, "file"),
    )
    for label, path, kind in static_inputs:
        exists = path.is_dir() if kind == "dir" else path.is_file()
        if not exists:
            raise FileNotFoundError(f"{label} not found: {path}")
    if frames_dir is not None:
        if not frames_dir.is_dir():
            raise FileNotFoundError(
                f"official CSL-Daily frames_256x256 root not found: {frames_dir}"
            )
        validate_frame_directories(frames_dir, sample_ids)
    else:
        assert video_dir is not None
        if not video_dir.is_dir():
            raise FileNotFoundError(f"CSL-Daily video root not found: {video_dir}")
        validate_video_files(video_dir, sample_ids)
    try:
        code = git_provenance(PROJECT_ROOT)
    except Exception:
        code = {"commit": "unknown", "branch": "unknown", "dirty": True}
    manifest = make_manifest(
        checkpoint_path=checkpoint,
        teacher_root=teacher_root,
        teacher_gloss_path=teacher_gloss,
        student_gloss_path=student_gloss,
        frames_dir=frames_dir,
        video_dir=video_dir,
        subset=args.subset,
        sample_ids=sample_ids,
        command=[sys.executable, *sys.argv],
        precision=args.precision,
        resize_size=args.resize_size,
        input_size=args.input_size,
        top_crop_rows=args.top_crop_rows,
        source_commit=slowfastsign_source_commit(teacher_root),
        code_provenance=code,
        student_num_classes=args.student_num_classes,
        student_blank_id=args.student_blank_id,
        limited=args.limit is not None,
    )
    paths = create_fresh_cache(output_root)
    manifest_path = paths["root"] / "manifest.json"
    atomic_write_json(manifest_path, manifest)

    try:
        with SlowFastSignTeacher(
            teacher_root=teacher_root,
            checkpoint_path=checkpoint,
            teacher_gloss_path=teacher_gloss,
            student_gloss_path=student_gloss,
            device=args.device,
            precision=args.precision,
            slowfast_config=args.slowfast_config,
            resize_size=args.resize_size,
            input_size=args.input_size,
            top_crop_rows=args.top_crop_rows,
            student_num_classes=args.student_num_classes,
            student_blank_id=args.student_blank_id,
        ) as teacher:
            manifest["teacher"]["class_mapping"] = teacher.class_mapping.teacher_to_student.tolist()
            atomic_write_json(manifest_path, manifest)
            for position, sample_id in enumerate(sample_ids, start=1):
                if frames_dir is not None:
                    features, logits = teacher.extract_frame_directory(frames_dir / sample_id)
                else:
                    assert video_dir is not None
                    features, logits = teacher.extract_video(video_dir / f"{sample_id}.mp4")
                validate_extracted_arrays(
                    features,
                    logits,
                    sample_id=sample_id,
                    num_classes=args.student_num_classes,
                )
                atomic_save_npy(paths["features"] / f"{sample_id}.npy", features)
                atomic_save_npy(paths["logits"] / f"{sample_id}.npy", logits)
                if position == 1 or position % args.log_every == 0 or position == len(sample_ids):
                    print(
                        f"[{position}/{len(sample_ids)}] {sample_id}: "
                        f"features={features.shape} logits={logits.shape}",
                        flush=True,
                    )
    except Exception as error:
        manifest["status"] = "failed"
        manifest["failure"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
        atomic_write_json(manifest_path, manifest)
        raise

    manifest["status"] = "complete"
    manifest["completed_sample_count"] = len(sample_ids)
    atomic_write_json(manifest_path, manifest)
    print(f"Extraction complete: {output_root}", flush=True)
    print("Cache is not training-ready until full-dev validation passes.", flush=True)
    return output_root


def main() -> int:
    args = build_parser().parse_args()
    run_extraction(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
