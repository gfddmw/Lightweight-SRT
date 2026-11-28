#!/usr/bin/env python
"""Extract hand and fused MSKA-SLR logits into independent teacher caches."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.mska_teacher import (  # noqa: E402
    DEFAULT_FILL_VALUE,
    FEATURE_DIM,
    OFFICIAL_IMAGE_SIZE,
    OFFICIAL_MAX_FRAMES,
    STUDENT_BLANK_ID,
    STUDENT_NUM_CLASSES,
    TEMPORAL_STRIDE,
    MSKATeacher,
    mska_source_commit,
    student_output_length,
)
from src.common.teacher_cache import (  # noqa: E402
    atomic_save_npy,
    atomic_write_json,
    build_manifest,
    create_fresh_cache,
    git_provenance,
    sha256_file,
    validate_mska_global_index,
)


BRANCH_OUTPUT_NAMES = {
    "hand": "hand-left-right-posterior-mean",
    "fused": "official-fused-head-logits",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract MSKA-SLR left/right hand-mixture and fused-head logits. "
            "The output root contains standard hand/ and fused/ teacher caches."
        )
    )
    parser.add_argument("--teacher-root", required=True, help="Official sutwangyan/MSKA checkout")
    parser.add_argument("--checkpoint", required=True, help="Official CSL-Daily SLR best.pth")
    parser.add_argument(
        "--config",
        default=None,
        help="Official csl-daily_s2g.yaml (default: <teacher-root>/configs/csl-daily_s2g.yaml)",
    )
    parser.add_argument(
        "--mska-data-root",
        default="data/CSL-Daily",
        help="Path relative to teacher root containing CSL-Daily.{train,dev,test} and gloss2ids.pkl",
    )
    parser.add_argument("--teacher-gloss-vocab", default=None)
    parser.add_argument(
        "--student-gloss-vocab",
        default="data/csl_daily/vocabularies/gloss_vocab.json",
    )
    parser.add_argument(
        "--global-index-path",
        default="data/csl_daily/vocabularies/global_index.json",
    )
    parser.add_argument("--student-skeleton-dir", default="processed/csl_daily/skeletons")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--subset", choices=("all", "train", "dev", "test"), default="dev")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--limit", type=int, default=None, help="Smoke-test only")
    parser.add_argument("--log-every", type=int, default=25)
    return parser


def _project_path(path: str | Path) -> Path:
    path = Path(path)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _teacher_path(path: str | Path, teacher_root: Path) -> Path:
    path = Path(path)
    return path.resolve() if path.is_absolute() else (teacher_root / path).resolve()


def _sample_id(raw_name: Any) -> str:
    name = str(raw_name).replace("\\", "/").rstrip("/")
    if not name:
        raise ValueError("MSKA annotation sample name is empty")
    return Path(name).stem


def _keypoint_shape(value: Any) -> tuple[int, ...]:
    if torch.is_tensor(value):
        return tuple(int(part) for part in value.shape)
    return tuple(int(part) for part in np.asarray(value).shape)


def load_mska_annotations(paths: Sequence[str | Path]) -> dict[str, Mapping[str, Any]]:
    """Load trusted official pickles and index records by canonical sample ID."""
    indexed: dict[str, Mapping[str, Any]] = {}
    for raw_path in paths:
        path = Path(raw_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"MSKA annotation file not found: {path}")
        with path.open("rb") as stream:
            payload = pickle.load(stream)
        if not isinstance(payload, Mapping):
            raise TypeError(f"MSKA annotation must contain a mapping: {path}")
        for record in payload.values():
            if not isinstance(record, Mapping):
                raise TypeError(f"MSKA sample record must be a mapping: {path}")
            for field in ("name", "num_frames", "keypoint"):
                if field not in record:
                    raise ValueError(f"MSKA sample record is missing {field!r}: {path}")
            sample_id = _sample_id(record["name"])
            shape = _keypoint_shape(record["keypoint"])
            if len(shape) != 3 or shape[1:] != (133, 3):
                raise ValueError(f"{sample_id}: expected keypoints [T,133,3], got {shape}")
            declared = int(record["num_frames"])
            if declared != shape[0]:
                raise ValueError(
                    f"{sample_id}: num_frames={declared} does not match keypoints T={shape[0]}"
                )
            if sample_id in indexed:
                raise ValueError(f"duplicate MSKA sample id across annotations: {sample_id}")
            indexed[sample_id] = record
    return indexed


def load_global_index(path: str | Path) -> dict[str, dict[str, Any]]:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"CSL-Daily global index not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise TypeError("global_index.json must contain an object keyed by sample id")
    return payload


def select_sample_ids(
    global_index: Mapping[str, Mapping[str, Any]],
    subset: str,
    *,
    limit: int | None = None,
) -> list[str]:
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


def validate_sample_alignment(
    sample_id: str,
    annotation: Mapping[str, Any],
    skeleton_path: str | Path,
) -> dict[str, int]:
    skeleton_path = Path(skeleton_path).resolve()
    if not skeleton_path.is_file():
        raise FileNotFoundError(f"student skeleton missing for {sample_id}: {skeleton_path}")
    skeleton = np.load(skeleton_path, mmap_mode="r", allow_pickle=False)
    if skeleton.ndim != 3:
        raise ValueError(f"{sample_id}: student skeleton must be [T,V,C], got {skeleton.shape}")
    raw_frames = int(_keypoint_shape(annotation["keypoint"])[0])
    if int(skeleton.shape[0]) != raw_frames:
        raise ValueError(
            f"{sample_id}: raw frame length differs between MSKA keypoints "
            f"({raw_frames}) and student skeleton ({skeleton.shape[0]})"
        )
    output_steps = student_output_length(raw_frames)
    return {
        "raw_frames": raw_frames,
        "student_output_steps": output_steps,
        "teacher_output_steps": output_steps,
    }


def create_dual_cache(root: str | Path) -> dict[str, dict[str, Path]]:
    root = Path(root).resolve()
    if root.exists():
        raise FileExistsError(f"Cache root already exists; refusing reuse: {root}")
    root.mkdir(parents=True, exist_ok=False)
    return {
        "hand": create_fresh_cache(root / "hand"),
        "fused": create_fresh_cache(root / "fused"),
    }


def make_manifest(
    *,
    checkpoint_path: str | Path,
    teacher_root: str | Path,
    config_path: str | Path,
    teacher_gloss_path: str | Path,
    student_gloss_path: str | Path,
    annotation_paths: Sequence[str | Path],
    global_index_path: str | Path,
    student_skeleton_root: str | Path,
    split_counts: Mapping[str, int],
    subset: str,
    sample_ids: Sequence[str],
    command: Sequence[str],
    precision: str,
    source_commit: str,
    code_provenance: Mapping[str, Any],
    branch: str,
    temporal_lengths: Mapping[str, Mapping[str, int]],
    student_num_classes: int = STUDENT_NUM_CLASSES,
    student_blank_id: int = STUDENT_BLANK_ID,
    limited: bool = False,
) -> dict[str, Any]:
    if branch not in BRANCH_OUTPUT_NAMES:
        raise ValueError(f"unsupported MSKA branch: {branch}")
    checkpoint_path = Path(checkpoint_path).resolve()
    teacher_root = Path(teacher_root).resolve()
    config_path = Path(config_path).resolve()
    teacher_gloss_path = Path(teacher_gloss_path).resolve()
    student_gloss_path = Path(student_gloss_path).resolve()
    global_index_path = Path(global_index_path).resolve()
    student_skeleton_root = Path(student_skeleton_root).resolve()
    resolved_annotations = [Path(path).resolve() for path in annotation_paths]
    for label, path in (
        ("MSKA config", config_path),
        ("MSKA gloss vocabulary", teacher_gloss_path),
        ("student gloss vocabulary", student_gloss_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
    for path in resolved_annotations:
        if not path.is_file():
            raise FileNotFoundError(f"MSKA annotation not found: {path}")
    if not global_index_path.is_file():
        raise FileNotFoundError(f"CSL-Daily global index not found: {global_index_path}")
    if not student_skeleton_root.is_dir():
        raise FileNotFoundError(f"student skeleton directory not found: {student_skeleton_root}")
    manifest = build_manifest(
        checkpoint_path=checkpoint_path,
        code_commit=str(code_provenance.get("commit", "unknown")),
        code_branch=str(code_provenance.get("branch", "unknown")),
        code_dirty=bool(code_provenance.get("dirty", False)),
        preprocessing={
            "input": "mp4-derived-coco-wholebody-hrnet-w48",
            "keypoint_layout": ["T", 133, 3],
            "image_size": [OFFICIAL_IMAGE_SIZE, OFFICIAL_IMAGE_SIZE],
            "normalization": "x/512; (512-y)/512; xy=(xy-0.5)/0.5; confidence unchanged",
            "temporal_stride": TEMPORAL_STRIDE,
            "max_chunk_frames": OFFICIAL_MAX_FRAMES,
            "chunking": "contiguous <=400-frame chunks; last-frame replication per chunk",
            "temporal_alignment": "exact-ceil(T/4)",
        },
        output_branch=BRANCH_OUTPUT_NAMES[branch],
        subset=subset,
        sample_ids=sample_ids,
        command=command,
    )
    manifest.update(
        {
            "limited": bool(limited),
            "teacher": {
                "family": "mska-slr",
                "source_root": str(teacher_root),
                "source_commit": str(source_commit),
                "architecture": "DSTA-Net + four VisualHead branches",
                "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
                "gloss_dict": {
                    "path": str(teacher_gloss_path),
                    "sha256": sha256_file(teacher_gloss_path),
                },
                "gloss_vocab": {
                    "path": str(student_gloss_path),
                    "sha256": sha256_file(student_gloss_path),
                },
                "annotations": [
                    {"path": str(path), "sha256": sha256_file(path)}
                    for path in resolved_annotations
                ],
            },
            "output": {
                "dtype": "float16" if precision == "fp16" else "float32",
                "feature_shape": ["T", FEATURE_DIM],
                "feature_dim": FEATURE_DIM,
                "logit_shape": ["T", int(student_num_classes)],
                "num_classes": int(student_num_classes),
                "blank_id": int(student_blank_id),
                "teacher_blank_id": 0,
                "unmapped_student_class_fill": DEFAULT_FILL_VALUE,
            },
            "dataset": {
                "name": "CSL-Daily",
                "global_index": {
                    "path": str(global_index_path),
                    "sha256": sha256_file(global_index_path),
                },
                "student_skeleton_root": str(student_skeleton_root),
                "split_counts": {key: int(value) for key, value in split_counts.items()},
                "total_count": int(sum(split_counts.values())),
            },
            "temporal_lengths": {key: dict(value) for key, value in temporal_lengths.items()},
            "tensor_records": {},
        }
    )
    return manifest


def validate_extracted_arrays(
    features: np.ndarray,
    logits: np.ndarray,
    *,
    sample_id: str,
    expected_time: int,
) -> None:
    features = np.asarray(features)
    logits = np.asarray(logits)
    if features.shape != (int(expected_time), FEATURE_DIM):
        raise ValueError(
            f"{sample_id}: feature time/shape mismatch; expected "
            f"({expected_time},{FEATURE_DIM}), got {features.shape}"
        )
    if logits.shape != (int(expected_time), STUDENT_NUM_CLASSES):
        raise ValueError(
            f"{sample_id}: logit time/shape mismatch; expected "
            f"({expected_time},{STUDENT_NUM_CLASSES}), got {logits.shape}"
        )
    if not np.isfinite(features).all() or not np.isfinite(logits).all():
        raise ValueError(f"{sample_id}: MSKA output contains NaN or infinity")


def run_extraction(args: argparse.Namespace) -> Path:
    teacher_root = _project_path(args.teacher_root)
    checkpoint = _project_path(args.checkpoint)
    config = (
        _teacher_path(args.config, teacher_root)
        if args.config is not None
        else (teacher_root / "configs" / "csl-daily_s2g.yaml").resolve()
    )
    data_root = _teacher_path(args.mska_data_root, teacher_root)
    teacher_gloss = (
        _teacher_path(args.teacher_gloss_vocab, teacher_root)
        if args.teacher_gloss_vocab is not None
        else (data_root / "gloss2ids.pkl").resolve()
    )
    student_gloss = _project_path(args.student_gloss_vocab)
    global_index_path = _project_path(args.global_index_path)
    skeleton_root = _project_path(args.student_skeleton_dir)
    output_root = _project_path(args.output_root)
    if output_root.exists():
        raise FileExistsError(f"Cache root already exists; refusing reuse: {output_root}")

    subset_names = ("train", "dev", "test") if args.subset == "all" else (args.subset,)
    annotation_paths = [(data_root / f"CSL-Daily.{name}").resolve() for name in subset_names]
    for label, path, kind in (
        ("MSKA checkout", teacher_root, "dir"),
        ("MSKA checkpoint", checkpoint, "file"),
        ("MSKA config", config, "file"),
        ("MSKA gloss vocabulary", teacher_gloss, "file"),
        ("student gloss vocabulary", student_gloss, "file"),
        ("student skeleton directory", skeleton_root, "dir"),
    ):
        exists = path.is_dir() if kind == "dir" else path.is_file()
        if not exists:
            raise FileNotFoundError(f"{label} not found: {path}")

    global_index = load_global_index(global_index_path)
    split_counts = validate_mska_global_index(global_index)
    sample_ids = select_sample_ids(global_index, args.subset, limit=args.limit)
    selected_set = set(sample_ids)
    temporal_lengths: dict[str, dict[str, int]] = {}
    # Official split pickles contain all keypoint tensors and can be several GB.
    # Validate one split at a time so --subset all never retains three archives.
    for split_name, annotation_path in zip(subset_names, annotation_paths):
        annotations = load_mska_annotations([annotation_path])
        split_ids = [
            sample_id
            for sample_id in sample_ids
            if sample_id in selected_set and global_index[sample_id].get("subset") == split_name
        ]
        missing = [sample_id for sample_id in split_ids if sample_id not in annotations]
        if missing:
            raise RuntimeError(
                f"MSKA {split_name} annotation is missing {len(missing)} selected samples; "
                f"first={missing[0]}"
            )
        for sample_id in split_ids:
            temporal_lengths[sample_id] = validate_sample_alignment(
                sample_id,
                annotations[sample_id],
                skeleton_root / f"{sample_id}.npy",
            )
        del annotations
    if set(temporal_lengths) != selected_set:
        missing = sorted(selected_set - set(temporal_lengths))
        raise RuntimeError(
            f"MSKA split routing did not validate {len(missing)} samples; first={missing[0]}"
        )
    try:
        code = git_provenance(PROJECT_ROOT)
    except Exception:
        code = {"commit": "unknown", "branch": "unknown", "dirty": True}

    teacher = MSKATeacher(
        teacher_root=teacher_root,
        checkpoint_path=checkpoint,
        config_path=config,
        teacher_gloss_path=teacher_gloss,
        student_gloss_path=student_gloss,
        device=args.device,
        precision=args.precision,
        student_num_classes=STUDENT_NUM_CLASSES,
        student_blank_id=STUDENT_BLANK_ID,
    )
    cache_paths = create_dual_cache(output_root)
    manifests: dict[str, dict[str, Any]] = {}
    manifest_paths: dict[str, Path] = {}
    for branch in BRANCH_OUTPUT_NAMES:
        manifest = make_manifest(
            checkpoint_path=checkpoint,
            teacher_root=teacher_root,
            config_path=config,
            teacher_gloss_path=teacher_gloss,
            student_gloss_path=student_gloss,
            annotation_paths=annotation_paths,
            global_index_path=global_index_path,
            student_skeleton_root=skeleton_root,
            split_counts=split_counts,
            subset=args.subset,
            sample_ids=sample_ids,
            command=[sys.executable, *sys.argv],
            precision=args.precision,
            source_commit=mska_source_commit(teacher_root),
            code_provenance=code,
            branch=branch,
            temporal_lengths=temporal_lengths,
            student_num_classes=STUDENT_NUM_CLASSES,
            student_blank_id=STUDENT_BLANK_ID,
            limited=args.limit is not None,
        )
        manifest["teacher"]["class_mapping"] = teacher.class_mapping.teacher_to_student.tolist()
        path = cache_paths[branch]["root"] / "manifest.json"
        atomic_write_json(path, manifest)
        manifests[branch] = manifest
        manifest_paths[branch] = path

    try:
        position = 0
        for split_name, annotation_path in zip(subset_names, annotation_paths):
            annotations = load_mska_annotations([annotation_path])
            split_ids = sorted(
                sample_id
                for sample_id in sample_ids
                if global_index[sample_id].get("subset") == split_name
            )
            for sample_id in split_ids:
                position += 1
                hand_logits, fused_logits, features = teacher.extract_keypoints(
                    annotations[sample_id]["keypoint"]
                )
                expected_time = temporal_lengths[sample_id]["student_output_steps"]
                validate_extracted_arrays(
                    features,
                    hand_logits,
                    sample_id=sample_id,
                    expected_time=expected_time,
                )
                validate_extracted_arrays(
                    features,
                    fused_logits,
                    sample_id=sample_id,
                    expected_time=expected_time,
                )
                for branch, logits in (("hand", hand_logits), ("fused", fused_logits)):
                    feature_path = cache_paths[branch]["features"] / f"{sample_id}.npy"
                    logit_path = cache_paths[branch]["logits"] / f"{sample_id}.npy"
                    atomic_save_npy(feature_path, features)
                    atomic_save_npy(logit_path, logits)
                    manifests[branch]["tensor_records"][sample_id] = {
                        "features": {
                            "shape": list(features.shape),
                            "dtype": str(features.dtype),
                            "sha256": sha256_file(feature_path),
                        },
                        "logits": {
                            "shape": list(logits.shape),
                            "dtype": str(logits.dtype),
                            "sha256": sha256_file(logit_path),
                        },
                    }
                if args.log_every and (
                    position == 1
                    or position % args.log_every == 0
                    or position == len(sample_ids)
                ):
                    print(
                        f"[{position}/{len(sample_ids)}] {sample_id}: "
                        f"features={features.shape} hand={hand_logits.shape} "
                        f"fused={fused_logits.shape}",
                        flush=True,
                    )
            del annotations
        for branch, manifest in manifests.items():
            manifest["status"] = "complete"
            manifest["completed_sample_count"] = len(sample_ids)
            atomic_write_json(manifest_paths[branch], manifest)
    except Exception as error:
        for branch, manifest in manifests.items():
            manifest["status"] = "failed"
            manifest["error"] = f"{type(error).__name__}: {error}"
            atomic_write_json(manifest_paths[branch], manifest)
        raise
    return output_root


def main() -> int:
    args = build_parser().parse_args()
    try:
        output = run_extraction(args)
    except Exception:
        traceback.print_exc()
        return 1
    print(f"MSKA dual cache complete: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
