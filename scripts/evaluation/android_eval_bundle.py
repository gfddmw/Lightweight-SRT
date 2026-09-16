"""Prepare bounded CSL-Daily batches for the Android evaluation runner."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Mapping, Sequence

import numpy as np

from scripts.evaluation.android_run_contract import (
    normalize_run_contract,
    require_available_evaluation_semantics,
    run_id,
    validate_evaluation_semantics,
    validate_run_contract,
)


SRTF_MAGIC = b"SRTF"
SRTF_VERSION = 1
HOLISTIC_POINT_COUNT = 77
VIDEO_SEQUENCE_MODES = {"endpoint", "whole_clip_aligned"}


@dataclass(frozen=True)
class EvaluationSample:
    sample_id: str
    reference: str
    source_path: Path


@dataclass(frozen=True)
class BatchTransfer:
    host_path: Path
    device_relative_path: str


@dataclass(frozen=True)
class PreparedBatch:
    manifest_path: Path
    transfers: tuple[BatchTransfer, ...]


def write_srtf(skeleton: np.ndarray, output: Path) -> Path:
    """Write joint channels from `[T,77,9]` as little-endian `[3,T,77]`."""
    array = np.asarray(skeleton)
    if array.ndim != 3 or array.shape[1:] != (HOLISTIC_POINT_COUNT, 9):
        raise ValueError(
            f"expected holistic skeleton [T,77,9], got {tuple(array.shape)}"
        )
    if array.shape[0] <= 0:
        raise ValueError("holistic skeleton must contain at least one frame")
    joints = np.ascontiguousarray(array[:, :, :3].transpose(2, 0, 1), dtype="<f4")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<4sIII",
        SRTF_MAGIC,
        SRTF_VERSION,
        int(array.shape[0]),
        HOLISTIC_POINT_COUNT,
    )
    with output.open("wb") as handle:
        handle.write(header)
        handle.write(joints.tobytes(order="C"))
    return output


def select_evaluation_samples(
    annotation_path: Path,
    source_dir: Path,
    *,
    split: str,
    suffix: str,
    limit: int | None = None,
) -> list[EvaluationSample]:
    """Select a deterministic, fully present subset from CSL-Daily annotations."""
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive when provided")
    annotation_path = Path(annotation_path)
    source_dir = Path(source_dir)
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    selected: list[EvaluationSample] = []
    missing: list[Path] = []
    for sample_id in sorted(annotations):
        metadata = annotations[sample_id]
        if metadata.get("split") != split:
            continue
        source_path = source_dir / f"{sample_id}{suffix}"
        if not source_path.is_file():
            missing.append(source_path)
            continue
        selected.append(
            EvaluationSample(
                sample_id=sample_id,
                reference=str(metadata.get("gloss", "")).strip(),
                source_path=source_path,
            )
        )
        if limit is not None and len(selected) >= limit:
            break
    if missing and (limit is None or len(selected) < limit):
        preview = ", ".join(str(path) for path in missing[:5])
        raise FileNotFoundError(f"missing evaluation inputs: {preview}")
    if not selected:
        raise ValueError(f"no samples found for split {split!r}")
    return selected


def prepare_batch(
    samples: Sequence[EvaluationSample],
    *,
    mode: str,
    destination: Path,
    target_fps: float = 15.0,
    video_sequence_mode: str = "endpoint",
    pose_interval: int = 3,
    face_interval: int = 5,
    hand_detection_confidence: float = 0.5,
    hand_presence_confidence: float | None = None,
    hand_tracking_confidence: float | None = None,
    front_end: str = "three_tasks",
    dump_features: bool = False,
    evaluation_semantics: str | None = None,
    run_contract: Mapping[str, object] | None = None,
) -> PreparedBatch:
    """Create a device manifest and a host-to-private-storage transfer list."""
    if mode not in {"features", "video"}:
        raise ValueError(f"unsupported evaluation mode: {mode}")
    if front_end not in {"three_tasks", "holistic_canary"}:
        raise ValueError(f"unsupported Android front end: {front_end}")
    if not samples:
        raise ValueError("cannot prepare an empty evaluation batch")
    if mode == "video" and not 10.0 <= target_fps <= 15.0:
        raise ValueError("video target FPS must be between 10 and 15")
    if mode == "video" and video_sequence_mode not in VIDEO_SEQUENCE_MODES:
        raise ValueError(
            f"unsupported video sequence mode: {video_sequence_mode}"
        )
    if mode == "video" and not 1 <= pose_interval <= 15:
        raise ValueError("video pose interval must be between 1 and 15")
    if mode == "video" and not 1 <= face_interval <= 15:
        raise ValueError("video face interval must be between 1 and 15")
    hand_presence_confidence = (
        hand_detection_confidence
        if hand_presence_confidence is None
        else hand_presence_confidence
    )
    hand_tracking_confidence = (
        hand_detection_confidence
        if hand_tracking_confidence is None
        else hand_tracking_confidence
    )
    for name, confidence in (
        ("detection", hand_detection_confidence),
        ("presence", hand_presence_confidence),
        ("tracking", hand_tracking_confidence),
    ):
        if mode == "video" and not 0.1 <= confidence <= 0.9:
            raise ValueError(f"video hand {name} confidence must be between 0.1 and 0.9")
    if evaluation_semantics is not None or run_contract is not None:
        validate_evaluation_semantics(
            mode=mode,
            evaluation_semantics=evaluation_semantics,
            sequence_mode=video_sequence_mode,
        )
    if evaluation_semantics is not None and run_contract is None:
        raise ValueError(
            "explicit evaluation semantics require an immutable run contract; "
            "legacy schema v1 cannot carry new P0 semantics"
        )
    if run_contract is not None:
        validate_run_contract(run_contract)
        assert evaluation_semantics is not None
        require_available_evaluation_semantics(evaluation_semantics)
        if run_contract["evaluation_semantics"] != evaluation_semantics:
            raise ValueError("run contract evaluation semantics do not match the batch")
        if str(run_contract.get("front_end", "three_tasks")) != front_end:
            raise ValueError("run contract front end does not match the batch")
        if float(run_contract["video_target_fps"]) != float(target_fps):
            raise ValueError("run contract video target FPS does not match the batch")
        scheduling = run_contract["scheduling"]
        assert isinstance(scheduling, Mapping)
        if scheduling.get("pose_interval") != pose_interval:
            raise ValueError("run contract pose interval does not match the batch")
        if scheduling.get("face_interval") != face_interval:
            raise ValueError("run contract face interval does not match the batch")
        if float(scheduling.get("hand_detection_confidence", float("nan"))) != float(
            hand_detection_confidence
        ):
            raise ValueError("run contract hand detection confidence does not match the batch")
        if float(scheduling.get("hand_presence_confidence", float("nan"))) != float(
            hand_presence_confidence
        ):
            raise ValueError("run contract hand presence confidence does not match the batch")
        if float(scheduling.get("hand_tracking_confidence", float("nan"))) != float(
            hand_tracking_confidence
        ):
            raise ValueError("run contract hand tracking confidence does not match the batch")
    destination = Path(destination)
    input_dir = destination / "inputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    transfers: list[BatchTransfer] = []
    manifest_samples: list[dict[str, str]] = []
    for index, sample in enumerate(samples):
        extension = ".srtf" if mode == "features" else ".mp4"
        relative = f"inputs/{index:06d}{extension}"
        if mode == "features":
            host_path = input_dir / f"{index:06d}.srtf"
            write_srtf(np.load(sample.source_path, allow_pickle=False), host_path)
        else:
            host_path = Path(sample.source_path)
            if not host_path.is_file():
                raise FileNotFoundError(host_path)
        transfers.append(BatchTransfer(host_path, relative))
        manifest_samples.append(
            {
                "sample_id": sample.sample_id,
                "reference": sample.reference,
                "input": relative,
            }
        )
    manifest_path = destination / "manifest.json"
    manifest: dict[str, object] = {
        "schema_version": 2 if run_contract is not None else 1,
        "mode": mode,
        "samples": manifest_samples,
    }
    if mode == "video":
        manifest["front_end"] = front_end
        manifest["target_fps"] = float(target_fps)
        manifest["video_sequence_mode"] = video_sequence_mode
        manifest["pose_interval"] = int(pose_interval)
        manifest["face_interval"] = int(face_interval)
        manifest["hand_detection_confidence"] = float(hand_detection_confidence)
        manifest["hand_presence_confidence"] = float(hand_presence_confidence)
        manifest["hand_tracking_confidence"] = float(hand_tracking_confidence)
        manifest["dump_features"] = bool(dump_features)
        if evaluation_semantics is not None:
            manifest["evaluation_semantics"] = evaluation_semantics
        if run_contract is not None:
            manifest["run_contract"] = normalize_run_contract(run_contract)
            manifest["run_id"] = run_id(run_contract)
    manifest_path.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return PreparedBatch(manifest_path, tuple(transfers))
