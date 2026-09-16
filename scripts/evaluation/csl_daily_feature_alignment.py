"""Compare Android MediaPipe 77-point features with desktop CSL-Daily features."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import struct
from typing import Mapping, Sequence

import numpy as np


SRTF_HEADER = struct.Struct("<4sIII")
SRTF_MAGIC = b"SRTF"
SRTF_VERSIONS = {1, 2}
POINT_COUNT = 77
PARTS = {
    "body": slice(0, 9),
    "left_hand": slice(9, 30),
    "right_hand": slice(30, 51),
    "face": slice(51, 77),
}


def streaming_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_srtf_timed(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Read legacy v1 or timestamped v2 SRTF data."""
    path = Path(path)
    payload = path.read_bytes()
    if len(payload) < SRTF_HEADER.size:
        raise ValueError(f"truncated SRTF header: {path}")
    magic, version, frame_count, point_count = SRTF_HEADER.unpack_from(payload)
    if magic != SRTF_MAGIC:
        raise ValueError(f"invalid SRTF magic: {path}")
    if version not in SRTF_VERSIONS:
        raise ValueError(f"unsupported SRTF version: {version}")
    if frame_count <= 0 or point_count != POINT_COUNT:
        raise ValueError(
            f"invalid SRTF shape: frames={frame_count}, points={point_count}"
        )
    timestamp_bytes = frame_count * 8 if version == 2 else 0
    expected_bytes = (
        SRTF_HEADER.size + timestamp_bytes + 3 * frame_count * point_count * 4
    )
    if len(payload) != expected_bytes:
        raise ValueError(
            f"invalid SRTF payload size: expected {expected_bytes}, got {len(payload)}"
        )
    timestamps = None
    if version == 2:
        timestamps = np.frombuffer(
            payload, dtype="<i8", count=frame_count, offset=SRTF_HEADER.size
        ).copy()
        if np.any(timestamps < 0) or np.any(np.diff(timestamps) <= 0):
            raise ValueError("SRTF presentation timestamps must be strictly increasing")
    channel_first = np.frombuffer(
        payload,
        dtype="<f4",
        offset=SRTF_HEADER.size + timestamp_bytes,
    ).reshape(3, frame_count, point_count)
    return np.ascontiguousarray(channel_first.transpose(1, 2, 0)), timestamps


def read_srtf(path: Path) -> np.ndarray:
    """Read an SRTF file and return float32 values in `[T,77,3]` order."""
    return _read_srtf_timed(path)[0]


def _desktop_joints(path: Path) -> np.ndarray:
    values = np.load(path, allow_pickle=False)
    if values.ndim != 3 or values.shape[1] != POINT_COUNT or values.shape[2] < 3:
        raise ValueError(f"expected desktop features [T,77,C>=3], got {values.shape}")
    if values.shape[0] <= 0:
        raise ValueError("desktop feature sequence is empty")
    return np.ascontiguousarray(values[:, :, :3], dtype=np.float32)


def _timestamps(value: object, frame_count: int, name: str) -> np.ndarray:
    if isinstance(value, (str, Path)):
        path = Path(value)
        if path.suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("frame_count") != frame_count:
                raise ValueError(f"{name} timestamp sidecar frame count mismatch")
            source = Path(str(payload.get("source_video", "")))
            expected_hash = payload.get("source_video_sha256")
            if not source.is_file() or not isinstance(expected_hash, str):
                raise ValueError(f"{name} timestamp sidecar source identity is missing")
            digest = streaming_sha256(source)
            if digest != expected_hash:
                raise ValueError(f"{name} timestamp sidecar source hash mismatch")
            values = payload.get("timestamps_us")
        else:
            values = np.load(path, allow_pickle=False)
    else:
        values = np.asarray(value)
    values = np.asarray(values, dtype=np.int64)
    if values.shape != (frame_count,):
        raise ValueError(f"{name} timestamps must have shape [{frame_count}]")
    if np.any(values < 0) or np.any(np.diff(values) <= 0):
        raise ValueError(f"{name} timestamps must be strictly increasing")
    return values


def _align_by_timestamps(
    android_timestamps: np.ndarray,
    offline_timestamps: np.ndarray,
    max_delta_us: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if max_delta_us is None:
        intervals = np.concatenate(
            [np.diff(android_timestamps), np.diff(offline_timestamps)]
        )
        max_delta_us = int(np.median(intervals) / 2) if intervals.size else 0
    if max_delta_us < 0:
        raise ValueError("max_timestamp_delta_us must be non-negative")
    android_indices: list[int] = []
    offline_indices: list[int] = []
    deltas: list[int] = []
    minimum_offline_index = 0
    for android_index, timestamp in enumerate(android_timestamps):
        insertion = int(np.searchsorted(offline_timestamps, timestamp))
        candidates = {
            insertion - 1,
            insertion,
        }
        candidates = {
            index
            for index in candidates
            if minimum_offline_index <= index < len(offline_timestamps)
        }
        if not candidates:
            continue
        offline_index = min(
            candidates,
            key=lambda index: (abs(int(offline_timestamps[index]) - int(timestamp)), index),
        )
        delta = abs(int(offline_timestamps[offline_index]) - int(timestamp))
        if delta > max_delta_us:
            continue
        android_indices.append(android_index)
        offline_indices.append(offline_index)
        deltas.append(delta)
        minimum_offline_index = offline_index + 1
    if not android_indices:
        raise ValueError("source presentation timestamps have no aligned frames")
    return (
        np.asarray(android_indices, dtype=np.int64),
        np.asarray(offline_indices, dtype=np.int64),
        np.asarray(deltas, dtype=np.int64),
    )


def _valid_frames(values: np.ndarray) -> np.ndarray:
    return np.any(values != 0.0, axis=(1, 2))


def _validity_metrics(android: np.ndarray, offline: np.ndarray) -> dict[str, float | int]:
    true_positive = int(np.count_nonzero(android & offline))
    false_positive = int(np.count_nonzero(android & ~offline))
    false_negative = int(np.count_nonzero(~android & offline))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "valid_frame_true_positive": true_positive,
        "valid_frame_false_positive": false_positive,
        "valid_frame_false_negative": false_negative,
        "valid_frame_precision": float(precision),
        "valid_frame_recall": float(recall),
        "valid_frame_f1": float(f1),
    }


def _dropout_runs(android_valid: np.ndarray, offline_valid: np.ndarray) -> list[int]:
    runs: list[int] = []
    length = 0
    started_at = -1
    for index, dropout in enumerate((~android_valid & offline_valid).tolist()):
        if dropout:
            if length == 0:
                started_at = index
            length += 1
        elif length:
            if started_at > 0:
                runs.append(length)
            length = 0
            started_at = -1
    # An open run at end-of-clip is edge missingness, not an internal dropout.
    return runs


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    left_flat = np.asarray(left, dtype=np.float64).reshape(-1)
    right_flat = np.asarray(right, dtype=np.float64).reshape(-1)
    if left_flat.size == 0:
        return 0.0
    left_centered = left_flat - left_flat.mean()
    right_centered = right_flat - right_flat.mean()
    denominator = float(np.linalg.norm(left_centered) * np.linalg.norm(right_centered))
    if denominator == 0.0:
        return 1.0 if np.array_equal(left_flat, right_flat) else 0.0
    return float(np.clip(np.dot(left_centered, right_centered) / denominator, -1.0, 1.0))


def _swap_events(android: np.ndarray, offline: np.ndarray) -> int:
    states: list[bool] = []
    for android_frame, offline_frame in zip(android, offline):
        hands = (
            android_frame[9:30],
            android_frame[30:51],
            offline_frame[9:30],
            offline_frame[30:51],
        )
        if not all(np.any(hand != 0.0) for hand in hands):
            continue
        direct = np.mean(np.abs(hands[0] - hands[2])) + np.mean(np.abs(hands[1] - hands[3]))
        crossed = np.mean(np.abs(hands[0] - hands[3])) + np.mean(np.abs(hands[1] - hands[2]))
        states.append(bool(crossed < direct))
    if not states:
        return 0
    return int(states[0]) + sum(left != right for left, right in zip(states, states[1:]))


def _normalized_wrist_error(android: np.ndarray, offline: np.ndarray) -> float:
    errors: list[float] = []
    for android_frame, offline_frame in zip(android, offline):
        shoulder_width = float(np.linalg.norm(offline_frame[1] - offline_frame[2]))
        if shoulder_width <= 0.0:
            continue
        for wrist in (9, 30):
            if np.any(android_frame[wrist] != 0.0) and np.any(offline_frame[wrist] != 0.0):
                errors.append(
                    float(np.linalg.norm(android_frame[wrist] - offline_frame[wrist]))
                    / shoulder_width
                )
    return float(np.mean(errors)) if errors else 0.0


def _per_joint_metrics(android: np.ndarray, offline: np.ndarray) -> list[dict[str, float | int]]:
    result: list[dict[str, float | int]] = []
    for joint in range(POINT_COUNT):
        valid = np.any(android[:, joint] != 0.0, axis=1) & np.any(
            offline[:, joint] != 0.0, axis=1
        )
        metrics = _coordinate_metrics(android[valid, joint], offline[valid, joint])
        result.append(
            {
                "joint_index": joint,
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "compared_frames": int(np.count_nonzero(valid)),
            }
        )
    return result


def _coordinate_metrics(android: np.ndarray, offline: np.ndarray) -> dict[str, float | int]:
    if android.size == 0:
        return {
            "mae": 0.0,
            "rmse": 0.0,
            "cosine_similarity": 0.0,
            "valid_coordinate_count": 0,
        }
    difference = android.astype(np.float64) - offline.astype(np.float64)
    android_flat = android.astype(np.float64).reshape(-1)
    offline_flat = offline.astype(np.float64).reshape(-1)
    denominator = float(np.linalg.norm(android_flat) * np.linalg.norm(offline_flat))
    if denominator == 0.0:
        cosine = 1.0 if np.array_equal(android_flat, offline_flat) else 0.0
    else:
        cosine = float(
            np.clip(np.dot(android_flat, offline_flat) / denominator, -1.0, 1.0)
        )
    return {
        "mae": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(np.square(difference)))),
        "cosine_similarity": cosine,
        "valid_coordinate_count": int(android_flat.size),
    }


def compare_feature_pair(
    android_srtf: Path,
    offline_npy: Path,
    *,
    offline_timestamps_us: object | None = None,
    android_timestamps_us: object | None = None,
    max_timestamp_delta_us: int | None = None,
) -> dict[str, object]:
    """Compare one Android sequence with the matching desktop extraction."""
    android, embedded_android_timestamps = _read_srtf_timed(android_srtf)
    offline = _desktop_joints(offline_npy)
    android_timestamps = embedded_android_timestamps
    if android_timestamps_us is not None:
        android_timestamps = _timestamps(
            android_timestamps_us, android.shape[0], "Android"
        )
    if offline_timestamps_us is None:
        for candidate in (
            Path(offline_npy).with_suffix(".timestamps.json"),
            Path(offline_npy).with_suffix(".timestamps.npy"),
        ):
            if candidate.is_file():
                offline_timestamps_us = candidate
                break
    offline_timestamps = (
        _timestamps(offline_timestamps_us, offline.shape[0], "offline")
        if offline_timestamps_us is not None
        else None
    )
    if android_timestamps is None or offline_timestamps is None:
        raise ValueError("both Android and offline source presentation timestamps are required")
    android_indices, offline_indices, timestamp_deltas = _align_by_timestamps(
        android_timestamps, offline_timestamps, max_timestamp_delta_us
    )
    android_aligned = android[android_indices]
    offline_aligned = offline[offline_indices]
    part_reports: dict[str, dict[str, float | int]] = {}
    compared_android: list[np.ndarray] = []
    compared_offline: list[np.ndarray] = []
    for name, part in PARTS.items():
        android_part = android_aligned[:, part, :]
        offline_part = offline_aligned[:, part, :]
        android_valid = _valid_frames(android_part)
        offline_valid = _valid_frames(offline_part)
        common_valid = android_valid & offline_valid
        metrics = _coordinate_metrics(
            android_part[common_valid],
            offline_part[common_valid],
        )
        metrics.update(
            {
                "android_missing_rate": float(
                    1.0 - np.mean(_valid_frames(android[:, part, :]))
                ),
                "offline_missing_rate": float(
                    1.0 - np.mean(_valid_frames(offline[:, part, :]))
                ),
                "compared_frames": int(np.count_nonzero(common_valid)),
                "dropout_run_lengths": _dropout_runs(
                    android_valid, offline_valid
                ),
            }
        )
        metrics.update(_validity_metrics(android_valid, offline_valid))
        part_reports[name] = metrics
        if np.any(common_valid):
            compared_android.append(android_part[common_valid])
            compared_offline.append(offline_part[common_valid])
    overall = _coordinate_metrics(
        np.concatenate([values.reshape(-1) for values in compared_android])
        if compared_android
        else np.empty(0),
        np.concatenate([values.reshape(-1) for values in compared_offline])
        if compared_offline
        else np.empty(0),
    )
    return {
        "android_frames": int(android.shape[0]),
        "offline_frames": int(offline.shape[0]),
        "frame_count_difference": int(android.shape[0] - offline.shape[0]),
        "aligned_frames": int(android_aligned.shape[0]),
        "timestamp_alignment": {
            "android_indices": android_indices.tolist(),
            "offline_indices": offline_indices.tolist(),
            "absolute_delta_us": timestamp_deltas.tolist(),
            "max_absolute_delta_us": int(timestamp_deltas.max()),
        },
        "parts": part_reports,
        "overall": overall,
        "swap_events": _swap_events(android_aligned, offline_aligned),
        "wrist_error_normalized_by_shoulder_width": _normalized_wrist_error(
            android_aligned, offline_aligned
        ),
        "per_joint": _per_joint_metrics(android_aligned, offline_aligned),
        "motion_correlation": _correlation(
            np.diff(android_aligned, axis=0), np.diff(offline_aligned, axis=0)
        ),
    }


def summarize_feature_alignment(
    pairs: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Summarize raw and model-ready alignment for a set of sample paths."""
    if not pairs:
        raise ValueError("feature alignment requires at least one sample")
    samples: list[dict[str, object]] = []
    for pair in pairs:
        sample_id = str(pair["sample_id"])
        timestamps = pair.get("offline_timestamps_us")
        tolerance = pair.get("max_timestamp_delta_us")
        raw = compare_feature_pair(
            Path(pair["raw"]),
            Path(pair["offline"]),
            offline_timestamps_us=timestamps,
            max_timestamp_delta_us=tolerance,
        )
        model = compare_feature_pair(
            Path(pair["model"]),
            Path(pair["offline"]),
            offline_timestamps_us=timestamps,
            max_timestamp_delta_us=tolerance,
        )
        samples.append({"sample_id": sample_id, "raw": raw, "model": model})

    summary: dict[str, dict[str, float]] = {}
    for kind in ("raw", "model"):
        overall = [sample[kind]["overall"] for sample in samples]
        summary[kind] = {
            "mae": float(np.mean([item["mae"] for item in overall])),
            "rmse": float(np.mean([item["rmse"] for item in overall])),
            "cosine_similarity": float(
                np.mean([item["cosine_similarity"] for item in overall])
            ),
        }
    return {"total_samples": len(samples), "summary": summary, "samples": samples}
