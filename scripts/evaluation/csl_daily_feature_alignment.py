"""Compare Android MediaPipe 77-point features with desktop CSL-Daily features."""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Mapping, Sequence

import numpy as np


SRTF_HEADER = struct.Struct("<4sIII")
SRTF_MAGIC = b"SRTF"
SRTF_VERSION = 1
POINT_COUNT = 77
PARTS = {
    "body": slice(0, 9),
    "left_hand": slice(9, 30),
    "right_hand": slice(30, 51),
    "face": slice(51, 77),
}


def read_srtf(path: Path) -> np.ndarray:
    """Read an SRTF file and return float32 values in `[T,77,3]` order."""
    payload = Path(path).read_bytes()
    if len(payload) < SRTF_HEADER.size:
        raise ValueError(f"truncated SRTF header: {path}")
    magic, version, frame_count, point_count = SRTF_HEADER.unpack_from(payload)
    if magic != SRTF_MAGIC:
        raise ValueError(f"invalid SRTF magic: {path}")
    if version != SRTF_VERSION:
        raise ValueError(f"unsupported SRTF version: {version}")
    if frame_count <= 0 or point_count != POINT_COUNT:
        raise ValueError(
            f"invalid SRTF shape: frames={frame_count}, points={point_count}"
        )
    expected_bytes = SRTF_HEADER.size + 3 * frame_count * point_count * 4
    if len(payload) != expected_bytes:
        raise ValueError(
            f"invalid SRTF payload size: expected {expected_bytes}, got {len(payload)}"
        )
    channel_first = np.frombuffer(
        payload, dtype="<f4", offset=SRTF_HEADER.size
    ).reshape(3, frame_count, point_count)
    return np.ascontiguousarray(channel_first.transpose(1, 2, 0))


def _desktop_joints(path: Path) -> np.ndarray:
    values = np.load(path, allow_pickle=False)
    if values.ndim != 3 or values.shape[1] != POINT_COUNT or values.shape[2] < 3:
        raise ValueError(f"expected desktop features [T,77,C>=3], got {values.shape}")
    if values.shape[0] <= 0:
        raise ValueError("desktop feature sequence is empty")
    return np.ascontiguousarray(values[:, :, :3], dtype=np.float32)


def _time_normalize(values: np.ndarray, frame_count: int) -> np.ndarray:
    if values.shape[0] == frame_count:
        return values.astype(np.float32, copy=True)
    source_time = np.linspace(0.0, 1.0, values.shape[0])
    target_time = np.linspace(0.0, 1.0, frame_count)
    flattened = values.reshape(values.shape[0], -1)
    output = np.empty((frame_count, flattened.shape[1]), dtype=np.float32)
    for index in range(flattened.shape[1]):
        output[:, index] = np.interp(target_time, source_time, flattened[:, index])
    return output.reshape(frame_count, POINT_COUNT, 3)


def _valid_frames(values: np.ndarray) -> np.ndarray:
    return np.any(values != 0.0, axis=(1, 2))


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


def compare_feature_pair(android_srtf: Path, offline_npy: Path) -> dict[str, object]:
    """Compare one Android sequence with the matching desktop extraction."""
    android = read_srtf(android_srtf)
    offline = _desktop_joints(offline_npy)
    common_frames = max(android.shape[0], offline.shape[0])
    android_aligned = _time_normalize(android, common_frames)
    offline_aligned = _time_normalize(offline, common_frames)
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
            }
        )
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
        "parts": part_reports,
        "overall": overall,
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
        raw = compare_feature_pair(Path(pair["raw"]), Path(pair["offline"]))
        model = compare_feature_pair(Path(pair["model"]), Path(pair["offline"]))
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
