import hashlib
import json
import struct

import numpy as np
import pytest

from scripts.evaluation.csl_daily_feature_alignment import (
    _dropout_runs,
    compare_feature_pair,
    read_srtf,
    summarize_feature_alignment,
)


def test_dropout_runs_exclude_leading_and_trailing_missing_regions():
    offline = np.ones(7, dtype=bool)
    android = np.asarray([False, False, True, False, False, True, False])

    assert _dropout_runs(android, offline) == [2]


def write_android_srtf(path, frames, timestamps_us=None):
    channel_first = np.asarray(frames, dtype="<f4").transpose(2, 0, 1)
    version = 2 if timestamps_us is not None else 1
    timestamp_payload = (
        np.asarray(timestamps_us, dtype="<i8").tobytes() if timestamps_us is not None else b""
    )
    path.write_bytes(
        struct.pack("<4sIII", b"SRTF", version, len(frames), 77)
        + timestamp_payload
        + channel_first.tobytes()
    )


def test_read_srtf_returns_time_node_channel_layout(tmp_path):
    frames = np.arange(2 * 77 * 3, dtype=np.float32).reshape(2, 77, 3)
    path = tmp_path / "android.srtf"
    write_android_srtf(path, frames)

    decoded = read_srtf(path)

    np.testing.assert_array_equal(decoded, frames)


def test_compare_feature_pair_reports_per_part_missing_and_coordinate_error(tmp_path):
    offline = np.ones((2, 77, 9), dtype=np.float32)
    android = offline[:, :, :3].copy()
    android[1, 9:30] = 0.0
    offline_path = tmp_path / "sample.npy"
    android_path = tmp_path / "sample.srtf"
    np.save(offline_path, offline)
    write_android_srtf(android_path, android, timestamps_us=[0, 1_000])
    np.save(tmp_path / "sample.timestamps.npy", np.asarray([0, 1_000], dtype=np.int64))

    report = compare_feature_pair(android_path, offline_path)

    assert report["android_frames"] == 2
    assert report["offline_frames"] == 2
    assert report["frame_count_difference"] == 0
    assert report["parts"]["left_hand"]["android_missing_rate"] == 0.5
    assert report["parts"]["left_hand"]["offline_missing_rate"] == 0.0
    assert report["parts"]["left_hand"]["mae"] == 0.0
    assert report["overall"]["mae"] == 0.0
    assert report["overall"]["cosine_similarity"] == 1.0


def test_alignment_summary_keeps_raw_and_model_ready_diagnostics(tmp_path):
    offline = np.ones((2, 77, 9), dtype=np.float32)
    offline_path = tmp_path / "sample.npy"
    raw_path = tmp_path / "sample_raw.srtf"
    model_path = tmp_path / "sample_model.srtf"
    np.save(offline_path, offline)
    write_android_srtf(raw_path, offline[:, :, :3], timestamps_us=[0, 1_000])
    write_android_srtf(model_path, offline[:, :, :3], timestamps_us=[0, 1_000])
    np.save(tmp_path / "sample.timestamps.npy", np.asarray([0, 1_000], dtype=np.int64))

    report = summarize_feature_alignment(
        [
            {
                "sample_id": "sample",
                "raw": raw_path,
                "model": model_path,
                "offline": offline_path,
            }
        ]
    )

    assert report["total_samples"] == 1
    assert report["summary"]["raw"]["mae"] == 0.0
    assert report["summary"]["model"]["cosine_similarity"] == 1.0
    assert report["samples"][0]["sample_id"] == "sample"


def test_alignment_uses_source_pts_instead_of_normalized_duration(tmp_path):
    offline = np.zeros((3, 77, 9), dtype=np.float32)
    offline[:, :, :3] = np.asarray([1.0, 2.0, 3.0])[:, None, None]
    android = offline[[0, 2], :, :3]
    offline_path = tmp_path / "sample.npy"
    offline_pts_path = tmp_path / "sample.timestamps.npy"
    android_path = tmp_path / "sample.srtf"
    np.save(offline_path, offline)
    np.save(offline_pts_path, np.asarray([0, 1_000, 10_000], dtype=np.int64))
    write_android_srtf(android_path, android, timestamps_us=[0, 10_000])

    report = compare_feature_pair(
        android_path,
        offline_path,
        offline_timestamps_us=offline_pts_path,
        max_timestamp_delta_us=0,
    )

    assert report["aligned_frames"] == 2
    assert report["timestamp_alignment"]["android_indices"] == [0, 1]
    assert report["timestamp_alignment"]["offline_indices"] == [0, 2]
    assert report["overall"]["mae"] == 0.0


def test_alignment_accepts_hash_bound_json_timestamp_sidecar(tmp_path):
    offline = np.ones((2, 77, 9), dtype=np.float32)
    offline_path = tmp_path / "sample.npy"
    android_path = tmp_path / "sample.srtf"
    source_path = tmp_path / "sample.mp4"
    source_path.write_bytes(b"source-video")
    np.save(offline_path, offline)
    write_android_srtf(android_path, offline[:, :, :3], timestamps_us=[0, 1_000])
    (tmp_path / "sample.timestamps.json").write_text(
        json.dumps(
            {
                "frame_count": 2,
                "source_video": str(source_path),
                "source_video_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
                "timestamps_us": [0, 1_000],
            }
        ),
        encoding="utf-8",
    )

    report = compare_feature_pair(android_path, offline_path)

    assert report["aligned_frames"] == 2


def test_alignment_rejects_equal_length_features_without_real_source_pts(tmp_path):
    offline = np.ones((2, 77, 9), dtype=np.float32)
    android = offline[:, :, :3].copy()
    offline_path = tmp_path / "sample.npy"
    android_path = tmp_path / "sample.srtf"
    np.save(offline_path, offline)
    write_android_srtf(android_path, android)
    with pytest.raises(ValueError, match="source presentation timestamps"):
        compare_feature_pair(android_path, offline_path)


def test_alignment_reports_validity_dropout_swap_wrist_joint_and_motion_metrics(tmp_path):
    offline = np.ones((4, 77, 9), dtype=np.float32)
    offline[:, :, 2] = 0.0
    offline[:, 1, :3] = [0.0, 0.0, 0.0]
    offline[:, 2, :3] = [2.0, 0.0, 0.0]
    offline[:, 9, :3] = np.asarray([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
    offline[:, 30, :3] = np.asarray([[10, 0, 0], [11, 0, 0], [12, 0, 0], [13, 0, 0]])
    android = offline[:, :, :3].copy()
    android[1:3, 9:30] = 0.0
    android[3, 9:30] = offline[3, 30:51, :3]
    android[3, 30:51] = offline[3, 9:30, :3]
    offline_path = tmp_path / "sample.npy"
    android_path = tmp_path / "sample.srtf"
    np.save(offline_path, offline)
    write_android_srtf(android_path, android, timestamps_us=[0, 1_000, 2_000, 3_000])

    report = compare_feature_pair(
        android_path,
        offline_path,
        offline_timestamps_us=np.asarray([0, 1_000, 2_000, 3_000]),
        max_timestamp_delta_us=0,
    )

    left = report["parts"]["left_hand"]
    assert left["valid_frame_precision"] == 1.0
    assert left["valid_frame_recall"] == 0.5
    assert left["valid_frame_f1"] == pytest.approx(2 / 3)
    assert left["dropout_run_lengths"] == [2]
    assert report["swap_events"] == 1
    assert report["wrist_error_normalized_by_shoulder_width"] >= 0.0
    assert len(report["per_joint"]) == 77
    assert report["per_joint"][0]["mae"] == 0.0
    assert -1.0 <= report["motion_correlation"] <= 1.0
