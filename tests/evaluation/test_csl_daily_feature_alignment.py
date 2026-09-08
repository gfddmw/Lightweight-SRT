import struct

import numpy as np

from scripts.evaluation.csl_daily_feature_alignment import (
    compare_feature_pair,
    read_srtf,
    summarize_feature_alignment,
)


def write_android_srtf(path, frames):
    channel_first = np.asarray(frames, dtype="<f4").transpose(2, 0, 1)
    path.write_bytes(
        struct.pack("<4sIII", b"SRTF", 1, len(frames), 77)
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
    write_android_srtf(android_path, android)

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
    write_android_srtf(raw_path, offline[:, :, :3])
    write_android_srtf(model_path, offline[:, :, :3])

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
