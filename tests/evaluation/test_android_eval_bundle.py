import json
import struct

import numpy as np
import pytest

from scripts.evaluation.android_eval_bundle import (
    EvaluationSample,
    prepare_batch,
    select_evaluation_samples,
    write_srtf,
)


def test_write_srtf_exports_only_joint_channels_in_channel_first_order(tmp_path):
    skeleton = np.zeros((2, 77, 9), dtype=np.float32)
    skeleton[:, :, 0] = 1.0
    skeleton[:, :, 1] = 2.0
    skeleton[:, :, 2] = 3.0
    output = tmp_path / "sample.srtf"

    write_srtf(skeleton, output)

    payload = output.read_bytes()
    assert struct.unpack("<4sIII", payload[:16]) == (b"SRTF", 1, 2, 77)
    values = np.frombuffer(payload[16:], dtype="<f4").reshape(3, 2, 77)
    np.testing.assert_array_equal(values[0], 1.0)
    np.testing.assert_array_equal(values[1], 2.0)
    np.testing.assert_array_equal(values[2], 3.0)


def test_write_srtf_rejects_wrong_holistic_shape(tmp_path):
    with pytest.raises(ValueError, match=r"\[T,77,9\]"):
        write_srtf(np.zeros((2, 42, 9), dtype=np.float32), tmp_path / "bad.srtf")


def test_select_samples_uses_requested_split_and_reports_missing_inputs(tmp_path):
    annotations = tmp_path / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "b": {"split": "test", "gloss": "你 好"},
                "a": {"split": "dev", "gloss": "谢谢"},
                "c": {"split": "test", "gloss": "学习"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    source = tmp_path / "videos"
    source.mkdir()
    (source / "b.mp4").write_bytes(b"video")

    with pytest.raises(FileNotFoundError, match="c.mp4"):
        select_evaluation_samples(annotations, source, split="test", suffix=".mp4")

    (source / "c.mp4").write_bytes(b"video")
    samples = select_evaluation_samples(
        annotations, source, split="test", suffix=".mp4", limit=1
    )
    assert samples == [EvaluationSample("b", "你 好", source / "b.mp4")]


def test_prepare_batch_writes_relative_manifest_and_feature_transfers(tmp_path):
    source = tmp_path / "source.npy"
    np.save(source, np.zeros((3, 77, 9), dtype=np.float32))
    batch = prepare_batch(
        [EvaluationSample("sample/unsafe", "我 学习", source)],
        mode="features",
        destination=tmp_path / "batch",
    )

    manifest = json.loads(batch.manifest_path.read_text(encoding="utf-8"))
    assert manifest == {
        "schema_version": 1,
        "mode": "features",
        "samples": [
            {
                "sample_id": "sample/unsafe",
                "reference": "我 学习",
                "input": "inputs/000000.srtf",
            }
        ],
    }
    assert batch.transfers[0].device_relative_path == "inputs/000000.srtf"
    assert batch.transfers[0].host_path.read_bytes()[:4] == b"SRTF"


def test_prepare_video_batch_does_not_copy_large_video(tmp_path):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    batch = prepare_batch(
        [EvaluationSample("sample", "你好", video)],
        mode="video",
        destination=tmp_path / "batch",
    )

    assert batch.transfers[0].host_path == video
    assert batch.transfers[0].device_relative_path == "inputs/000000.mp4"
    manifest = json.loads(batch.manifest_path.read_text(encoding="utf-8"))
    assert manifest["target_fps"] == 15.0


def test_prepare_video_batch_records_requested_target_fps(tmp_path):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")

    batch = prepare_batch(
        [EvaluationSample("sample", "hello", video)],
        mode="video",
        destination=tmp_path / "batch",
        target_fps=12.0,
    )

    manifest = json.loads(batch.manifest_path.read_text(encoding="utf-8"))
    assert manifest["target_fps"] == 12.0


def test_prepare_video_batch_records_whole_clip_alignment_mode(tmp_path):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")

    batch = prepare_batch(
        [EvaluationSample("sample", "hello", video)],
        mode="video",
        destination=tmp_path / "batch",
        video_sequence_mode="whole_clip_aligned",
    )

    manifest = json.loads(batch.manifest_path.read_text(encoding="utf-8"))
    assert manifest["video_sequence_mode"] == "whole_clip_aligned"


def test_prepare_video_batch_records_optimized_task_schedule_and_feature_dump(tmp_path):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")

    batch = prepare_batch(
        [EvaluationSample("sample", "hello", video)],
        mode="video",
        destination=tmp_path / "batch",
        pose_interval=3,
        face_interval=5,
        hand_detection_confidence=0.4,
        hand_presence_confidence=0.3,
        hand_tracking_confidence=0.7,
        front_end="holistic_canary",
        dump_features=True,
    )

    manifest = json.loads(batch.manifest_path.read_text(encoding="utf-8"))
    assert manifest["pose_interval"] == 3
    assert manifest["face_interval"] == 5
    assert manifest["hand_detection_confidence"] == 0.4
    assert manifest["hand_presence_confidence"] == 0.3
    assert manifest["hand_tracking_confidence"] == 0.7
    assert manifest["front_end"] == "holistic_canary"
    assert manifest["dump_features"] is True


@pytest.mark.parametrize("field,value", [("pose_interval", 0), ("face_interval", 16)])
def test_prepare_video_batch_rejects_invalid_task_intervals(tmp_path, field, value):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    kwargs = {field: value}

    with pytest.raises(ValueError, match="interval"):
        prepare_batch(
            [EvaluationSample("sample", "hello", video)],
            mode="video",
            destination=tmp_path / "batch",
            **kwargs,
        )


@pytest.mark.parametrize("confidence", [0.09, 0.91])
def test_prepare_video_batch_rejects_invalid_hand_detection_confidence(
    tmp_path,
    confidence,
):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")

    with pytest.raises(ValueError, match="hand detection confidence"):
        prepare_batch(
            [EvaluationSample("sample", "hello", video)],
            mode="video",
            destination=tmp_path / "batch",
            hand_detection_confidence=confidence,
        )


def test_prepare_video_batch_rejects_unknown_sequence_mode(tmp_path):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")

    with pytest.raises(ValueError, match="video sequence mode"):
        prepare_batch(
            [EvaluationSample("sample", "hello", video)],
            mode="video",
            destination=tmp_path / "batch",
            video_sequence_mode="unknown",
        )
