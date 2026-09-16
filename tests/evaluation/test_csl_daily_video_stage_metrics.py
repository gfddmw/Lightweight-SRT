import pytest

from scripts.evaluation.csl_daily_device_metrics import summarize_device_results


def test_summary_aggregates_video_pipeline_stage_timings():
    summary = summarize_device_results(
        [
            {
                "reference": "a",
                "prediction": "a",
                "latency_ms": 100,
                "video_duration_ms": 50,
                "video_decode_ms": 10,
                "codec_wait_ms": 4,
                "plane_copy_ms": 3,
                "yuv_conversion_ms": 2,
                "bitmap_allocation_ms": 1,
                "resize_ms": 0,
                "hand_landmarker_ms": 20,
                "pose_landmarker_ms": 30,
                "face_landmarker_ms": 40,
                "resampling_ms": 2,
                "endpoint_detection_ms": 1,
                "hand_landmarker_frames": 10,
                "pose_landmarker_frames": 4,
                "face_landmarker_frames": 2,
                "left_hand_detected_frames": 3,
                "right_hand_detected_frames": 7,
                "two_hands_detected_frames": 2,
                "handedness_conflict_frames": 1,
            },
            {
                "reference": "b",
                "prediction": "b",
                "latency_ms": 200,
                "video_duration_ms": 100,
                "video_decode_ms": 30,
                "codec_wait_ms": 8,
                "plane_copy_ms": 7,
                "yuv_conversion_ms": 6,
                "bitmap_allocation_ms": 5,
                "resize_ms": 4,
                "hand_landmarker_ms": 40,
                "pose_landmarker_ms": 50,
                "face_landmarker_ms": 60,
                "resampling_ms": 4,
                "endpoint_detection_ms": 3,
                "hand_landmarker_frames": 20,
                "pose_landmarker_frames": 6,
                "face_landmarker_frames": 4,
                "left_hand_detected_frames": 9,
                "right_hand_detected_frames": 15,
                "two_hands_detected_frames": 6,
                "handedness_conflict_frames": 3,
            },
        ]
    )

    assert summary["pipeline_stage_ms"]["video_decode"]["mean"] == 20
    assert summary["pipeline_stage_ms"]["codec_wait"]["mean"] == 6
    assert summary["pipeline_stage_ms"]["plane_copy"]["mean"] == 5
    assert summary["pipeline_stage_ms"]["yuv_conversion"]["mean"] == 4
    assert summary["pipeline_stage_ms"]["bitmap_allocation"]["mean"] == 3
    assert summary["pipeline_stage_ms"]["resize"]["mean"] == 2
    assert summary["pipeline_stage_ms"]["hand_landmarker"]["p95"] == 39
    assert summary["pipeline_stage_ms"]["endpoint_detection"]["max"] == 3
    assert summary["real_time_factor"]["mean"] == 2
    assert summary["pipeline_task_frames"]["hand_landmarker"]["mean"] == 15
    assert summary["pipeline_task_frames"]["pose_landmarker"]["mean"] == 5
    assert summary["pipeline_task_frames"]["face_landmarker"]["mean"] == 3
    assert summary["hand_observation_frames"]["left_hand"]["mean"] == 6
    assert summary["hand_observation_frames"]["right_hand"]["mean"] == 11
    assert summary["hand_observation_frames"]["two_hands"]["mean"] == 4
    assert summary["hand_observation_frames"]["handedness_conflict"]["mean"] == 2
    assert summary["hand_observation_rate"]["left_hand"]["mean"] == pytest.approx(0.375)
    assert summary["hand_observation_rate"]["right_hand"]["mean"] == pytest.approx(0.725)
    assert summary["hand_observation_rate"]["two_hands"]["mean"] == pytest.approx(0.25)
    assert summary["hand_observation_rate"]["handedness_conflict"]["mean"] == pytest.approx(
        0.125
    )
