from scripts.evaluation.csl_daily_device_metrics import summarize_device_results


def test_summary_aggregates_video_pipeline_stage_timings():
    summary = summarize_device_results(
        [
            {
                "reference": "a",
                "prediction": "a",
                "latency_ms": 100,
                "video_decode_ms": 10,
                "hand_landmarker_ms": 20,
                "pose_landmarker_ms": 30,
                "face_landmarker_ms": 40,
                "resampling_ms": 2,
                "endpoint_detection_ms": 1,
            },
            {
                "reference": "b",
                "prediction": "b",
                "latency_ms": 200,
                "video_decode_ms": 30,
                "hand_landmarker_ms": 40,
                "pose_landmarker_ms": 50,
                "face_landmarker_ms": 60,
                "resampling_ms": 4,
                "endpoint_detection_ms": 3,
            },
        ]
    )

    assert summary["pipeline_stage_ms"]["video_decode"]["mean"] == 20
    assert summary["pipeline_stage_ms"]["hand_landmarker"]["p95"] == 39
    assert summary["pipeline_stage_ms"]["endpoint_detection"]["max"] == 3
