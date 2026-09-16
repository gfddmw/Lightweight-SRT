import json

import pytest

from scripts.evaluation.summarize_camera_live_ab import summarize_trace


def write_trace(path, events):
    path.write_text(
        "".join(json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )


def test_summarize_trace_pairs_frames_and_computes_g5_metrics(tmp_path):
    trace = tmp_path / "cpu-10fps.jsonl"
    write_trace(
        trace,
        [
            {
                "event": "session_start",
                "session_id": "run-10",
                "active_fps": 10.0,
                "force_active": True,
                "delegate": "cpu",
                "front_end": "holistic_canary",
                "input_format": "yuv",
                "hand_detection_confidence": 0.3,
            },
            {
                "event": "camera_submit",
                "frame": 0,
                "input_path": "rgba_byte_buffer",
                "materialization_ms": 0,
                "capture_age_ms": 10,
                "camera_delivery_age_ms": 7,
                "analyzer_to_submit_ms": 3,
                "task_submission_ms": 1,
            },
            {"event": "frame_admission", "capture_timestamp_ns": 100, "slot_depth": 0},
            {
                "event": "frame_submission",
                "capture_timestamp_ns": 100,
                "frame": 0,
                "slot_depth": 0,
            },
            {
                "event": "frame_close",
                "capture_timestamp_ns": 100,
                "reason": "submitted",
                "slot_depth": 0,
            },
            {"event": "landmarks_complete", "frame": 0, "inference_ms": 50},
            {
                "event": "frame_callback",
                "capture_timestamp_ns": 100,
                "frame": 0,
                "slot_depth": 0,
            },
            {
                "event": "camera_submit",
                "frame": 1,
                "input_path": "rgba_byte_buffer",
                "materialization_ms": 1,
                "capture_age_ms": 20,
                "camera_delivery_age_ms": 15,
                "analyzer_to_submit_ms": 5,
                "task_submission_ms": 2,
            },
            {"event": "frame_admission", "capture_timestamp_ns": 200, "slot_depth": 1},
            {
                "event": "frame_submission",
                "capture_timestamp_ns": 200,
                "frame": 1,
                "slot_depth": 0,
            },
            {
                "event": "frame_close",
                "capture_timestamp_ns": 200,
                "reason": "submitted",
                "slot_depth": 0,
            },
            {"event": "landmarks_complete", "frame": 1, "inference_ms": 100},
            {
                "event": "frame_callback",
                "capture_timestamp_ns": 200,
                "frame": 1,
                "slot_depth": 0,
            },
        ],
    )

    summary = summarize_trace(trace, expected_fps=10.0)

    assert summary["paired_samples"] == 2
    assert summary["front_end"] == "holistic_canary"
    assert summary["input_format"] == "yuv"
    assert summary["hand_detection_confidence"] == 0.3
    assert summary["materialization_ms"]["mean"] == 0.5
    assert summary["camera_delivery_age_ms"]["mean"] == 11.0
    assert summary["analyzer_to_submit_ms"]["mean"] == 4.0
    assert summary["task_submission_ms"]["mean"] == 1.5
    assert summary["camera_load_factor"]["mean"] == 0.75
    assert summary["capture_to_complete_ms"]["p95"] == 117.0
    assert summary["frame_lifecycle"] == {
        "admitted": 2,
        "replaced": 0,
        "submitted": 2,
        "callbacks": 2,
        "closed": 2,
        "max_slot_depth": 1,
        "outstanding_open_frames": 0,
        "outstanding_callbacks": 0,
        "ownership_reconciled": True,
    }
    assert summary["initial_g5_pass"] is False


def test_summarize_trace_rejects_stale_trace_without_run_contract(tmp_path):
    trace = tmp_path / "cpu-10fps.jsonl"
    write_trace(trace, [{"event": "session_start", "wall_clock_ms": 1}])

    with pytest.raises(ValueError, match="missing session field: active_fps"):
        summarize_trace(trace, expected_fps=10.0)


def test_summarize_trace_rejects_wrong_fps_file(tmp_path):
    trace = tmp_path / "cpu-12fps.jsonl"
    write_trace(
        trace,
        [
            {
                "event": "session_start",
                "session_id": "run-10",
                "active_fps": 10.0,
                "force_active": True,
                "delegate": "cpu",
            }
        ],
    )

    with pytest.raises(ValueError, match="expected 12.0 FPS, got 10.0"):
        summarize_trace(trace, expected_fps=12.0)


def test_summarize_trace_rejects_wrong_delegate_and_surfaces_device_error(tmp_path):
    trace = tmp_path / "gpu-10fps.jsonl"
    write_trace(
        trace,
        [
            {
                "event": "session_start",
                "session_id": "run-gpu",
                "active_fps": 10.0,
                "force_active": True,
                "delegate": "cpu",
            },
            {
                "event": "error",
                "stage": "initialization",
                "message": "GPU unavailable",
            },
        ],
    )

    with pytest.raises(ValueError, match="expected gpu delegate, got cpu"):
        summarize_trace(trace, expected_fps=10.0, expected_delegate="gpu")

    with pytest.raises(ValueError, match="initialization: GPU unavailable"):
        summarize_trace(trace, expected_fps=10.0, expected_delegate="cpu")
