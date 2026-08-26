from pathlib import Path
import subprocess
import sys

import pytest

from scripts.evaluation import run_android_csl_daily_evaluation as runner
from scripts.evaluation.android_eval_bundle import EvaluationSample
from scripts.evaluation.run_android_csl_daily_evaluation import (
    _run,
    build_instrumentation_command,
    chunk_samples,
    resolve_adb,
    select_device,
)


def test_chunk_samples_bounds_device_storage_and_preserves_order(tmp_path):
    samples = [EvaluationSample(str(i), str(i), tmp_path / str(i)) for i in range(5)]

    chunks = list(chunk_samples(samples, 2))

    assert [[sample.sample_id for sample in chunk] for chunk in chunks] == [
        ["0", "1"],
        ["2", "3"],
        ["4"],
    ]


def test_select_device_requires_an_explicit_choice_when_multiple_are_connected():
    with pytest.raises(RuntimeError, match="multiple Android devices"):
        select_device(["phone", "tablet"], requested=None)
    assert select_device(["phone", "tablet"], requested="tablet") == "tablet"


def test_select_device_reports_no_connected_device():
    with pytest.raises(RuntimeError, match="no Android device"):
        select_device([], requested=None)


def test_resolve_adb_reads_android_local_properties(tmp_path, monkeypatch):
    sdk = tmp_path / "sdk"
    executable = sdk / "platform-tools" / "adb.exe"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"")
    android_dir = tmp_path / "android"
    android_dir.mkdir()
    escaped_sdk = str(sdk).replace(":", "\\:")
    (android_dir / "local.properties").write_text(
        f"sdk.dir={escaped_sdk}\n", encoding="utf-8"
    )
    monkeypatch.delenv("ANDROID_SDK_ROOT", raising=False)
    monkeypatch.delenv("ANDROID_HOME", raising=False)
    monkeypatch.setattr("shutil.which", lambda _: None)

    assert resolve_adb(project_root=tmp_path) == executable


def test_instrumentation_command_targets_private_manifest_and_result_paths():
    command = build_instrumentation_command(
        adb=Path("adb"),
        serial="phone",
        manifest_path="/data/user/0/com.example.srt_app/files/device_eval/batch/manifest.json",
        output_path="/data/user/0/com.example.srt_app/files/device_eval/batch/results.json",
    )

    assert command[:3] == ["adb", "-s", "phone"]
    assert command[-1] == (
        "com.example.srt_app.test/androidx.test.runner.AndroidJUnitRunner"
    )
    assert command[3:7] == ["shell", "am", "instrument", "-w"]
    assert "-r" not in command
    assert "manifestPath" in command
    assert "outputPath" in command


def test_cli_help_runs_when_invoked_as_a_script_from_another_directory(tmp_path):
    project_root = Path(__file__).resolve().parents[2]
    completed = subprocess.run(
        [
            sys.executable,
            str(
                project_root
                / "scripts"
                / "evaluation"
                / "run_android_csl_daily_evaluation.py"
            ),
            "--help",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "--mode" in completed.stdout


def test_streaming_command_prints_child_output_and_step_boundaries(capsys):
    completed = _run(
        [sys.executable, "-c", "print('device progress', flush=True)"],
        stream=True,
        label="instrumentation",
    )

    output = capsys.readouterr().out
    assert completed.returncode == 0
    assert "START instrumentation" in output
    assert "device progress" in output
    assert "DONE instrumentation" in output


def test_streaming_command_forwards_each_child_line_to_callback():
    forwarded = []

    completed = _run(
        [sys.executable, "-c", "print('host_start_required', flush=True)"],
        stream=True,
        label="instrumentation",
        output_line_callback=forwarded.append,
    )

    assert completed.returncode == 0
    assert forwarded == ["host_start_required\n"]


def test_keep_alive_start_command_uses_adb_shell_activity_manager():
    command = runner.build_keep_alive_start_command(
        adb=Path("adb"),
        serial="phone",
    )

    assert command == [
        "adb",
        "-s",
        "phone",
        "shell",
        "am",
        "start",
        "-W",
        "-n",
        "com.example.srt_app/.evaluation.EvaluationKeepAliveActivity",
    ]


def test_instrumentation_failure_is_reported_before_result_json_is_read():
    output = """Error in evaluateConfiguredBatch(...):
java.lang.IllegalArgumentException: keep-alive failed
FAILURES!!!
Tests run: 1, Failures: 1
"""

    with pytest.raises(RuntimeError, match="keep-alive failed"):
        runner.validate_instrumentation_output(output)


def test_empty_device_result_has_a_clear_error_instead_of_json_decode_error():
    with pytest.raises(RuntimeError, match="missing or empty"):
        runner.parse_device_result_json("")


def test_streaming_command_stops_after_configured_timeout(capsys):
    with pytest.raises(TimeoutError, match="instrumentation timed out after 0.1s"):
        _run(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            stream=True,
            label="instrumentation",
            timeout_seconds=0.1,
        )

    assert "TIMEOUT instrumentation" in capsys.readouterr().out


def test_default_batch_size_is_one_to_isolate_repeated_lite_forwards():
    assert runner.DEFAULT_BATCH_SIZE == 1


def test_cli_defaults_to_endpoint_video_sequence_mode(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["runner"])

    assert runner._parse_args().video_sequence_mode == "endpoint"


def test_cli_accepts_whole_clip_aligned_video_sequence_mode(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["runner", "--video-sequence-mode", "whole_clip_aligned"],
    )

    assert runner._parse_args().video_sequence_mode == "whole_clip_aligned"


def test_timeout_retry_restarts_the_operation_and_returns_the_success():
    calls = 0
    retries = []

    def operation():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise TimeoutError("native forward stalled")
        return [{"sample_id": "ok"}]

    result = runner.retry_timeouts(
        operation,
        max_attempts=2,
        on_timeout=retries.append,
    )

    assert result == [{"sample_id": "ok"}]
    assert calls == 2
    assert len(retries) == 1


def test_checkpoint_is_written_after_a_completed_sample(tmp_path):
    output = tmp_path / "evaluation.json"
    records = [
        {
            "sample_id": "ok",
            "reference": "a b",
            "prediction": "a b",
            "latency_ms": 25,
        }
    ]

    runner.write_evaluation_checkpoint(
        output=output,
        serial="phone",
        mode="features",
        split="test",
        requested_samples=3,
        records=records,
        complete=False,
    )

    import json

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["complete"] is False
    assert payload["completed_samples"] == 1
    assert payload["requested_samples"] == 3
    assert payload["records"] == records


def test_video_checkpoint_records_sequence_mode(tmp_path):
    output = tmp_path / "evaluation.json"

    runner.write_evaluation_checkpoint(
        output=output,
        serial="phone",
        mode="video",
        split="test",
        requested_samples=1,
        records=[{"sample_id": "sample", "error": "failed"}],
        complete=True,
        video_sequence_mode="whole_clip_aligned",
    )

    import json

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["video_sequence_mode"] == "whole_clip_aligned"
