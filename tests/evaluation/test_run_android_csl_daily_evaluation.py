from pathlib import Path
import json
import subprocess
import sys
import hashlib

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
        torch_threads=3,
    )

    assert command[:3] == ["adb", "-s", "phone"]
    assert command[-1] == (
        "com.example.srt_app.test/androidx.test.runner.AndroidJUnitRunner"
    )
    assert command[3:7] == ["shell", "am", "instrument", "-w"]
    assert "-r" not in command
    assert "manifestPath" in command
    assert "outputPath" in command
    assert command[command.index("torchThreads") + 1] == "3"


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


def test_cli_uses_optimized_video_task_intervals(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["runner"])

    args = runner._parse_args()

    assert args.video_pose_interval == 3
    assert args.video_face_interval == 5


def test_cli_accepts_feature_alignment_output_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        ["runner", "--feature-alignment-dir", str(tmp_path)],
    )

    assert runner._parse_args().feature_alignment_dir == tmp_path


def test_feature_dump_filename_cannot_escape_output_directory():
    assert runner.safe_feature_dump_name("sample/id\\unsafe") == "sample_id_unsafe"


def test_oracle_artifacts_are_verified_and_stored_under_run_id(tmp_path, monkeypatch):
    payloads = {"feature_dumps/l0.json": b"frames", "feature_dumps/l1.srtf": b"tensor"}
    manifest = {
        "schema_version": 1,
        "sample_id": "S1",
        "run_id": "f" * 64,
        "complete": True,
        "l0_protocol": {
            "orientation": "decoded_rotation_applied",
            "crop": "full_frame",
            "mirror": False,
            "rgb_byte_order": "R,G,B",
            "dimensions": {"width": 2, "height": 1},
            "row_major": True,
        },
        "layers": {
            "L0": {"path": "feature_dumps/l0.json", "sha256": hashlib.sha256(b"frames").hexdigest()},
            "L1": {"path": "feature_dumps/l1.srtf", "sha256": hashlib.sha256(b"tensor").hexdigest()},
            "L2": {"path": "feature_dumps/l1.srtf", "sha256": hashlib.sha256(b"tensor").hexdigest()},
            "L3": {"streams": {name: {"path": "feature_dumps/l1.srtf", "sha256": hashlib.sha256(b"tensor").hexdigest()} for name in ("joint", "bone", "motion")}},
            "L4": {"path": "feature_dumps/l1.srtf", "sha256": hashlib.sha256(b"tensor").hexdigest()},
            "L5": {"path": "feature_dumps/l0.json", "sha256": hashlib.sha256(b"frames").hexdigest()},
        },
    }
    manifest_bytes = json.dumps(manifest).encode()
    payloads["feature_dumps/oracle.json"] = manifest_bytes
    monkeypatch.setattr(runner, "_read_private_bytes", lambda adb, serial, path: payloads[path.split("batch/")[-1]])

    with pytest.raises(RuntimeError, match="namespace"):
        runner.retrieve_oracle_ladder(
            adb=Path("adb"), serial="phone", private_root="files/device_eval/batch",
            record={"sample_id": "S1", "oracle_ladder_dump": "feature_dumps/oracle.json", "oracle_ladder_sha256": hashlib.sha256(manifest_bytes).hexdigest()},
            output_root=tmp_path, run_id="f" * 64,
        )


def test_oracle_retrieval_rejects_path_traversal_before_read(tmp_path):
    with pytest.raises(RuntimeError, match="unsafe"):
        runner.retrieve_oracle_ladder(
            adb=Path("adb"), serial="phone", private_root="files/device_eval/batch",
            record={"sample_id": "S1", "oracle_ladder_dump": "../oracle.json"},
            output_root=tmp_path, run_id="f" * 64,
        )


def test_oracle_retrieval_successfully_pulls_complete_namespaced_artifacts(tmp_path, monkeypatch):
    run_id = "a" * 64; sample = "S1"; remote = f"oracle/{sample}"
    payloads = {}; layers = {}
    for layer, name in (("L0", "l0.json"), ("L1", "l1.srtf"), ("L2", "l2.srtf"), ("L4", "l4.srtt"), ("L5", "l5.json")):
        data = (layer.encode() * 8); path = f"{remote}/{name}"; payloads[path] = data
        layers[layer] = {"path": path, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    streams = {}
    for name in ("joint", "bone", "motion"):
        data = name.encode() * 8; path = f"{remote}/{name}.srtf"; payloads[path] = data
        streams[name] = {"path": path, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    layers["L3"] = {"streams": streams}
    manifest = {"schema_version": 1, "sample_id": sample, "run_id": run_id, "complete": True,
        "l0_protocol": {"orientation":"decoded_rotation_applied","crop":"full_frame","mirror":False,"rgb_byte_order":"R,G,B","dimensions":{"width":2,"height":1},"row_major":True}, "layers": layers}
    manifest_bytes = json.dumps(manifest).encode(); payloads[f"{remote}/oracle_manifest.json"] = manifest_bytes
    monkeypatch.setattr(runner, "_read_private_bytes", lambda adb, serial, path: payloads[path.split("batch/")[-1]])
    destination = runner.retrieve_oracle_ladder(adb=Path("adb"), serial="p", private_root="files/device_eval/batch", record={"sample_id":sample,"oracle_ladder_dump":f"{remote}/oracle_manifest.json","oracle_ladder_sha256":hashlib.sha256(manifest_bytes).hexdigest()}, output_root=tmp_path, run_id=run_id)
    assert destination == tmp_path / run_id / sample
    assert (destination / "oracle_manifest.json").is_file()
    assert not list((tmp_path / run_id).glob(".*"))


def test_oracle_alignment_paths_use_manifest_l1_and_l2_artifacts(tmp_path):
    sample = "S1"
    destination = tmp_path / sample
    artifact_dir = destination / "oracle" / sample
    artifact_dir.mkdir(parents=True)
    raw = artifact_dir / "000000_raw.srtf"
    model = artifact_dir / "000000_model.srtf"
    raw.write_bytes(b"SRTF raw")
    model.write_bytes(b"SRTF model")
    (destination / "oracle_manifest.json").write_text(
        json.dumps(
            {
                "sample_id": sample,
                "layers": {
                    "L1": {
                        "path": f"oracle/{sample}/{raw.name}",
                        "sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
                        "size": raw.stat().st_size,
                    },
                    "L2": {
                        "path": f"oracle/{sample}/{model.name}",
                        "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
                        "size": model.stat().st_size,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    paths = runner.resolve_oracle_alignment_paths(destination, sample_id=sample)

    assert paths == {"raw": raw.resolve(), "model": model.resolve()}


def test_oracle_alignment_paths_reject_artifact_outside_sample_directory(tmp_path):
    sample = "S1"
    destination = tmp_path / sample
    destination.mkdir()
    (destination / "oracle_manifest.json").write_text(
        json.dumps(
            {
                "sample_id": sample,
                "layers": {
                    "L1": {"path": "../escape.srtf", "sha256": "0" * 64, "size": 1},
                    "L2": {"path": "oracle/S1/model.srtf", "sha256": "0" * 64, "size": 1},
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="unsafe oracle alignment artifact path"):
        runner.resolve_oracle_alignment_paths(destination, sample_id=sample)


def test_oracle_directory_publish_retries_transient_windows_permission_error(
    tmp_path,
    monkeypatch,
):
    staging = tmp_path / "staging"
    destination = tmp_path / "published"
    staging.mkdir()
    (staging / "oracle_manifest.json").write_text("{}", encoding="utf-8")
    original_replace = Path.replace
    attempts = 0

    def flaky_replace(path, target):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError(5, "transient scanner lock")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", flaky_replace)

    runner.publish_oracle_directory(
        staging,
        destination,
        max_attempts=2,
        retry_delay_seconds=0,
    )

    assert attempts == 2
    assert (destination / "oracle_manifest.json").is_file()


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
        torch_threads=4,
    )

    import json

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["complete"] is False
    assert payload["completed_samples"] == 1
    assert payload["requested_samples"] == 3
    assert payload["torch_threads"] == 4
    assert payload["records"] == records


def test_resume_rejects_incompatible_torch_thread_configuration(tmp_path):
    output = tmp_path / "evaluation.json"
    output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "complete": False,
                "mode": "features",
                "split": "test",
                "requested_samples": 1,
                "torch_threads": 2,
                "records": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Torch thread count"):
        runner.load_resume_records(
            output,
            mode="features",
            split="test",
            video_sequence_mode="endpoint",
            samples=[EvaluationSample("a", "A", tmp_path / "a.npy")],
            torch_threads=4,
        )


def test_resume_rejects_legacy_checkpoint_without_torch_thread_configuration(tmp_path):
    output = tmp_path / "evaluation.json"
    output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "complete": False,
                "mode": "features",
                "split": "test",
                "requested_samples": 1,
                "records": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing Torch thread count"):
        runner.load_resume_records(
            output,
            mode="features",
            split="test",
            video_sequence_mode="endpoint",
            samples=[EvaluationSample("a", "A", tmp_path / "a.npy")],
        )


def test_resume_loads_a_compatible_prefix_in_dataset_order(tmp_path):
    output = tmp_path / "evaluation.json"
    output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "complete": False,
                "mode": "video",
                "split": "test",
                "requested_samples": 3,
                "torch_threads": None,
                "video_sequence_mode": "whole_clip_aligned",
                "records": [
                    {
                        "sample_id": "a",
                        "reference": "A",
                        "prediction": "A",
                        "latency_ms": 10,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    samples = [
        EvaluationSample("a", "A", tmp_path / "a.mp4"),
        EvaluationSample("b", "B", tmp_path / "b.mp4"),
        EvaluationSample("c", "C", tmp_path / "c.mp4"),
    ]

    records = runner.load_resume_records(
        output,
        mode="video",
        split="test",
        video_sequence_mode="whole_clip_aligned",
        samples=samples,
    )

    assert [record["sample_id"] for record in records] == ["a"]


def test_resume_allows_completed_checkpoint_to_expand_from_10_to_100(tmp_path):
    output = tmp_path / "evaluation.json"
    output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "complete": True,
                "mode": "features",
                "split": "test",
                "requested_samples": 1,
                "completed_samples": 1,
                "torch_threads": None,
                "records": [
                    {
                        "sample_id": "a",
                        "reference": "A",
                        "prediction": "A",
                        "latency_ms": 10,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    samples = [
        EvaluationSample("a", "A", tmp_path / "a.npy"),
        EvaluationSample("b", "B", tmp_path / "b.npy"),
    ]

    records = runner.load_resume_records(
        output,
        mode="features",
        split="test",
        video_sequence_mode="endpoint",
        samples=samples,
    )

    assert [record["sample_id"] for record in records] == ["a"]


def test_resume_rejects_expanding_an_incomplete_checkpoint(tmp_path):
    output = tmp_path / "evaluation.json"
    output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "complete": False,
                "mode": "features",
                "split": "test",
                "requested_samples": 1,
                "completed_samples": 0,
                "torch_threads": None,
                "records": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="sample count"):
        runner.load_resume_records(
            output,
            mode="features",
            split="test",
            video_sequence_mode="endpoint",
            samples=[
                EvaluationSample("a", "A", tmp_path / "a.npy"),
                EvaluationSample("b", "B", tmp_path / "b.npy"),
            ],
        )


def test_resume_rejects_incompatible_sequence_mode(tmp_path):
    output = tmp_path / "evaluation.json"
    output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "complete": False,
                "mode": "video",
                "split": "test",
                "requested_samples": 1,
                "torch_threads": None,
                "video_sequence_mode": "endpoint",
                "records": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="sequence mode"):
        runner.load_resume_records(
            output,
            mode="video",
            split="test",
            video_sequence_mode="whole_clip_aligned",
            samples=[EvaluationSample("a", "A", tmp_path / "a.mp4")],
        )


@pytest.mark.parametrize(
    ("field", "requested", "message"),
    [
        ("video_target_fps", 12.0, "target FPS"),
        ("video_pose_interval", 3, "pose interval"),
        ("video_face_interval", 5, "face interval"),
        ("hand_detection_confidence", 0.4, "hand detection confidence"),
    ],
)
def test_resume_rejects_incompatible_frontend_configuration(
    tmp_path,
    field,
    requested,
    message,
):
    output = tmp_path / "evaluation.json"
    checkpoint = {
        "schema_version": 1,
        "complete": False,
        "mode": "video",
        "split": "test",
        "requested_samples": 1,
        "torch_threads": None,
        "video_sequence_mode": "endpoint",
        "video_target_fps": 15.0,
        "video_pose_interval": 4,
        "video_face_interval": 6,
        "hand_detection_confidence": 0.5,
        "records": [],
    }
    output.write_text(json.dumps(checkpoint), encoding="utf-8")
    arguments = {
        "video_target_fps": checkpoint["video_target_fps"],
        "video_pose_interval": checkpoint["video_pose_interval"],
        "video_face_interval": checkpoint["video_face_interval"],
        "hand_detection_confidence": checkpoint["hand_detection_confidence"],
    }
    arguments[field] = requested

    with pytest.raises(ValueError, match=message):
        runner.load_resume_records(
            output,
            mode="video",
            split="test",
            video_sequence_mode="endpoint",
            samples=[EvaluationSample("a", "A", tmp_path / "a.mp4")],
            **arguments,
        )


def test_video_checkpoint_records_frontend_configuration(tmp_path):
    output = tmp_path / "evaluation.json"

    runner.write_evaluation_checkpoint(
        output=output,
        serial="phone",
        mode="video",
        split="test",
        requested_samples=1,
        records=[
            {
                "sample_id": "sample",
                "reference": "a",
                "prediction": "a",
                "latency_ms": 10,
            }
        ],
        complete=True,
        video_sequence_mode="whole_clip_aligned",
        video_target_fps=12.0,
        video_pose_interval=3,
        video_face_interval=5,
        hand_detection_confidence=0.4,
    )

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["video_target_fps"] == 12.0
    assert payload["video_pose_interval"] == 3
    assert payload["video_face_interval"] == 5
    assert payload["hand_detection_confidence"] == 0.4


def test_cli_accepts_resume(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["runner", "--resume"])

    assert runner._parse_args().resume is True


def test_cli_accepts_hand_detection_confidence(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["runner", "--hand-detection-confidence", "0.4"],
    )

    assert runner._parse_args().hand_detection_confidence == 0.4


def test_cli_accepts_independent_hand_presence_and_tracking_confidence(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--hand-presence-confidence",
            "0.3",
            "--hand-tracking-confidence",
            "0.7",
        ],
    )

    args = runner._parse_args()

    assert args.hand_presence_confidence == 0.3
    assert args.hand_tracking_confidence == 0.7


def test_cli_selects_isolated_holistic_canary_front_end(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["runner", "--front-end", "holistic_canary"],
    )

    args = runner._parse_args()

    assert args.front_end == "holistic_canary"
    assert runner.android_variant(args.front_end) == "holisticCanaryDebug"


def test_default_front_end_keeps_three_task_production_variant(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["runner"])

    args = runner._parse_args()

    assert args.front_end == "three_tasks"
    assert runner.android_variant(args.front_end) == "threeTasksDebug"


def test_holistic_canary_uses_variant_specific_apks_and_gradle_tasks():
    artifacts = runner.android_artifacts("holistic_canary")

    assert artifacts.gradle_tasks == (
        "assembleHolisticCanaryDebug",
        "assembleHolisticCanaryDebugAndroidTest",
    )
    assert artifacts.target_apk.as_posix().endswith(
        "/apk/holisticCanary/debug/app-holisticCanary-debug.apk"
    )
    assert artifacts.test_apk.as_posix().endswith(
        "/apk/androidTest/holisticCanary/debug/app-holisticCanary-debug-androidTest.apk"
    )


def test_holistic_canary_requires_same_frame_pose_and_face_schedule():
    with pytest.raises(ValueError, match="every sampled frame"):
        runner.validate_front_end_schedule("holistic_canary", 3, 5)

    runner.validate_front_end_schedule("holistic_canary", 1, 1)
    runner.validate_front_end_schedule("three_tasks", 3, 5)


def test_cli_accepts_torch_thread_override(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["runner", "--torch-threads", "4"])

    assert runner._parse_args().torch_threads == 4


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


def test_video_checkpoint_records_selected_front_end(tmp_path):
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
        front_end="holistic_canary",
    )

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["front_end"] == "holistic_canary"
