"""Run CSL-Daily fixed-feature or full-video evaluation on an Android device."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable, Iterable, Sequence, TypeVar


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluation.android_eval_bundle import (
    EvaluationSample,
    VIDEO_SEQUENCE_MODES,
    prepare_batch,
    select_evaluation_samples,
)
from scripts.evaluation.csl_daily_device_metrics import summarize_device_results
from scripts.evaluation.csl_daily_feature_alignment import summarize_feature_alignment


ANDROID_DIR = PROJECT_ROOT / "android"
TARGET_PACKAGE = "com.example.srt_app"
TEST_RUNNER = "com.example.srt_app.test/androidx.test.runner.AndroidJUnitRunner"
TEST_CLASS = "com.example.srt_app.evaluation.CslDailyDeviceEvaluationTest"
HEARTBEAT_SECONDS = 5.0
DEFAULT_BATCH_SIZE = 1
DEFAULT_MAX_BATCH_ATTEMPTS = 2
KEEP_ALIVE_ACTIVITY = (
    "com.example.srt_app/.evaluation.EvaluationKeepAliveActivity"
)
KEEP_ALIVE_HOST_START_MARKER = "evaluation_keep_alive event=host_start_required"
T = TypeVar("T")


def _log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def chunk_samples(
    samples: Sequence[EvaluationSample],
    batch_size: int,
) -> Iterable[list[EvaluationSample]]:
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    for start in range(0, len(samples), batch_size):
        yield list(samples[start : start + batch_size])


def retry_timeouts(
    operation: Callable[[], T],
    *,
    max_attempts: int,
    on_timeout: Callable[[TimeoutError], None],
) -> T:
    if max_attempts <= 0:
        raise ValueError("max_attempts must be positive")
    for attempt in range(1, max_attempts + 1):
        try:
            return operation()
        except TimeoutError as error:
            if attempt == max_attempts:
                raise
            on_timeout(error)
    raise AssertionError("unreachable")


def write_evaluation_checkpoint(
    *,
    output: Path,
    serial: str,
    mode: str,
    split: str,
    requested_samples: int,
    records: Sequence[dict[str, object]],
    complete: bool,
    torch_threads: int | None = None,
    video_sequence_mode: str | None = None,
    video_target_fps: float | None = None,
    video_pose_interval: int | None = None,
    video_face_interval: int | None = None,
    hand_detection_confidence: float | None = None,
) -> dict[str, object]:
    successful = [record for record in records if not record.get("error")]
    summary = summarize_device_results(records) if successful else None
    payload: dict[str, object] = {
        "schema_version": 1,
        "complete": complete,
        "device": serial,
        "mode": mode,
        "split": split,
        "requested_samples": requested_samples,
        "completed_samples": len(records),
        "torch_threads": torch_threads,
        "summary": summary,
        "records": list(records),
    }
    if mode == "video" and video_sequence_mode is not None:
        payload["video_sequence_mode"] = video_sequence_mode
    if mode == "video" and video_target_fps is not None:
        payload["video_target_fps"] = float(video_target_fps)
    if mode == "video" and video_pose_interval is not None:
        payload["video_pose_interval"] = int(video_pose_interval)
    if mode == "video" and video_face_interval is not None:
        payload["video_face_interval"] = int(video_face_interval)
    if mode == "video" and hand_detection_confidence is not None:
        payload["hand_detection_confidence"] = float(hand_detection_confidence)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)
    return payload


def resolve_adb(
    *,
    project_root: Path = PROJECT_ROOT,
    explicit: Path | None = None,
) -> Path:
    if explicit is not None:
        candidate = Path(explicit)
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"ADB executable not found: {candidate}")

    executable_name = "adb.exe" if os.name == "nt" else "adb"
    for environment_name in ("ANDROID_SDK_ROOT", "ANDROID_HOME"):
        sdk = os.environ.get(environment_name)
        if sdk:
            candidate = Path(sdk) / "platform-tools" / executable_name
            if candidate.is_file():
                return candidate
    located = shutil.which("adb")
    if located:
        return Path(located)

    properties = Path(project_root) / "android" / "local.properties"
    if properties.is_file():
        for line in properties.read_text(encoding="utf-8").splitlines():
            if not line.startswith("sdk.dir="):
                continue
            raw = line.split("=", 1)[1]
            sdk = raw.replace("\\:", ":").replace("\\\\", "\\")
            candidate = Path(sdk) / "platform-tools" / executable_name
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        "ADB was not found; pass --adb or configure ANDROID_SDK_ROOT"
    )


def select_device(devices: Sequence[str], requested: str | None) -> str:
    available = list(devices)
    if requested:
        if requested not in available:
            raise RuntimeError(
                f"requested Android device {requested!r} is not connected; "
                f"available: {available}"
            )
        return requested
    if not available:
        raise RuntimeError("no Android device is connected and authorized")
    if len(available) > 1:
        raise RuntimeError(
            "multiple Android devices are connected; select one with --device: "
            + ", ".join(available)
        )
    return available[0]


def build_instrumentation_command(
    *,
    adb: Path,
    serial: str,
    manifest_path: str,
    output_path: str,
    torch_threads: int | None = None,
) -> list[str]:
    command = [
        str(adb),
        "-s",
        serial,
        "shell",
        "am",
        "instrument",
        "-w",
        "-e",
        "class",
        TEST_CLASS,
        "-e",
        "manifestPath",
        manifest_path,
        "-e",
        "outputPath",
        output_path,
    ]
    if torch_threads is not None:
        command.extend(["-e", "torchThreads", str(torch_threads)])
    command.append(TEST_RUNNER)
    return command


def build_keep_alive_start_command(*, adb: Path, serial: str) -> list[str]:
    return _adb_prefix(adb, serial) + [
        "shell",
        "am",
        "start",
        "-W",
        "-n",
        KEEP_ALIVE_ACTIVITY,
    ]


def validate_instrumentation_output(output: str) -> None:
    failure_markers = (
        "FAILURES!!!",
        "INSTRUMENTATION_FAILED",
        "INSTRUMENTATION_ABORTED",
    )
    if any(marker in output for marker in failure_markers):
        lines = output.splitlines()
        start = next(
            (
                index
                for index, line in enumerate(lines)
                if "Error in " in line
                or any(marker in line for marker in failure_markers)
            ),
            max(0, len(lines) - 30),
        )
        excerpt = "\n".join(lines[start : start + 40]).strip()
        raise RuntimeError(f"Android instrumentation reported failure:\n{excerpt}")
    if "OK (" not in output:
        raise RuntimeError(
            "Android instrumentation ended without an OK result; "
            "the device may have terminated the test process"
        )


def parse_device_result_json(output: str) -> dict[str, object]:
    if not output.strip():
        raise RuntimeError(
            "device result JSON is missing or empty; Android instrumentation "
            "did not publish a result file"
        )
    try:
        payload = json.loads(output)
    except json.JSONDecodeError as error:
        raise RuntimeError(
            "device result JSON is invalid; Android instrumentation may have failed: "
            f"{error}"
        ) from error
    if not isinstance(payload, dict):
        raise RuntimeError("device result JSON root must be an object")
    return payload


def load_resume_records(
    output: Path,
    *,
    mode: str,
    split: str,
    video_sequence_mode: str,
    samples: Sequence[EvaluationSample],
    video_target_fps: float | None = None,
    video_pose_interval: int | None = None,
    video_face_interval: int | None = None,
    hand_detection_confidence: float | None = None,
    torch_threads: int | None = None,
) -> list[dict[str, object]]:
    """Load a compatible sequential checkpoint prefix for an interrupted run."""
    output = Path(output)
    if not output.is_file():
        return []
    payload = json.loads(output.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("resume checkpoint has an unsupported schema version")
    if payload.get("mode") != mode:
        raise ValueError("resume checkpoint mode does not match the requested mode")
    if payload.get("split") != split:
        raise ValueError("resume checkpoint split does not match the requested split")
    if payload.get("requested_samples") != len(samples):
        raise ValueError("resume checkpoint sample count does not match the dataset selection")
    if "torch_threads" not in payload:
        raise ValueError("resume checkpoint is missing Torch thread count")
    if payload.get("torch_threads") != torch_threads:
        raise ValueError("resume checkpoint Torch thread count does not match")
    if mode == "video" and payload.get("video_sequence_mode") != video_sequence_mode:
        raise ValueError("resume checkpoint video sequence mode does not match")
    if mode == "video" and video_target_fps is not None and not math.isclose(
        float(payload.get("video_target_fps", float("nan"))),
        video_target_fps,
    ):
        raise ValueError("resume checkpoint video target FPS does not match")
    if (
        mode == "video"
        and video_pose_interval is not None
        and payload.get("video_pose_interval") != video_pose_interval
    ):
        raise ValueError("resume checkpoint video pose interval does not match")
    if (
        mode == "video"
        and video_face_interval is not None
        and payload.get("video_face_interval") != video_face_interval
    ):
        raise ValueError("resume checkpoint video face interval does not match")
    if mode == "video" and hand_detection_confidence is not None and not math.isclose(
        float(payload.get("hand_detection_confidence", float("nan"))),
        hand_detection_confidence,
    ):
        raise ValueError("resume checkpoint hand detection confidence does not match")
    records = payload.get("records")
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        raise ValueError("resume checkpoint records must be a list of objects")
    expected_ids = [sample.sample_id for sample in samples]
    actual_ids = [str(record.get("sample_id", "")) for record in records]
    if actual_ids != expected_ids[: len(actual_ids)]:
        raise ValueError("resume checkpoint records are not a prefix of selected samples")
    return [dict(record) for record in records]


def safe_feature_dump_name(sample_id: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", sample_id).strip("._")
    return name or "sample"


def _run(
    command: Sequence[str],
    *,
    cwd: Path | None = None,
    stream: bool = False,
    label: str | None = None,
    timeout_seconds: float | None = None,
    output_line_callback: Callable[[str], None] | None = None,
) -> subprocess.CompletedProcess[str]:
    rendered = subprocess.list2cmdline(list(command))
    step = label or "command"
    started_at = time.monotonic()
    _log(f"START {step}: {rendered}")
    if stream:
        completed = _run_streaming(
            command,
            cwd=cwd,
            label=step,
            timeout_seconds=timeout_seconds,
            output_line_callback=output_line_callback,
        )
    else:
        try:
            completed = subprocess.run(
                list(command),
                cwd=cwd,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as error:
            _log(f"TIMEOUT {step} after {timeout_seconds:.1f}s")
            raise TimeoutError(f"{step} timed out after {timeout_seconds:.1f}s") from error
    elapsed = time.monotonic() - started_at
    if completed.returncode == 0:
        _log(f"DONE {step} ({elapsed:.1f}s)")
        return completed
    _log(f"FAILED {step} ({elapsed:.1f}s, exit={completed.returncode})")
    raise RuntimeError(
        f"command failed ({completed.returncode}): {rendered}\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )


def _run_streaming(
    command: Sequence[str],
    *,
    cwd: Path | None,
    label: str,
    timeout_seconds: float | None,
    output_line_callback: Callable[[str], None] | None = None,
) -> subprocess.CompletedProcess[str]:
    process = subprocess.Popen(
        list(command),
        cwd=cwd,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
    )
    output_lines: list[str] = []
    callback_errors: list[BaseException] = []

    def forward_output() -> None:
        assert process.stdout is not None
        for line in iter(process.stdout.readline, ""):
            output_lines.append(line)
            print(f"[{label}] {line.rstrip()}", flush=True)
            if output_line_callback is not None:
                try:
                    output_line_callback(line)
                except BaseException as error:
                    callback_errors.append(error)
                    process.terminate()
                    break
        process.stdout.close()

    output_thread = threading.Thread(target=forward_output, daemon=True)
    output_thread.start()
    started_at = time.monotonic()
    last_heartbeat = time.monotonic()
    try:
        while process.poll() is None:
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                now = time.monotonic()
                if timeout_seconds is not None and now - started_at >= timeout_seconds:
                    _log(f"TIMEOUT {label} after {timeout_seconds:.1f}s: terminating child process")
                    process.terminate()
                    try:
                        process.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    raise TimeoutError(f"{label} timed out after {timeout_seconds:.1f}s")
                if now - last_heartbeat >= HEARTBEAT_SECONDS:
                    _log(f"RUNNING {label} ({now - last_heartbeat:.0f}s heartbeat)")
                    last_heartbeat = now
    except KeyboardInterrupt:
        _log(f"INTERRUPT {label}: stopping child process")
        process.terminate()
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise
    finally:
        output_thread.join(timeout=5.0)
    if callback_errors:
        raise RuntimeError(f"{label} output callback failed") from callback_errors[0]
    return subprocess.CompletedProcess(
        args=list(command),
        returncode=process.returncode,
        stdout="".join(output_lines),
        stderr="",
    )


def _adb_prefix(adb: Path, serial: str) -> list[str]:
    return [str(adb), "-s", serial]


def _connected_devices(adb: Path) -> list[str]:
    output = _run([str(adb), "devices"], label="ADB device scan").stdout
    devices = []
    for line in output.splitlines()[1:]:
        fields = line.strip().split()
        if len(fields) >= 2 and fields[1] == "device":
            devices.append(fields[0])
    return devices


def _resolve_gradle(explicit: Path | None) -> Path:
    if explicit is not None:
        if Path(explicit).is_file():
            return Path(explicit)
        raise FileNotFoundError(f"Gradle executable not found: {explicit}")
    wrapper = ANDROID_DIR / ("gradlew.bat" if os.name == "nt" else "gradlew")
    if wrapper.is_file():
        return wrapper
    located = shutil.which("gradle")
    if located:
        return Path(located)
    executable = "gradle.bat" if os.name == "nt" else "gradle"
    cached = sorted(
        (Path.home() / ".gradle" / "wrapper" / "dists" / "gradle-8.13-bin").glob(
            f"*/gradle-8.13/bin/{executable}"
        )
    )
    if cached:
        return cached[0]
    raise FileNotFoundError(
        "Gradle was not found; pass --gradle or install the debug/test APKs and use --skip-build"
    )


def _install_test_apks(gradle: Path, adb: Path, serial: str) -> None:
    _run(
        [str(gradle), "assembleDebug", "assembleDebugAndroidTest"],
        cwd=ANDROID_DIR,
        stream=True,
        label="Gradle APK build",
    )
    target_apk = ANDROID_DIR / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"
    test_apk = (
        ANDROID_DIR
        / "app"
        / "build"
        / "outputs"
        / "apk"
        / "androidTest"
        / "debug"
        / "app-debug-androidTest.apk"
    )
    for apk in (target_apk, test_apk):
        if not apk.is_file():
            raise FileNotFoundError(f"Gradle did not produce expected APK: {apk}")
        _run(
            _adb_prefix(adb, serial) + ["install", "-r", str(apk)],
            stream=True,
            label=f"APK install {apk.name}",
        )


def _app_data_dir(adb: Path, serial: str) -> str:
    completed = _run(
        _adb_prefix(adb, serial) + ["shell", "run-as", TARGET_PACKAGE, "pwd"],
        label="Resolve app private directory",
    )
    path = completed.stdout.strip().splitlines()[-1]
    if not path.startswith("/data/"):
        raise RuntimeError(f"unexpected app data directory: {path!r}")
    return path


def _stage_file(
    *,
    adb: Path,
    serial: str,
    host_path: Path,
    private_relative_path: str,
    temporary_name: str,
) -> None:
    prefix = _adb_prefix(adb, serial)
    remote_temporary = f"/data/local/tmp/{temporary_name}"
    private_parent = str(Path(private_relative_path).parent).replace("\\", "/")
    _log(
        f"STAGE {host_path.name} ({host_path.stat().st_size} bytes) "
        f"-> {private_relative_path}"
    )
    try:
        _run(
            prefix + ["push", str(host_path), remote_temporary],
            stream=True,
            label=f"ADB push {host_path.name}",
        )
        _run(
            prefix + ["shell", "chmod", "644", remote_temporary],
            label=f"Set staging permissions {host_path.name}",
        )
        _run(
            prefix
            + ["shell", "run-as", TARGET_PACKAGE, "mkdir", "-p", private_parent],
            label=f"Create private directory {private_parent}",
        )
        _run(
            prefix
            + [
                "shell",
                "run-as",
                TARGET_PACKAGE,
                "cp",
                remote_temporary,
                private_relative_path,
            ],
            label=f"Copy {host_path.name} into app storage",
        )
    finally:
        _log(f"CLEAN temporary staging file {remote_temporary}")
        subprocess.run(
            prefix + ["shell", "rm", "-f", remote_temporary],
            capture_output=True,
        )


def _read_private_json(
    adb: Path,
    serial: str,
    private_relative_path: str,
) -> dict[str, object]:
    completed = _run(
        _adb_prefix(adb, serial)
        + ["exec-out", "run-as", TARGET_PACKAGE, "cat", private_relative_path],
        label="Retrieve device result JSON",
    )
    return parse_device_result_json(completed.stdout)


def _read_private_bytes(
    adb: Path,
    serial: str,
    private_relative_path: str,
) -> bytes:
    command = _adb_prefix(adb, serial) + [
        "exec-out",
        "run-as",
        TARGET_PACKAGE,
        "cat",
        private_relative_path,
    ]
    _log(f"START Retrieve device feature dump: {private_relative_path}")
    completed = subprocess.run(command, capture_output=True)
    if completed.returncode != 0:
        error = completed.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(
            f"unable to retrieve device feature dump {private_relative_path}: {error}"
        )
    if not completed.stdout:
        raise RuntimeError(f"device feature dump is empty: {private_relative_path}")
    _log(
        f"DONE Retrieve device feature dump: {private_relative_path} "
        f"({len(completed.stdout)} bytes)"
    )
    return completed.stdout


def _evaluate_batch(
    *,
    adb: Path,
    serial: str,
    app_data_dir: str,
    batch_index: int,
    mode: str,
    video_target_fps: float,
    video_sequence_mode: str,
    video_pose_interval: int,
    video_face_interval: int,
    hand_detection_confidence: float,
    torch_threads: int | None,
    feature_alignment_dir: Path | None,
    samples: Sequence[EvaluationSample],
    keep_device_files: bool,
    instrumentation_timeout_seconds: float | None,
) -> list[dict[str, object]]:
    private_root = f"files/device_eval/batch_{batch_index:06d}"
    absolute_root = f"{app_data_dir}/{private_root}"
    with tempfile.TemporaryDirectory(prefix="srt-android-eval-") as temporary:
        _log(
            f"PREPARE batch {batch_index + 1}: mode={mode}, "
            f"samples={len(samples)}, host_dir={temporary}"
        )
        prepared = prepare_batch(
            samples,
            mode=mode,
            destination=Path(temporary) / "batch",
            target_fps=video_target_fps,
            video_sequence_mode=video_sequence_mode,
            pose_interval=video_pose_interval,
            face_interval=video_face_interval,
            hand_detection_confidence=hand_detection_confidence,
            dump_features=feature_alignment_dir is not None,
        )
        _stage_file(
            adb=adb,
            serial=serial,
            host_path=prepared.manifest_path,
            private_relative_path=f"{private_root}/manifest.json",
            temporary_name=f"srt_eval_{os.getpid()}_{batch_index}_manifest",
        )
        for transfer_index, transfer in enumerate(prepared.transfers):
            _log(
                f"TRANSFER batch {batch_index + 1} input "
                f"{transfer_index + 1}/{len(prepared.transfers)}"
            )
            _stage_file(
                adb=adb,
                serial=serial,
                host_path=transfer.host_path,
                private_relative_path=f"{private_root}/{transfer.device_relative_path}",
                temporary_name=(
                    f"srt_eval_{os.getpid()}_{batch_index}_{transfer_index}"
                ),
            )
        command = build_instrumentation_command(
            adb=adb,
            serial=serial,
            manifest_path=f"{absolute_root}/manifest.json",
            output_path=f"{absolute_root}/results.json",
            torch_threads=torch_threads,
        )
        keep_alive_started = False

        def handle_instrumentation_output(line: str) -> None:
            nonlocal keep_alive_started
            if KEEP_ALIVE_HOST_START_MARKER not in line or keep_alive_started:
                return
            _log(
                f"KEEP-ALIVE batch {batch_index + 1}: Android requested host UI launch"
            )
            _run(
                build_keep_alive_start_command(adb=adb, serial=serial),
                label=f"Launch evaluation UI for batch {batch_index + 1}",
                timeout_seconds=15.0,
            )
            keep_alive_started = True

        try:
            instrumentation = _run(
                command,
                stream=True,
                label=f"Android evaluation batch {batch_index + 1}",
                timeout_seconds=instrumentation_timeout_seconds,
                output_line_callback=handle_instrumentation_output,
            )
            validate_instrumentation_output(instrumentation.stdout)
            payload = _read_private_json(
                adb, serial, f"{private_root}/results.json"
            )
            if payload.get("mode") != mode:
                raise RuntimeError("device result mode does not match the requested mode")
            records = payload.get("records")
            if not isinstance(records, list):
                raise RuntimeError("device result does not contain a records list")
            _log(
                f"RESULT batch {batch_index + 1}: received {len(records)} records"
            )
            if feature_alignment_dir is not None:
                feature_alignment_dir.mkdir(parents=True, exist_ok=True)
                for record in records:
                    sample_id = str(record.get("sample_id", "sample"))
                    safe_name = safe_feature_dump_name(sample_id)
                    for kind in ("raw", "model"):
                        device_field = f"{kind}_feature_dump"
                        relative = record.get(device_field)
                        if not relative:
                            continue
                        relative_path = str(relative).replace("\\", "/")
                        if relative_path.startswith("/") or ".." in relative_path.split("/"):
                            raise RuntimeError(
                                f"unsafe device feature dump path: {relative_path}"
                            )
                        host_path = feature_alignment_dir / f"{safe_name}_{kind}.srtf"
                        host_path.write_bytes(
                            _read_private_bytes(
                                adb,
                                serial,
                                f"{private_root}/{relative_path}",
                            )
                        )
                        record[f"android_{kind}_feature_path"] = str(
                            host_path.resolve()
                        )
            return records
        except TimeoutError:
            _log(
                f"TIMEOUT batch {batch_index + 1}: force-stopping {TARGET_PACKAGE} "
                "to release a blocked Android Lite runtime"
            )
            subprocess.run(
                _adb_prefix(adb, serial)
                + ["shell", "am", "force-stop", TARGET_PACKAGE],
                capture_output=True,
            )
            raise
        finally:
            if not keep_device_files:
                _log(f"CLEAN device batch directory {private_root}")
                subprocess.run(
                    _adb_prefix(adb, serial)
                    + [
                        "shell",
                        "run-as",
                        TARGET_PACKAGE,
                        "rm",
                        "-r",
                        private_root,
                    ],
                    capture_output=True,
                )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("features", "video"), default="video")
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="number of samples; use 0 for the complete split (default: 10)",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", help="ADB serial when multiple devices are attached")
    parser.add_argument("--adb", type=Path)
    parser.add_argument("--gradle", type=Path)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument(
        "--torch-threads",
        type=int,
        choices=(1, 2, 3, 4),
        help="override PyTorch native inference threads for device benchmarking",
    )
    parser.add_argument(
        "--video-target-fps",
        type=float,
        default=15.0,
        help="video sampling rate from 10 through 15 FPS (default: 15)",
    )
    parser.add_argument(
        "--video-sequence-mode",
        choices=sorted(VIDEO_SEQUENCE_MODES),
        default="endpoint",
        help=(
            "sequence construction for video evaluation: production endpoint "
            "segmentation or whole-clip offline-aligned interpolation "
            "(default: endpoint)"
        ),
    )
    parser.add_argument(
        "--video-pose-interval",
        type=int,
        default=3,
        help="run pose detection every N sampled frames (default: 3)",
    )
    parser.add_argument(
        "--video-face-interval",
        type=int,
        default=5,
        help="run face detection every N sampled frames (default: 5)",
    )
    parser.add_argument(
        "--hand-detection-confidence",
        type=float,
        default=0.5,
        help=(
            "HandLandmarker detection, presence, and tracking confidence; "
            "does not change Pose/Face thresholds (default: 0.5)"
        ),
    )
    parser.add_argument(
        "--feature-alignment-dir",
        type=Path,
        help=(
            "store raw/model-ready Android SRTF dumps and write a desktop "
            "alignment report; requires video whole_clip_aligned mode"
        ),
    )
    parser.add_argument(
        "--instrumentation-timeout-seconds",
        type=float,
        default=120.0,
        help="hard timeout for each Android instrumentation batch; use 0 to disable (default: 120)",
    )
    parser.add_argument(
        "--max-batch-attempts",
        type=int,
        default=DEFAULT_MAX_BATCH_ATTEMPTS,
        help="attempts before recording a timed-out batch as failed (default: 2)",
    )
    parser.add_argument("--keep-device-files", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from a compatible incomplete output checkpoint",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=PROJECT_ROOT / "data" / "CSL" / "csl-daily.json",
    )
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "CSL" / "video",
    )
    parser.add_argument(
        "--skeleton-dir",
        type=Path,
        default=PROJECT_ROOT / "processed" / "csl_daily" / "skeletons77",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.limit < 0:
        raise ValueError("--limit cannot be negative")
    if args.instrumentation_timeout_seconds < 0:
        raise ValueError("--instrumentation-timeout-seconds cannot be negative")
    if args.max_batch_attempts <= 0:
        raise ValueError("--max-batch-attempts must be positive")
    if not 10.0 <= args.video_target_fps <= 15.0:
        raise ValueError("--video-target-fps must be between 10 and 15")
    if not 1 <= args.video_pose_interval <= 15:
        raise ValueError("--video-pose-interval must be between 1 and 15")
    if not 1 <= args.video_face_interval <= 15:
        raise ValueError("--video-face-interval must be between 1 and 15")
    if not 0.1 <= args.hand_detection_confidence <= 0.9:
        raise ValueError("--hand-detection-confidence must be between 0.1 and 0.9")
    if args.feature_alignment_dir is not None and (
        args.mode != "video" or args.video_sequence_mode != "whole_clip_aligned"
    ):
        raise ValueError(
            "--feature-alignment-dir requires --mode video "
            "--video-sequence-mode whole_clip_aligned"
        )
    if args.instrumentation_timeout_seconds == 0:
        args.instrumentation_timeout_seconds = None
    _log(
        f"CONFIG mode={args.mode}, split={args.split}, limit={args.limit}, "
        f"batch_size={args.batch_size}, "
        f"torch_threads={args.torch_threads}, "
        f"video_target_fps={args.video_target_fps}, "
        f"video_sequence_mode={args.video_sequence_mode}, "
        f"video_pose_interval={args.video_pose_interval}, "
        f"video_face_interval={args.video_face_interval}, "
        f"hand_detection_confidence={args.hand_detection_confidence}, "
        f"instrumentation_timeout_seconds={args.instrumentation_timeout_seconds}"
    )
    adb = resolve_adb(explicit=args.adb)
    _log(f"ADB resolved: {adb}")
    serial = select_device(_connected_devices(adb), args.device)
    _log(f"DEVICE selected: {serial}")
    if not args.skip_build:
        gradle = _resolve_gradle(args.gradle)
        _log(f"GRADLE resolved: {gradle}")
        _install_test_apks(gradle, adb, serial)
    else:
        _log("SKIP APK build/install (--skip-build)")
    app_data_dir = _app_data_dir(adb, serial)
    _log(f"APP private directory: {app_data_dir}")

    source_dir = args.video_dir if args.mode == "video" else args.skeleton_dir
    suffix = ".mp4" if args.mode == "video" else ".npy"
    samples = select_evaluation_samples(
        args.annotations,
        source_dir,
        split=args.split,
        suffix=suffix,
        limit=args.limit or None,
    )
    _log(f"DATASET selected: {len(samples)} samples from {source_dir}")
    output = args.output or (
        PROJECT_ROOT / "output" / f"android_{args.mode}_{args.split}_evaluation.json"
    )
    records = (
        load_resume_records(
            output,
            mode=args.mode,
            split=args.split,
            video_sequence_mode=args.video_sequence_mode,
            samples=samples,
            video_target_fps=args.video_target_fps,
            video_pose_interval=args.video_pose_interval,
            video_face_interval=args.video_face_interval,
            hand_detection_confidence=args.hand_detection_confidence,
            torch_threads=args.torch_threads,
        )
        if args.resume
        else []
    )
    if records:
        _log(f"RESUME loaded {len(records)} completed samples from {output.resolve()}")
    pending_samples = samples[len(records) :]
    batch_index_offset = len(records)
    for local_batch_index, batch in enumerate(
        chunk_samples(pending_samples, args.batch_size)
    ):
        batch_index = batch_index_offset + local_batch_index
        _log(
            f"BATCH {batch_index + 1} start: "
            f"{len(records) + 1}-{len(records) + len(batch)} / {len(samples)}"
        )
        try:
            batch_records = retry_timeouts(
                lambda: _evaluate_batch(
                    adb=adb,
                    serial=serial,
                    app_data_dir=app_data_dir,
                    batch_index=batch_index,
                    mode=args.mode,
                    video_target_fps=args.video_target_fps,
                    video_sequence_mode=args.video_sequence_mode,
                    video_pose_interval=args.video_pose_interval,
                    video_face_interval=args.video_face_interval,
                    hand_detection_confidence=args.hand_detection_confidence,
                    torch_threads=args.torch_threads,
                    feature_alignment_dir=args.feature_alignment_dir,
                    samples=batch,
                    keep_device_files=args.keep_device_files,
                    instrumentation_timeout_seconds=args.instrumentation_timeout_seconds,
                ),
                max_attempts=args.max_batch_attempts,
                on_timeout=lambda error: _log(
                    f"RETRY batch {batch_index + 1} after timeout: {error}"
                ),
            )
        except TimeoutError as error:
            _log(
                f"GIVE UP batch {batch_index + 1} after "
                f"{args.max_batch_attempts} attempts"
            )
            batch_records = [
                {
                    "sample_id": sample.sample_id,
                    "reference": sample.reference,
                    "prediction": "",
                    "error": str(error),
                }
                for sample in batch
            ]
        records.extend(batch_records)
        write_evaluation_checkpoint(
            output=output,
            serial=serial,
            mode=args.mode,
            split=args.split,
            requested_samples=len(samples),
            records=records,
            complete=False,
            torch_threads=args.torch_threads,
            video_sequence_mode=(
                args.video_sequence_mode if args.mode == "video" else None
            ),
            video_target_fps=(args.video_target_fps if args.mode == "video" else None),
            video_pose_interval=(
                args.video_pose_interval if args.mode == "video" else None
            ),
            video_face_interval=(
                args.video_face_interval if args.mode == "video" else None
            ),
            hand_detection_confidence=(
                args.hand_detection_confidence if args.mode == "video" else None
            ),
        )
        _log(f"CHECKPOINT written: {output.resolve()}")
        _log(f"BATCH {batch_index + 1} complete: total_records={len(records)}")

    _log("METRICS aggregating WER, exact sentence accuracy, failures, and latency")
    payload = write_evaluation_checkpoint(
        output=output,
        serial=serial,
        mode=args.mode,
        split=args.split,
        requested_samples=len(samples),
        records=records,
        complete=True,
        torch_threads=args.torch_threads,
        video_sequence_mode=(
            args.video_sequence_mode if args.mode == "video" else None
        ),
        video_target_fps=(args.video_target_fps if args.mode == "video" else None),
        video_pose_interval=(
            args.video_pose_interval if args.mode == "video" else None
        ),
        video_face_interval=(
            args.video_face_interval if args.mode == "video" else None
        ),
        hand_detection_confidence=(
            args.hand_detection_confidence if args.mode == "video" else None
        ),
    )
    _log(f"OUTPUT written: {output.resolve()}")
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    if args.feature_alignment_dir is not None:
        alignment_pairs = []
        for record in records:
            raw_path = record.get("android_raw_feature_path")
            model_path = record.get("android_model_feature_path")
            if not raw_path or not model_path or record.get("error"):
                continue
            offline_path = args.skeleton_dir / f"{record['sample_id']}.npy"
            if not offline_path.is_file():
                raise FileNotFoundError(
                    f"missing desktop feature for alignment: {offline_path}"
                )
            alignment_pairs.append(
                {
                    "sample_id": record["sample_id"],
                    "raw": Path(str(raw_path)),
                    "model": Path(str(model_path)),
                    "offline": offline_path,
                }
            )
        alignment = summarize_feature_alignment(alignment_pairs)
        alignment_output = args.feature_alignment_dir / "feature_alignment_summary.json"
        alignment_temporary = alignment_output.with_suffix(".json.tmp")
        alignment_temporary.write_text(
            json.dumps(alignment, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(alignment_temporary, alignment_output)
        _log(f"FEATURE ALIGNMENT written: {alignment_output.resolve()}")
    _log("EVALUATION complete")


if __name__ == "__main__":
    main()
