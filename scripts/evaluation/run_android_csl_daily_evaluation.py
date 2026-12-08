"""Run CSL-Daily fixed-feature or full-video evaluation on an Android device."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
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
from typing import Callable, Iterable, Mapping, Sequence, TypeVar


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.deploy.csl_daily_contract import CONTRACT as DEPLOY_CONTRACT
from scripts.evaluation.android_eval_bundle import (
    EvaluationSample,
    VIDEO_SEQUENCE_MODES,
    prepare_batch,
    select_evaluation_samples,
)
from scripts.evaluation.android_run_contract import (
    EVALUATION_SEMANTICS,
    RUN_CONTRACT_SCHEMA_VERSION,
    SEMANTICS_SEQUENCE_MODE,
    file_sha256,
    normalize_run_contract,
    require_available_evaluation_semantics,
    run_id,
    validate_evaluation_semantics,
    validate_lifecycle_record,
    validate_run_contract,
)
from scripts.evaluation.csl_daily_device_metrics import summarize_device_results
from scripts.evaluation.csl_daily_feature_alignment import summarize_feature_alignment
from scripts.evaluation.android_oracle_ladder import validate_l0_protocol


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
TARGET_APK = ANDROID_DIR / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"
TEST_APK = (
    ANDROID_DIR
    / "app"
    / "build"
    / "outputs"
    / "apk"
    / "androidTest"
    / "debug"
    / "app-debug-androidTest.apk"
)
T = TypeVar("T")
FRONT_ENDS = frozenset({"three_tasks", "holistic_canary"})
FRONT_END_VARIANTS = {
    "three_tasks": "threeTasksDebug",
    "holistic_canary": "holisticCanaryDebug",
}


def android_variant(front_end: str) -> str:
    try:
        return FRONT_END_VARIANTS[front_end]
    except KeyError as error:
        raise ValueError(f"unsupported Android front end: {front_end}") from error


def validate_front_end_schedule(
    front_end: str,
    pose_interval: int,
    face_interval: int,
) -> None:
    android_variant(front_end)
    if front_end == "holistic_canary" and (pose_interval != 1 or face_interval != 1):
        raise ValueError(
            "holistic_canary produces pose and face on every sampled frame; "
            "use --video-pose-interval 1 --video-face-interval 1"
        )


@dataclass(frozen=True)
class AndroidArtifacts:
    target_apk: Path
    test_apk: Path
    gradle_tasks: tuple[str, str]


def android_artifacts(front_end: str) -> AndroidArtifacts:
    variant = android_variant(front_end)
    flavor = variant.removesuffix("Debug")
    task_variant = variant[0].upper() + variant[1:]
    return AndroidArtifacts(
        target_apk=(
            ANDROID_DIR
            / "app"
            / "build"
            / "outputs"
            / "apk"
            / flavor
            / "debug"
            / f"app-{flavor}-debug.apk"
        ),
        test_apk=(
            ANDROID_DIR
            / "app"
            / "build"
            / "outputs"
            / "apk"
            / "androidTest"
            / flavor
            / "debug"
            / f"app-{flavor}-debug-androidTest.apk"
        ),
        gradle_tasks=(
            f"assemble{task_variant}",
            f"assemble{task_variant}AndroidTest",
        ),
    )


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


def _dependency_version(build_script: str, coordinate: str) -> str:
    match = re.search(rf"{re.escape(coordinate)}:([^\"')]+)", build_script)
    if match is None:
        raise ValueError(f"Android dependency version is missing for {coordinate}")
    return match.group(1)


def _resolve_bundled_acoustic_model(assets: Path) -> Path:
    legacy_ptl = assets / DEPLOY_CONTRACT.output_path.name
    if legacy_ptl.is_file():
        return legacy_ptl
    preferred_onnx = assets / "csl_daily_holistic77_conformer3_d7v2_int8_qdq.onnx"
    if preferred_onnx.is_file():
        return preferred_onnx
    onnx_candidates = sorted(assets.glob("csl_daily_*.onnx"))
    if onnx_candidates:
        return onnx_candidates[0]
    raise FileNotFoundError(
        f"no bundled CSL-Daily acoustic model found in {assets} "
        f"(checked {legacy_ptl.name} and csl_daily_*.onnx)"
    )


def _optional_dependency_version(build_script: str, coordinate: str) -> str | None:
    try:
        return _dependency_version(build_script, coordinate)
    except ValueError:
        return None


def build_android_run_contract(
    *,
    project_root: Path,
    apk: Path,
    test_apk: Path | None = None,
    evaluation_semantics: str,
    video_target_fps: float,
    video_pose_interval: int,
    video_face_interval: int,
    hand_detection_confidence: float,
    hand_presence_confidence: float | None = None,
    hand_tracking_confidence: float | None = None,
    torch_threads: int | None,
    front_end: str = "three_tasks",
    git_commit: str | None = None,
) -> dict[str, object]:
    """Fingerprint the exact Android artifacts and every evaluation policy knob."""
    root = Path(project_root)
    assets = root / "android" / "app" / "src" / "main" / "assets"
    bundled_model = _resolve_bundled_acoustic_model(assets)
    build_script = (root / "android" / "app" / "build.gradle.kts").read_text(
        encoding="utf-8"
    )
    if git_commit is None:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            capture_output=True,
        )
        if completed.returncode != 0 or not completed.stdout.strip():
            raise RuntimeError("unable to resolve git commit for Android run contract")
        git_commit = completed.stdout.strip()
    effective_presence_confidence = (
        hand_detection_confidence
        if hand_presence_confidence is None
        else hand_presence_confidence
    )
    effective_tracking_confidence = (
        hand_detection_confidence
        if hand_tracking_confidence is None
        else hand_tracking_confidence
    )
    if front_end not in FRONT_ENDS:
        raise ValueError(f"unsupported Android front end: {front_end}")
    dependency_configuration = (
        "threeTasksImplementation"
        if front_end == "three_tasks"
        else "holisticCanaryImplementation"
    )
    version_match = re.search(
        rf'{dependency_configuration}["\')]*\s*\(\s*["\']com\.google\.mediapipe:tasks-vision:([^"\']+)',
        build_script,
    )
    mediapipe_version = (
        version_match.group(1)
        if version_match is not None
        else _dependency_version(build_script, "com.google.mediapipe:tasks-vision")
    )
    onnxruntime_version = _optional_dependency_version(
        build_script, "com.microsoft.onnxruntime:onnxruntime-android"
    )
    contract: dict[str, object] = {
        "schema_version": RUN_CONTRACT_SCHEMA_VERSION,
        "front_end": front_end,
        "apk_sha256": file_sha256(apk),
        "model_asset": bundled_model.name,
        "ptl_sha256": file_sha256(bundled_model),
        "vocab_sha256": file_sha256(assets / "csl_daily_gloss_vocab.txt"),
        "mediapipe_version": mediapipe_version,
        "pytorch_lite_version": (
            _optional_dependency_version(
                build_script, "org.pytorch:pytorch_android_lite"
            )
            or "removed"
        ),
        **(
            {"onnxruntime_version": onnxruntime_version}
            if onnxruntime_version is not None
            else {}
        ),
        "decoder_temperature": DEPLOY_CONTRACT.temperature,
        "decoder_blank_bias": DEPLOY_CONTRACT.blank_bias,
        "decoder_beam_width": DEPLOY_CONTRACT.beam_width,
        "decoder_token_top_k": DEPLOY_CONTRACT.token_top_k,
        "decoder_blank_id": DEPLOY_CONTRACT.blank_id,
        "decoder_token_min_id": DEPLOY_CONTRACT.token_min_id,
        "decoder_token_max_id": DEPLOY_CONTRACT.token_max_id,
        "geometry": {
            "coordinate_space": "mediapipe_normalized",
            "channels": 3,
            "points": 77,
        },
        "mirroring": {
            "input_mirrored": False,
            "handedness": "signer_anatomical",
        },
        "crop": {"policy": "full_decoded_frame"},
        "video_target_fps": float(video_target_fps),
        "scheduling": {
            "hand_interval": 1,
            "pose_interval": int(video_pose_interval),
            "face_interval": int(video_face_interval),
            "hand_detection_confidence": float(hand_detection_confidence),
            "hand_presence_confidence": float(effective_presence_confidence),
            "hand_tracking_confidence": float(effective_tracking_confidence),
            "torch_threads": torch_threads,
        },
        "repair_mode": (
            "whole_clip_edge_fill_linear_interpolation"
            if evaluation_semantics == "quality_whole_clip"
            else "endpoint_online_repair"
        ),
        "evaluation_semantics": evaluation_semantics,
        "git_commit": git_commit,
    }
    if front_end == "three_tasks":
        contract.update(
            {
                "hand_task_sha256": file_sha256(assets / "hand_landmarker.task"),
                "pose_task_sha256": file_sha256(assets / "pose_landmarker_lite.task"),
                "face_task_sha256": file_sha256(assets / "face_landmarker.task"),
            }
        )
    else:
        holistic_assets = (
            root / "android" / "app" / "src" / "holisticCanary" / "assets"
        )
        contract["holistic_task_sha256"] = file_sha256(
            holistic_assets / "holistic_landmarker.task"
        )
    if test_apk is not None:
        contract["test_apk_sha256"] = file_sha256(test_apk)
    validate_run_contract(contract)
    return contract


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
    hand_presence_confidence: float | None = None,
    hand_tracking_confidence: float | None = None,
    front_end: str | None = None,
    evaluation_semantics: str | None = None,
    run_contract: Mapping[str, object] | None = None,
) -> dict[str, object]:
    if evaluation_semantics is not None or run_contract is not None:
        validate_evaluation_semantics(
            mode=mode,
            evaluation_semantics=evaluation_semantics,
            sequence_mode=video_sequence_mode,
        )
    if evaluation_semantics is not None and run_contract is None:
        raise ValueError(
            "explicit evaluation semantics require an immutable run contract; "
            "legacy schema v1 cannot carry new P0 semantics"
        )
    if run_contract is not None:
        validate_run_contract(run_contract)
        if run_contract["evaluation_semantics"] != evaluation_semantics:
            raise ValueError("run contract evaluation semantics do not match checkpoint")
        for record in records:
            validate_lifecycle_record(
                record,
                evaluation_semantics=evaluation_semantics,
            )
    successful = [record for record in records if not record.get("error")]
    summary = summarize_device_results(records) if successful else None
    payload: dict[str, object] = {
        "schema_version": 2 if run_contract is not None else 1,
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
    if mode == "video" and front_end is not None:
        if front_end not in FRONT_ENDS:
            raise ValueError(f"unsupported Android front end: {front_end}")
        payload["front_end"] = front_end
    if mode == "video" and video_target_fps is not None:
        payload["video_target_fps"] = float(video_target_fps)
    if mode == "video" and video_pose_interval is not None:
        payload["video_pose_interval"] = int(video_pose_interval)
    if mode == "video" and video_face_interval is not None:
        payload["video_face_interval"] = int(video_face_interval)
    if mode == "video" and hand_detection_confidence is not None:
        payload["hand_detection_confidence"] = float(hand_detection_confidence)
    if mode == "video" and hand_presence_confidence is not None:
        payload["hand_presence_confidence"] = float(hand_presence_confidence)
    if mode == "video" and hand_tracking_confidence is not None:
        payload["hand_tracking_confidence"] = float(hand_tracking_confidence)
    if mode == "video" and evaluation_semantics is not None:
        payload["evaluation_semantics"] = evaluation_semantics
    if run_contract is not None:
        payload["run_contract"] = normalize_run_contract(run_contract)
        payload["run_id"] = run_id(run_contract)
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


def validate_device_batch_result(
    payload: Mapping[str, object],
    *,
    mode: str,
    evaluation_semantics: str | None,
    run_contract: Mapping[str, object] | None,
) -> list[dict[str, object]]:
    """Bind device output to its manifest contract and reconcile every record."""
    expected_schema = 2 if run_contract is not None else 1
    if payload.get("schema_version") != expected_schema:
        raise RuntimeError("device result schema version does not match the request")
    if payload.get("mode") != mode:
        raise RuntimeError("device result mode does not match the requested mode")
    if run_contract is not None:
        if payload.get("evaluation_semantics") != evaluation_semantics:
            raise RuntimeError("device result evaluation semantics do not match")
        if payload.get("run_id") != run_id(run_contract):
            raise RuntimeError("device result run ID does not match the requested contract")
        stored_contract = payload.get("run_contract")
        if not isinstance(stored_contract, dict):
            raise RuntimeError("device result is missing its run contract")
        try:
            stored_run_id = run_id(stored_contract)
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"device result has an invalid run contract: {error}") from error
        if stored_run_id != payload.get("run_id"):
            raise RuntimeError("device result run contract does not match its run ID")
    records = payload.get("records")
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        raise RuntimeError("device result does not contain a records list")
    if run_contract is not None:
        for record in records:
            try:
                validate_lifecycle_record(
                    record,
                    evaluation_semantics=evaluation_semantics,
                )
            except ValueError as error:
                raise RuntimeError(f"invalid device lifecycle record: {error}") from error
    return [dict(record) for record in records]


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
    hand_presence_confidence: float | None = None,
    hand_tracking_confidence: float | None = None,
    front_end: str | None = None,
    torch_threads: int | None = None,
    evaluation_semantics: str | None = None,
    run_contract: Mapping[str, object] | None = None,
) -> list[dict[str, object]]:
    """Load a compatible sequential checkpoint prefix for an interrupted run."""
    output = Path(output)
    if not output.is_file():
        return []
    payload = json.loads(output.read_text(encoding="utf-8"))
    expected_schema = 2 if run_contract is not None else 1
    if payload.get("schema_version") != expected_schema:
        raise ValueError("resume checkpoint has an unsupported schema version")
    if payload.get("mode") != mode:
        raise ValueError("resume checkpoint mode does not match the requested mode")
    if payload.get("split") != split:
        raise ValueError("resume checkpoint split does not match the requested split")
    records = payload.get("records")
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        raise ValueError("resume checkpoint records must be a list of objects")
    previous_requested = payload.get("requested_samples")
    expands_completed_checkpoint = (
        isinstance(previous_requested, int)
        and not isinstance(previous_requested, bool)
        and 0 < previous_requested < len(samples)
        and payload.get("complete") is True
        and payload.get("completed_samples") == previous_requested
        and len(records) == previous_requested
    )
    if previous_requested != len(samples) and not expands_completed_checkpoint:
        raise ValueError("resume checkpoint sample count does not match the dataset selection")
    if "torch_threads" not in payload:
        raise ValueError("resume checkpoint is missing Torch thread count")
    if payload.get("torch_threads") != torch_threads:
        raise ValueError("resume checkpoint Torch thread count does not match")
    if mode == "video" and payload.get("video_sequence_mode") != video_sequence_mode:
        raise ValueError("resume checkpoint video sequence mode does not match")
    if mode == "video" and front_end is not None and payload.get("front_end") != front_end:
        raise ValueError("resume checkpoint front end does not match")
    if run_contract is not None:
        validate_evaluation_semantics(
            mode=mode,
            evaluation_semantics=evaluation_semantics,
            sequence_mode=video_sequence_mode,
        )
        validate_run_contract(run_contract)
        if payload.get("evaluation_semantics") != evaluation_semantics:
            raise ValueError("resume checkpoint evaluation semantics do not match")
        if payload.get("run_id") != run_id(run_contract):
            raise ValueError("resume checkpoint run ID does not match")
        stored_contract = payload.get("run_contract")
        if not isinstance(stored_contract, dict):
            raise ValueError("resume checkpoint is missing its run contract")
        if run_id(stored_contract) != payload.get("run_id"):
            raise ValueError("resume checkpoint run contract does not match its run ID")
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
    if mode == "video" and hand_presence_confidence is not None and not math.isclose(
        float(payload.get("hand_presence_confidence", float("nan"))),
        hand_presence_confidence,
    ):
        raise ValueError("resume checkpoint hand presence confidence does not match")
    if mode == "video" and hand_tracking_confidence is not None and not math.isclose(
        float(payload.get("hand_tracking_confidence", float("nan"))),
        hand_tracking_confidence,
    ):
        raise ValueError("resume checkpoint hand tracking confidence does not match")
    expected_ids = [sample.sample_id for sample in samples]
    actual_ids = [str(record.get("sample_id", "")) for record in records]
    if actual_ids != expected_ids[: len(actual_ids)]:
        raise ValueError("resume checkpoint records are not a prefix of selected samples")
    if run_contract is not None:
        for record in records:
            validate_lifecycle_record(
                record,
                evaluation_semantics=evaluation_semantics,
            )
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


def _install_test_apks(
    gradle: Path,
    adb: Path,
    serial: str,
    artifacts: AndroidArtifacts,
) -> None:
    _run(
        [str(gradle), *artifacts.gradle_tasks],
        cwd=ANDROID_DIR,
        stream=True,
        label="Gradle APK build",
    )
    target_apk = artifacts.target_apk
    test_apk = artifacts.test_apk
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
    timeout_seconds: float = 60.0,
) -> bytes:
    command = _adb_prefix(adb, serial) + [
        "exec-out",
        "run-as",
        TARGET_PACKAGE,
        "cat",
        private_relative_path,
    ]
    _log(f"START Retrieve device feature dump: {private_relative_path}")
    try:
        completed = subprocess.run(command, capture_output=True, timeout=timeout_seconds)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"timed out retrieving device feature dump {private_relative_path}"
        ) from error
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


def _safe_private_relative_path(value: object) -> str:
    relative = str(value).replace("\\", "/")
    parts = relative.split("/")
    if not relative or relative.startswith("/") or any(part in {"", ".", ".."} for part in parts):
        raise RuntimeError(f"unsafe device oracle artifact path: {relative}")
    return relative


def publish_oracle_directory(
    staging: Path,
    destination: Path,
    *,
    max_attempts: int = 6,
    retry_delay_seconds: float = 0.1,
) -> None:
    """Atomically publish one Oracle directory despite transient Windows locks."""
    if max_attempts <= 0:
        raise ValueError("oracle publish max_attempts must be positive")
    for attempt in range(1, max_attempts + 1):
        try:
            Path(staging).replace(destination)
            return
        except PermissionError as error:
            if Path(destination).exists():
                raise RuntimeError(
                    f"refusing to overwrite existing oracle destination: {destination}"
                ) from error
            if attempt == max_attempts:
                raise RuntimeError(
                    f"unable to publish oracle directory after {max_attempts} attempts: "
                    f"{destination}"
                ) from error
            delay = retry_delay_seconds * (2 ** (attempt - 1))
            _log(
                f"RETRY oracle directory publish {attempt + 1}/{max_attempts} "
                f"after transient permission error: {destination}"
            )
            time.sleep(delay)


def retrieve_oracle_ladder(
    *,
    adb: Path,
    serial: str,
    private_root: str,
    record: Mapping[str, object],
    output_root: Path,
    run_id: str,
) -> Path:
    """Pull a complete manifest-bound L0-L5 ladder before device cleanup."""
    if re.fullmatch(r"[0-9a-f]{64}", run_id) is None:
        raise RuntimeError("oracle run_id must be a SHA-256 digest")
    sample_id = str(record.get("sample_id", ""))
    if not sample_id or safe_feature_dump_name(sample_id) != sample_id:
        raise RuntimeError(f"unsafe oracle sample ID: {sample_id}")
    manifest_relative = _safe_private_relative_path(record.get("oracle_ladder_dump", ""))
    expected_manifest_hash = record.get("oracle_ladder_sha256")
    if not isinstance(expected_manifest_hash, str) or re.fullmatch(
        r"[0-9a-f]{64}", expected_manifest_hash
    ) is None:
        raise RuntimeError("oracle record is missing its manifest SHA-256")
    manifest_bytes = _read_private_bytes(
        adb, serial, f"{private_root}/{manifest_relative}"
    )
    if hashlib.sha256(manifest_bytes).hexdigest() != expected_manifest_hash:
        raise RuntimeError("device oracle manifest SHA-256 mismatch")
    try:
        manifest = json.loads(manifest_bytes)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"invalid device oracle manifest: {error}") from error
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("complete") is not True
        or manifest.get("sample_id") != sample_id
        or manifest.get("run_id") != run_id
    ):
        raise RuntimeError("device oracle manifest is incomplete or bound to another run/sample")
    try:
        validate_l0_protocol(manifest.get("l0_protocol"))
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"device oracle manifest has invalid L0 protocol: {error}") from error
    layers = manifest.get("layers")
    if not isinstance(layers, Mapping) or set(layers) != {"L0", "L1", "L2", "L3", "L4", "L5"}:
        raise RuntimeError("device oracle manifest must contain exactly L0-L5")
    artifacts: list[Mapping[str, object]] = []
    for layer_name in ("L0", "L1", "L2", "L4", "L5"):
        entry = layers[layer_name]
        if not isinstance(entry, Mapping):
            raise RuntimeError(f"invalid {layer_name} oracle artifact")
        artifacts.append(entry)
    l3 = layers["L3"]
    streams = l3.get("streams") if isinstance(l3, Mapping) else None
    if not isinstance(streams, Mapping) or set(streams) != {"joint", "bone", "motion"}:
        raise RuntimeError("L3 must contain joint, bone, and motion artifacts")
    artifacts.extend(streams.values())

    run_directory = Path(output_root) / run_id
    run_directory.mkdir(parents=True, exist_ok=True)
    destination = run_directory / sample_id
    if destination.exists():
        if (destination / "oracle_manifest.json").read_bytes() != manifest_bytes:
            raise RuntimeError(f"immutable oracle destination already differs: {destination}")
        return destination
    with tempfile.TemporaryDirectory(prefix=f".{sample_id}-", dir=run_directory) as temporary:
        staging = Path(temporary) / sample_id
        staging.mkdir()
        (staging / "oracle_manifest.json").write_bytes(manifest_bytes)
        fetched: dict[str, bytes] = {}
        seen_paths: set[str] = set()
        for artifact in artifacts:
            relative = _safe_private_relative_path(artifact.get("path", ""))
            if not relative.startswith(f"oracle/{sample_id}/"):
                raise RuntimeError(f"oracle artifact is outside deterministic sample namespace: {relative}")
            if relative in seen_paths:
                raise RuntimeError(f"oracle artifact path is reused across layers: {relative}")
            seen_paths.add(relative)
            expected_hash = artifact.get("sha256")
            expected_size = artifact.get("size")
            if (not isinstance(expected_hash, str) or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None
                    or not isinstance(expected_size, int) or expected_size <= 0):
                raise RuntimeError(f"oracle artifact requires valid SHA-256 and positive size: {relative}")
            payload = _read_private_bytes(adb, serial, f"{private_root}/{relative}")
            if len(payload) != expected_size:
                raise RuntimeError(f"oracle artifact size mismatch: {relative}")
            if hashlib.sha256(payload).hexdigest() != expected_hash:
                raise RuntimeError(f"oracle artifact SHA-256 mismatch: {relative}")
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        publish_oracle_directory(staging, destination)
    return destination


def resolve_oracle_alignment_paths(
    oracle_directory: Path,
    *,
    sample_id: str,
) -> dict[str, Path]:
    """Resolve and re-verify the L1/L2 files in a retrieved Oracle ladder."""
    manifest_path = Path(oracle_directory) / "oracle_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_bytes())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"unable to read retrieved oracle manifest: {manifest_path}") from error
    if not isinstance(manifest, Mapping) or manifest.get("sample_id") != sample_id:
        raise RuntimeError("retrieved oracle manifest is bound to another sample")
    layers = manifest.get("layers")
    if not isinstance(layers, Mapping):
        raise RuntimeError("retrieved oracle manifest has no layers")

    resolved: dict[str, Path] = {}
    root = Path(oracle_directory).resolve()
    expected_prefix = f"oracle/{sample_id}/"
    for kind, layer_name in (("raw", "L1"), ("model", "L2")):
        artifact = layers.get(layer_name)
        if not isinstance(artifact, Mapping):
            raise RuntimeError(f"retrieved oracle manifest has no {layer_name} artifact")
        try:
            relative = _safe_private_relative_path(artifact.get("path", ""))
        except RuntimeError as error:
            raise RuntimeError(
                f"unsafe oracle alignment artifact path for {layer_name}"
            ) from error
        if not relative.startswith(expected_prefix):
            raise RuntimeError(
                f"unsafe oracle alignment artifact path for {layer_name}: {relative}"
            )
        path = (root / Path(relative)).resolve()
        if root not in path.parents:
            raise RuntimeError(
                f"unsafe oracle alignment artifact path for {layer_name}: {relative}"
            )
        expected_size = artifact.get("size")
        expected_hash = artifact.get("sha256")
        if not path.is_file():
            raise RuntimeError(f"retrieved oracle alignment artifact is missing: {path}")
        payload = path.read_bytes()
        if not isinstance(expected_size, int) or len(payload) != expected_size:
            raise RuntimeError(f"retrieved oracle alignment artifact size mismatch: {path}")
        if (
            not isinstance(expected_hash, str)
            or hashlib.sha256(payload).hexdigest() != expected_hash
        ):
            raise RuntimeError(f"retrieved oracle alignment artifact SHA-256 mismatch: {path}")
        resolved[kind] = path
    return resolved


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
    hand_presence_confidence: float,
    hand_tracking_confidence: float,
    front_end: str,
    evaluation_semantics: str | None,
    run_contract: Mapping[str, object] | None,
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
            hand_presence_confidence=hand_presence_confidence,
            hand_tracking_confidence=hand_tracking_confidence,
            front_end=front_end,
            dump_features=feature_alignment_dir is not None,
            evaluation_semantics=evaluation_semantics,
            run_contract=run_contract,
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
        oracle_retrieval_complete = feature_alignment_dir is None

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
            records = validate_device_batch_result(
                payload,
                mode=mode,
                evaluation_semantics=evaluation_semantics,
                run_contract=run_contract,
            )
            _log(
                f"RESULT batch {batch_index + 1}: received {len(records)} records"
            )
            if feature_alignment_dir is not None:
                feature_alignment_dir.mkdir(parents=True, exist_ok=True)
                result_run_id = payload.get("run_id")
                if run_contract is not None and not isinstance(result_run_id, str):
                    raise RuntimeError("P0 oracle retrieval requires the device run ID")
                for record in records:
                    if run_contract is not None:
                        oracle_path = retrieve_oracle_ladder(
                            adb=adb,
                            serial=serial,
                            private_root=private_root,
                            record=record,
                            output_root=feature_alignment_dir,
                            run_id=str(result_run_id),
                        )
                        record["android_oracle_ladder_path"] = str(oracle_path.resolve())
                        alignment_paths = resolve_oracle_alignment_paths(
                            oracle_path,
                            sample_id=str(record.get("sample_id", "")),
                        )
                        for kind, path in alignment_paths.items():
                            record[f"android_{kind}_feature_path"] = str(path)
                        continue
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
                oracle_retrieval_complete = True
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
            if not keep_device_files and oracle_retrieval_complete:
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
            elif not keep_device_files:
                _log(
                    f"PRESERVE device batch directory {private_root}: "
                    "oracle retrieval did not complete"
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
        "--front-end",
        choices=sorted(FRONT_ENDS),
        default="three_tasks",
        help="isolated Android landmark front end (default: three_tasks)",
    )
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
        "--hand-presence-confidence",
        type=float,
        help="HandLandmarker presence threshold; defaults to detection confidence",
    )
    parser.add_argument(
        "--hand-tracking-confidence",
        type=float,
        help="HandLandmarker tracking threshold; defaults to detection confidence",
    )
    parser.add_argument(
        "--evaluation-semantics",
        choices=sorted(EVALUATION_SEMANTICS),
        help=(
            "required for new video evidence: deterministic quality_whole_clip "
            "or wall-clock-paced realtime_replay"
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
    validate_front_end_schedule(
        args.front_end,
        args.video_pose_interval,
        args.video_face_interval,
    )
    if not 0.1 <= args.hand_detection_confidence <= 0.9:
        raise ValueError("--hand-detection-confidence must be between 0.1 and 0.9")
    if args.hand_presence_confidence is None:
        args.hand_presence_confidence = args.hand_detection_confidence
    if args.hand_tracking_confidence is None:
        args.hand_tracking_confidence = args.hand_detection_confidence
    if not 0.1 <= args.hand_presence_confidence <= 0.9:
        raise ValueError("--hand-presence-confidence must be between 0.1 and 0.9")
    if not 0.1 <= args.hand_tracking_confidence <= 0.9:
        raise ValueError("--hand-tracking-confidence must be between 0.1 and 0.9")
    if args.mode == "video" and args.evaluation_semantics is not None:
        expected_sequence_mode = SEMANTICS_SEQUENCE_MODE[args.evaluation_semantics]
        if "--video-sequence-mode" not in sys.argv[1:]:
            args.video_sequence_mode = expected_sequence_mode
    validate_evaluation_semantics(
        mode=args.mode,
        evaluation_semantics=args.evaluation_semantics,
        sequence_mode=args.video_sequence_mode if args.mode == "video" else None,
    )
    if args.evaluation_semantics is not None:
        require_available_evaluation_semantics(args.evaluation_semantics)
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
        f"evaluation_semantics={args.evaluation_semantics}, "
        f"video_pose_interval={args.video_pose_interval}, "
        f"video_face_interval={args.video_face_interval}, "
        f"hand_detection_confidence={args.hand_detection_confidence}, "
        f"hand_presence_confidence={args.hand_presence_confidence}, "
        f"hand_tracking_confidence={args.hand_tracking_confidence}, "
        f"front_end={args.front_end}, "
        f"instrumentation_timeout_seconds={args.instrumentation_timeout_seconds}"
    )
    adb = resolve_adb(explicit=args.adb)
    _log(f"ADB resolved: {adb}")
    serial = select_device(_connected_devices(adb), args.device)
    _log(f"DEVICE selected: {serial}")
    artifacts = android_artifacts(args.front_end)
    if not args.skip_build:
        gradle = _resolve_gradle(args.gradle)
        _log(f"GRADLE resolved: {gradle}")
        _install_test_apks(gradle, adb, serial, artifacts)
    else:
        _log("SKIP APK build/install (--skip-build)")
    run_contract = (
        build_android_run_contract(
            project_root=PROJECT_ROOT,
            apk=artifacts.target_apk,
            test_apk=artifacts.test_apk,
            evaluation_semantics=args.evaluation_semantics,
            video_target_fps=args.video_target_fps,
            video_pose_interval=args.video_pose_interval,
            video_face_interval=args.video_face_interval,
            hand_detection_confidence=args.hand_detection_confidence,
            hand_presence_confidence=args.hand_presence_confidence,
            hand_tracking_confidence=args.hand_tracking_confidence,
            torch_threads=args.torch_threads,
            front_end=args.front_end,
        )
        if args.mode == "video"
        else None
    )
    if run_contract is not None:
        _log(f"RUN contract frozen: run_id={run_id(run_contract)}")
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
            hand_presence_confidence=args.hand_presence_confidence,
            hand_tracking_confidence=args.hand_tracking_confidence,
            front_end=args.front_end,
            torch_threads=args.torch_threads,
            evaluation_semantics=args.evaluation_semantics,
            run_contract=run_contract,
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
                    hand_presence_confidence=args.hand_presence_confidence,
                    hand_tracking_confidence=args.hand_tracking_confidence,
                    front_end=args.front_end,
                    evaluation_semantics=args.evaluation_semantics,
                    run_contract=run_contract,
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
            finalized_at_ms = int(time.monotonic() * 1000)
            lifecycle = (
                {
                    "camera_or_decoder_frames": 0,
                    "gate_accepted": 0,
                    "task_submitted": 0,
                    "task_callbacks": 0,
                    "task_busy_drops": 0,
                    "queue_replacements": 0,
                    "max_queue_depth": 0,
                    "retained_frame_age_ms": 0.0,
                    "finalization_started_at_ms": finalized_at_ms,
                    "finalization_completed_at_ms": finalized_at_ms,
                }
                if run_contract is not None
                else {}
            )
            batch_records = [
                {
                    "sample_id": sample.sample_id,
                    "reference": sample.reference,
                    "prediction": "",
                    "error": str(error),
                    **lifecycle,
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
            hand_presence_confidence=(
                args.hand_presence_confidence if args.mode == "video" else None
            ),
            hand_tracking_confidence=(
                args.hand_tracking_confidence if args.mode == "video" else None
            ),
            front_end=(args.front_end if args.mode == "video" else None),
            evaluation_semantics=args.evaluation_semantics,
            run_contract=run_contract,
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
        hand_presence_confidence=(
            args.hand_presence_confidence if args.mode == "video" else None
        ),
        hand_tracking_confidence=(
            args.hand_tracking_confidence if args.mode == "video" else None
        ),
        front_end=(args.front_end if args.mode == "video" else None),
        evaluation_semantics=args.evaluation_semantics,
        run_contract=run_contract,
    )
    _log(f"OUTPUT written: {output.resolve()}")
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    if args.feature_alignment_dir is not None:
        alignment_pairs = []
        for record in records:
            oracle_directory = record.get("android_oracle_ladder_path")
            if oracle_directory and not record.get("error"):
                trusted_paths = resolve_oracle_alignment_paths(
                    Path(str(oracle_directory)),
                    sample_id=str(record.get("sample_id", "")),
                )
                for kind, path in trusted_paths.items():
                    record[f"android_{kind}_feature_path"] = str(path)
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
