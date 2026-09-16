"""Immutable identity and lifecycle validation for Android evaluation runs."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Mapping


RUN_CONTRACT_SCHEMA_VERSION = 1
EVALUATION_SEMANTICS = frozenset({"quality_whole_clip", "realtime_replay"})
SEMANTICS_SEQUENCE_MODE = {
    "quality_whole_clip": "whole_clip_aligned",
    "realtime_replay": "endpoint",
}
REQUIRED_RUN_CONTRACT_FIELDS = (
    "schema_version",
    "apk_sha256",
    "ptl_sha256",
    "vocab_sha256",
    "mediapipe_version",
    "pytorch_lite_version",
    "decoder_temperature",
    "decoder_blank_bias",
    "decoder_beam_width",
    "decoder_token_top_k",
    "decoder_blank_id",
    "decoder_token_min_id",
    "decoder_token_max_id",
    "geometry",
    "mirroring",
    "crop",
    "video_target_fps",
    "scheduling",
    "repair_mode",
    "evaluation_semantics",
    "git_commit",
)
LIFECYCLE_COUNTER_FIELDS = (
    "camera_or_decoder_frames",
    "gate_accepted",
    "task_submitted",
    "task_callbacks",
    "task_busy_drops",
    "queue_replacements",
    "max_queue_depth",
)
LIFECYCLE_FIELDS = LIFECYCLE_COUNTER_FIELDS + (
    "retained_frame_age_ms",
    "finalization_started_at_ms",
    "finalization_completed_at_ms",
)
ARTIFACT_SHA256_FIELDS = (
    "apk_sha256",
    "ptl_sha256",
    "vocab_sha256",
)
OPTIONAL_ARTIFACT_SHA256_FIELDS = (
    "test_apk_sha256",
    "hand_task_sha256",
    "pose_task_sha256",
    "face_task_sha256",
    "holistic_task_sha256",
)


def validate_run_contract(contract: Mapping[str, object]) -> None:
    """Reject incomplete or non-JSON-safe run identities before evidence is written."""
    missing = [field for field in REQUIRED_RUN_CONTRACT_FIELDS if field not in contract]
    if missing:
        raise ValueError("run contract is missing required fields: " + ", ".join(missing))
    if contract["schema_version"] != RUN_CONTRACT_SCHEMA_VERSION:
        raise ValueError("unsupported run contract schema_version")
    front_end = str(contract.get("front_end", "three_tasks"))
    if front_end == "three_tasks":
        front_end_artifacts = (
            "hand_task_sha256",
            "pose_task_sha256",
            "face_task_sha256",
        )
    elif front_end == "holistic_canary":
        front_end_artifacts = ("holistic_task_sha256",)
    else:
        raise ValueError(f"unsupported Android front end: {front_end}")
    missing_front_end_artifacts = [
        field for field in front_end_artifacts if field not in contract
    ]
    if missing_front_end_artifacts:
        raise ValueError(
            "run contract is missing front-end artifacts: "
            + ", ".join(missing_front_end_artifacts)
        )
    for field in ARTIFACT_SHA256_FIELDS:
        value = contract[field]
        if not isinstance(value, str) or len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value.lower()
        ):
            raise ValueError(f"run contract {field} must be a SHA-256 hex digest")
    for field in OPTIONAL_ARTIFACT_SHA256_FIELDS:
        if field not in contract:
            continue
        value = contract[field]
        if not isinstance(value, str) or len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value.lower()
        ):
            raise ValueError(f"run contract {field} must be a SHA-256 hex digest")
    git_commit = contract["git_commit"]
    if not isinstance(git_commit, str) or re.fullmatch(
        r"(?:[0-9a-f]{40}|[0-9a-f]{64})",
        git_commit,
    ) is None:
        raise ValueError(
            "run contract git_commit must be a full lowercase 40- or 64-hex object ID"
        )
    for field in ("geometry", "mirroring", "crop", "scheduling"):
        if not isinstance(contract[field], Mapping):
            raise ValueError(f"run contract {field} must be an object")
    validate_evaluation_semantics(
        mode="video",
        evaluation_semantics=str(contract["evaluation_semantics"]),
        sequence_mode=SEMANTICS_SEQUENCE_MODE.get(str(contract["evaluation_semantics"])),
    )
    canonical_json_value = json.dumps(
        contract,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    if not canonical_json_value:
        raise ValueError("run contract must not be empty")


def normalize_run_contract(contract: Mapping[str, object]) -> dict[str, object]:
    """Normalize equivalent artifact digest spellings to one persisted contract."""
    validate_run_contract(contract)
    normalized = dict(contract)
    for field in ARTIFACT_SHA256_FIELDS + OPTIONAL_ARTIFACT_SHA256_FIELDS:
        if field not in contract:
            continue
        normalized[field] = str(contract[field]).lower()
    return normalized


def canonical_json(contract: Mapping[str, object]) -> str:
    """Return the one canonical UTF-8 JSON representation used for run identity."""
    return json.dumps(
        normalize_run_contract(contract),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def run_id(contract: Mapping[str, object]) -> str:
    """Hash every artifact and policy field in the canonical run contract."""
    return hashlib.sha256(canonical_json(contract).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    """Stream a file into SHA-256 without loading large APK/PTL assets into memory."""
    candidate = Path(path)
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    digest = hashlib.sha256()
    with candidate.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_evaluation_semantics(
    *,
    mode: str,
    evaluation_semantics: str | None,
    sequence_mode: str | None,
) -> str | None:
    """Require video evidence to declare quality or wall-clock replay behavior."""
    if mode != "video":
        if evaluation_semantics is not None:
            raise ValueError("evaluation semantics only apply to mode=video")
        return None
    if evaluation_semantics is None:
        raise ValueError(
            "ambiguous mode=video evidence: select quality_whole_clip or "
            "realtime_replay instead of relying on a bare sequence_mode"
        )
    if evaluation_semantics not in EVALUATION_SEMANTICS:
        raise ValueError(f"unsupported evaluation semantics: {evaluation_semantics}")
    expected_sequence_mode = SEMANTICS_SEQUENCE_MODE[evaluation_semantics]
    if sequence_mode != expected_sequence_mode:
        raise ValueError(
            f"{evaluation_semantics} requires sequence mode {expected_sequence_mode}"
        )
    return evaluation_semantics


def require_available_evaluation_semantics(evaluation_semantics: str) -> None:
    """Fail closed until wall-clock pacing and its depth-one queue are implemented."""
    if evaluation_semantics == "realtime_replay":
        raise ValueError(
            "realtime_replay P0 evidence is not available until wall-clock pacing "
            "and a single replaceable pending-frame queue are implemented"
        )


def validate_lifecycle_record(
    record: Mapping[str, object],
    *,
    evaluation_semantics: str | None = None,
) -> None:
    """Validate depth-one queue accounting on one persisted evidence record."""
    missing = [field for field in LIFECYCLE_FIELDS if field not in record]
    if missing:
        raise ValueError("lifecycle record is missing required fields: " + ", ".join(missing))
    for field in LIFECYCLE_COUNTER_FIELDS:
        value = record[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"lifecycle field {field} must be a non-negative integer")
    age = record["retained_frame_age_ms"]
    if isinstance(age, bool) or not isinstance(age, (int, float)) or not math.isfinite(age):
        raise ValueError("retained_frame_age_ms must be a finite non-negative number")
    if age < 0:
        raise ValueError("retained_frame_age_ms must be a finite non-negative number")
    if record["task_submitted"] != record["task_callbacks"] + record["task_busy_drops"]:
        raise ValueError(
            "task_submitted must equal task_callbacks + task_busy_drops"
        )
    if record["max_queue_depth"] > 1:
        raise ValueError("max_queue_depth must be <= 1")
    if evaluation_semantics == "quality_whole_clip" and (
        record["task_busy_drops"] != 0
        or record["queue_replacements"] != 0
        or record["gate_accepted"] != record["task_submitted"]
    ):
        raise ValueError(
            "quality_whole_clip requires every accepted frame to be submitted "
            "without task busy drops or queue replacements"
        )
    started = record["finalization_started_at_ms"]
    completed = record["finalization_completed_at_ms"]
    for field, value in (
        ("finalization_started_at_ms", started),
        ("finalization_completed_at_ms", completed),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{field} must be a non-negative timestamp")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{field} must be a non-negative timestamp")
    if completed < started:
        raise ValueError("finalization timestamps are out of order")
