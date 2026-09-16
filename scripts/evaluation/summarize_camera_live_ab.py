#!/usr/bin/env python3
"""Validate and summarize durable CameraX CPU/GPU canary traces."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import re
from pathlib import Path
from typing import Iterable


def percentile(values: Iterable[float], quantile: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("cannot summarize an empty metric")
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def metric_stats(values: Iterable[float]) -> dict[str, float]:
    materialized = [float(value) for value in values]
    if not materialized:
        raise ValueError("cannot summarize an empty metric")
    return {
        "mean": round(sum(materialized) / len(materialized), 3),
        "p95": round(percentile(materialized, 0.95), 3),
        "max": round(max(materialized), 3),
    }


def _required(session: dict[str, object], field: str) -> object:
    if field not in session:
        raise ValueError(f"missing session field: {field}")
    return session[field]


def summarize_frame_lifecycle(events: list[dict[str, object]]) -> dict[str, object] | None:
    admitted = [
        int(event["capture_timestamp_ns"])
        for event in events
        if event.get("event") == "frame_admission"
    ]
    if not admitted:
        return None
    replacements = [
        int(event["replaced_capture_timestamp_ns"])
        for event in events
        if event.get("event") == "frame_replacement"
    ]
    submitted = [
        int(event["capture_timestamp_ns"])
        for event in events
        if event.get("event") == "frame_submission"
    ]
    callbacks = [
        int(event["capture_timestamp_ns"])
        for event in events
        if event.get("event") == "frame_callback"
    ]
    closes = [
        event
        for event in events
        if event.get("event") == "frame_close"
    ]
    closed = [int(event["capture_timestamp_ns"]) for event in closes]
    replaced_closes = [
        int(event["capture_timestamp_ns"])
        for event in closes
        if event.get("reason") == "replaced"
    ]
    depths = [
        int(event["slot_depth"])
        for event in events
        if "slot_depth" in event
    ]
    admitted_counter = Counter(admitted)
    closed_counter = Counter(closed)
    outstanding_open_frames = sum((admitted_counter - closed_counter).values())
    outstanding_callbacks = len(submitted) - len(callbacks)
    ownership_reconciled = (
        not (closed_counter - admitted_counter)
        and 0 <= outstanding_open_frames <= 1
        and Counter(replacements) == Counter(replaced_closes)
        and not (Counter(submitted) - Counter(admitted))
        and not (Counter(callbacks) - Counter(submitted))
        and 0 <= outstanding_callbacks <= 1
        and max(depths, default=0) <= 1
    )
    return {
        "admitted": len(admitted),
        "replaced": len(replacements),
        "submitted": len(submitted),
        "callbacks": len(callbacks),
        "closed": len(closed),
        "max_slot_depth": max(depths, default=0),
        "outstanding_open_frames": outstanding_open_frames,
        "outstanding_callbacks": outstanding_callbacks,
        "ownership_reconciled": ownership_reconciled,
    }


def summarize_trace(
    path: Path,
    expected_fps: float | None = None,
    expected_delegate: str | None = None,
) -> dict[str, object]:
    events = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    sessions = [event for event in events if event.get("event") == "session_start"]
    if len(sessions) != 1:
        raise ValueError(f"expected exactly one session_start, got {len(sessions)}")
    session = sessions[0]
    fps = float(_required(session, "active_fps"))
    force_active = bool(_required(session, "force_active"))
    delegate = str(_required(session, "delegate"))
    session_id = str(_required(session, "session_id"))
    if expected_fps is not None and fps != expected_fps:
        raise ValueError(f"expected {expected_fps} FPS, got {fps}")
    if expected_delegate is not None and delegate != expected_delegate:
        raise ValueError(f"expected {expected_delegate} delegate, got {delegate}")
    if not force_active:
        raise ValueError("camera trace is not locked to active cadence")

    errors = [event for event in events if event.get("event") == "error"]
    if errors:
        details = "; ".join(
            f"{error.get('stage', 'unknown')}: {error.get('message', 'unknown')}"
            for error in errors
        )
        raise ValueError(f"trace contains device errors: {details}")

    submissions = {
        int(event["frame"]): event
        for event in events
        if event.get("event") == "camera_submit"
    }
    completions = {
        int(event["frame"]): event
        for event in events
        if event.get("event") == "landmarks_complete"
    }
    paired = [
        (submission, completions[frame])
        for frame, submission in sorted(submissions.items())
        if frame in completions
    ]
    if not paired:
        raise ValueError("trace contains no paired submit/completion samples")

    materialization = [float(submit["materialization_ms"]) for submit, _ in paired]
    capture_age = [float(submit["capture_age_ms"]) for submit, _ in paired]
    camera_delivery_age = [
        float(submit["camera_delivery_age_ms"])
        for submit, _ in paired
        if "camera_delivery_age_ms" in submit
    ]
    analyzer_to_submit = [
        float(submit["analyzer_to_submit_ms"])
        for submit, _ in paired
        if "analyzer_to_submit_ms" in submit
    ]
    task_submission = [
        float(submit["task_submission_ms"])
        for submit, _ in paired
        if "task_submission_ms" in submit
    ]
    inference = [float(complete["inference_ms"]) for _, complete in paired]
    complete_age = [age + elapsed for age, elapsed in zip(capture_age, inference)]
    period_ms = 1_000.0 / fps
    load = [elapsed / period_ms for elapsed in inference]

    materialization_summary = metric_stats(materialization)
    complete_age_summary = metric_stats(complete_age)
    load_summary = metric_stats(load)
    frame_lifecycle = summarize_frame_lifecycle(events)
    return {
        "file": path.name,
        "session_id": session_id,
        "fps": fps,
        "delegate": delegate,
        "force_active": force_active,
        "front_end": session.get("front_end"),
        "input_format": session.get("input_format"),
        "hand_detection_confidence": session.get("hand_detection_confidence"),
        "paired_samples": len(paired),
        "input_paths": sorted({str(submit["input_path"]) for submit, _ in paired}),
        "materialization_ms": materialization_summary,
        "camera_delivery_age_ms": (
            metric_stats(camera_delivery_age)
            if len(camera_delivery_age) == len(paired)
            else None
        ),
        "analyzer_to_submit_ms": (
            metric_stats(analyzer_to_submit)
            if len(analyzer_to_submit) == len(paired)
            else None
        ),
        "task_submission_ms": (
            metric_stats(task_submission)
            if len(task_submission) == len(paired)
            else None
        ),
        "capture_to_submit_ms": metric_stats(capture_age),
        "landmarker_ms": metric_stats(inference),
        "capture_to_complete_ms": complete_age_summary,
        "camera_load_factor": load_summary,
        "frame_lifecycle": frame_lifecycle,
        "initial_g5_pass": (
            materialization_summary["p95"] <= 15.0
            and load_summary["mean"] <= 1.0
            and load_summary["p95"] <= 1.2
            and complete_age_summary["p95"] <= 100.0
            and (
                frame_lifecycle is None
                or (
                    bool(frame_lifecycle["ownership_reconciled"])
                    and int(frame_lifecycle["max_slot_depth"]) <= 1
                )
            )
        ),
    }


def expected_fps_from_name(path: Path) -> float:
    match = re.fullmatch(r"(?:cpu|gpu)-(10|12|15)fps\.jsonl", path.name)
    if match is None:
        raise ValueError(f"unexpected camera trace filename: {path.name}")
    return float(match.group(1))


def expected_delegate_from_name(path: Path) -> str:
    match = re.fullmatch(r"(cpu|gpu)-(?:10|12|15)fps\.jsonl", path.name)
    if match is None:
        raise ValueError(f"unexpected camera trace filename: {path.name}")
    return match.group(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.input_dir.glob("*-*fps.jsonl"))
    if not paths:
        raise SystemExit(f"no camera A/B traces found in {args.input_dir}")
    summaries = [
        summarize_trace(
            path,
            expected_fps=expected_fps_from_name(path),
            expected_delegate=expected_delegate_from_name(path),
        )
        for path in paths
    ]
    session_ids = [str(summary["session_id"]) for summary in summaries]
    if len(session_ids) != len(set(session_ids)):
        raise SystemExit("camera A/B traces reuse a session_id; stale files were copied")
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
