"""Metrics for CSL-Daily Android evaluation result files."""

from __future__ import annotations

from math import ceil, floor
from typing import Iterable, Mapping, Sequence


def _tokens(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        return value.strip().split()
    return [str(token) for token in value]


def edit_counts(
    reference: str | Sequence[str],
    hypothesis: str | Sequence[str],
) -> dict[str, int]:
    """Return one minimum-edit alignment split into S, D, and I counts."""
    ref = _tokens(reference)
    hyp = _tokens(hypothesis)
    # Each cell is (distance, substitutions, deletions, insertions).
    rows: list[list[tuple[int, int, int, int]]] = [
        [(0, 0, 0, 0) for _ in range(len(hyp) + 1)]
        for _ in range(len(ref) + 1)
    ]
    for i in range(1, len(ref) + 1):
        rows[i][0] = (i, 0, i, 0)
    for j in range(1, len(hyp) + 1):
        rows[0][j] = (j, 0, 0, j)

    for i, ref_token in enumerate(ref, start=1):
        for j, hyp_token in enumerate(hyp, start=1):
            if ref_token == hyp_token:
                rows[i][j] = rows[i - 1][j - 1]
                continue
            diagonal = rows[i - 1][j - 1]
            above = rows[i - 1][j]
            left = rows[i][j - 1]
            candidates = (
                ((diagonal[0] + 1, diagonal[1] + 1, diagonal[2], diagonal[3]), 0),
                ((above[0] + 1, above[1], above[2] + 1, above[3]), 1),
                ((left[0] + 1, left[1], left[2], left[3] + 1), 2),
            )
            rows[i][j] = min(candidates, key=lambda item: (item[0][0], item[1]))[0]

    _, substitutions, deletions, insertions = rows[-1][-1]
    return {
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
    }


def _percentile(values: Iterable[float], percentile: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    position = (len(ordered) - 1) * percentile
    lower = floor(position)
    upper = ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _distribution(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": sum(values) / len(values),
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
        "min": min(values),
        "max": max(values),
    }


def summarize_device_results(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Aggregate successful device records without hiding pipeline failures."""
    successful = [record for record in records if not record.get("error")]
    failed_count = len(records) - len(successful)
    if not successful:
        raise ValueError("no successful samples in Android evaluation results")

    substitutions = deletions = insertions = reference_tokens = exact = 0
    latencies: list[float] = []
    for record in successful:
        reference = str(record.get("reference", ""))
        prediction = str(record.get("prediction", ""))
        counts = edit_counts(reference, prediction)
        substitutions += counts["substitutions"]
        deletions += counts["deletions"]
        insertions += counts["insertions"]
        reference_tokens += len(_tokens(reference))
        exact += int(_tokens(reference) == _tokens(prediction))
        latency = record.get("latency_ms")
        if latency is not None:
            latencies.append(float(latency))

    if reference_tokens == 0:
        raise ValueError("successful samples contain no reference tokens")
    if not latencies:
        raise ValueError("successful samples contain no latency measurements")

    total_edits = substitutions + deletions + insertions
    summary: dict[str, object] = {
        "total_samples": len(records),
        "successful_samples": len(successful),
        "failed_samples": failed_count,
        "failure_rate": failed_count / len(records),
        "reference_tokens": reference_tokens,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "wer": total_edits / reference_tokens,
        "evaluated_exact_sentence_accuracy": exact / len(successful),
        "overall_exact_sentence_accuracy": exact / len(records),
        "latency_ms": _distribution(latencies),
    }
    stage_fields = {
        "video_decode": "video_decode_ms",
        "codec_wait": "codec_wait_ms",
        "plane_copy": "plane_copy_ms",
        "yuv_conversion": "yuv_conversion_ms",
        "bitmap_allocation": "bitmap_allocation_ms",
        "resize": "resize_ms",
        "hand_landmarker": "hand_landmarker_ms",
        "pose_landmarker": "pose_landmarker_ms",
        "face_landmarker": "face_landmarker_ms",
        "resampling": "resampling_ms",
        "endpoint_detection": "endpoint_detection_ms",
    }
    stage_summaries: dict[str, dict[str, float]] = {}
    for stage, field in stage_fields.items():
        values = [
            float(record[field])
            for record in successful
            if record.get(field) is not None
        ]
        if values:
            stage_summaries[stage] = _distribution(values)
    if stage_summaries:
        summary["pipeline_stage_ms"] = stage_summaries
    real_time_factors = [
        float(record["latency_ms"]) / float(record["video_duration_ms"])
        for record in successful
        if record.get("latency_ms") is not None
        and record.get("video_duration_ms") is not None
        and float(record["video_duration_ms"]) > 0
    ]
    if real_time_factors:
        summary["real_time_factor"] = _distribution(real_time_factors)
    task_fields = {
        "hand_landmarker": "hand_landmarker_frames",
        "pose_landmarker": "pose_landmarker_frames",
        "face_landmarker": "face_landmarker_frames",
    }
    task_summaries: dict[str, dict[str, float]] = {}
    for task, field in task_fields.items():
        values = [
            float(record[field])
            for record in successful
            if record.get(field) is not None
        ]
        if values:
            task_summaries[task] = _distribution(values)
    if task_summaries:
        summary["pipeline_task_frames"] = task_summaries
    observation_fields = {
        "left_hand": "left_hand_detected_frames",
        "right_hand": "right_hand_detected_frames",
        "two_hands": "two_hands_detected_frames",
        "handedness_conflict": "handedness_conflict_frames",
    }
    observation_summaries: dict[str, dict[str, float]] = {}
    for observation, field in observation_fields.items():
        values = [
            float(record[field])
            for record in successful
            if record.get(field) is not None
        ]
        if values:
            observation_summaries[observation] = _distribution(values)
    if observation_summaries:
        summary["hand_observation_frames"] = observation_summaries
    observation_rate_summaries: dict[str, dict[str, float]] = {}
    for observation, field in observation_fields.items():
        values = [
            float(record[field]) / float(record["hand_landmarker_frames"])
            for record in successful
            if record.get(field) is not None
            and record.get("hand_landmarker_frames") is not None
            and float(record["hand_landmarker_frames"]) > 0
        ]
        if values:
            observation_rate_summaries[observation] = _distribution(values)
    if observation_rate_summaries:
        summary["hand_observation_rate"] = observation_rate_summaries
    return summary
