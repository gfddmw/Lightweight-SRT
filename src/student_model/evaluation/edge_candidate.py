"""Pure numerical gates for the CSL-Daily edge WER roadmap, schema version 1.

WER uses percentage points, sizes bytes, and timing milliseconds. Missing evidence
is incomplete even when another gate fails. A pass covers these numerical gates
only: it does not certify natural-language translation quality or authorize release.
Hash values identify declared inputs; this function does not read or verify files.
"""

import math
import re


_SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")
_LIMITS = {
    "A": {
        "model.parameters": 15_300_000,
        "model.deployment_bytes": 60 * 2**20,
        "model.model_assets_bytes": 85 * 2**20,
        "device.timings_ms.t32_p95": 120,
        "device.timings_ms.t96_p95": 250,
        "device.timings_ms.t160_p95": 350,
        "device.timings_ms.first_result_p95": 1800,
        "device.timings_ms.refresh_gap_p95": 1000,
        "device.timings_ms.final_p95": 1200,
    },
    "B": {
        "model.parameters": 10_000_000,
        "model.deployment_bytes": 25 * 2**20,
        "model.model_assets_bytes": 50 * 2**20,
        "device.timings_ms.t32_p95": 100,
        "device.timings_ms.t96_p95": 180,
        "device.timings_ms.t160_p95": 250,
        "device.timings_ms.first_result_p95": 1500,
        "device.timings_ms.refresh_gap_p95": 800,
        "device.timings_ms.final_p95": 1000,
    },
}


def _stage(stage):
    if stage not in ("A", "B"):
        raise ValueError("stage must be 'A' or 'B'")


def _number(value, path, *, integer=False, positive=False):
    if (type(value) not in (int, float)
            or (isinstance(value, float) and not math.isfinite(value))
            or value < 0 or (positive and value == 0)
            or (integer and type(value) is not int)):
        raise ValueError(f"{path} must be a finite, nonnegative"
                         f"{' integer' if integer else ' number'}"
                         f"{' greater than zero' if positive else ''}")
    return value


def wer_passes(wer, stage):
    """Apply the exact WER threshold, independently of corpus-count validation."""
    _stage(stage)
    _number(wer, "wer")
    return wer < 35 if stage == "A" else wer <= 30


def assess_candidate(record, stage):
    """Return status, failed field/gate names and missing evidence paths.

    All three accuracy records require the full Dev corpus (1077 sentences,
    8173 reference tokens), S/D/I and a count-consistent percentage (1e-6
    absolute tolerance permits six-decimal reporting). Incomplete coverage is
    missing evidence; invalid types, hashes or inconsistent counts raise ValueError.
    No input is mutated, and no historical/default measurements are substituted.
    """
    _stage(stage)
    if not isinstance(record, dict):
        raise ValueError("record must be an object")
    missing, failed = set(), set()

    def required(path):
        value = record
        for key in path.split("."):
            value = value.get(key) if isinstance(value, dict) else None
        if value is None:
            missing.add(path)
        return value

    def mapping(path):
        value = required(path)
        if value is not None and not isinstance(value, dict):
            raise ValueError(f"{path} must be an object")
        return value

    def number(path, **kwargs):
        value = required(path)
        return None if value is None else _number(value, path, **kwargs)

    def string(path, *, digest=False):
        value = required(path)
        if value is not None:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{path} must be a nonempty string")
            if digest and not _SHA256.fullmatch(value):
                raise ValueError(f"{path} must be a SHA-256 hex digest")
        return value

    def flag(path):
        value = required(path)
        if value is not None and type(value) is not bool:
            raise ValueError(f"{path} must be a boolean")
        return value

    def upper(path, limit, *, integer=False):
        value = number(path, integer=integer)
        if value is not None and value > limit:
            failed.add(path)

    version = number("schema_version", integer=True)
    if version is not None and version != 1:
        raise ValueError("schema_version must be 1")
    if mapping("identity") is not None:
        for key in ("candidate_id", "protocol_id"):
            string(f"identity.{key}")
        for key in ("checkpoint_sha256", "index_sha256", "vocab_sha256", "input_sha256"):
            string(f"identity.{key}", digest=True)
        sources = mapping("identity.source_sha256")
        if sources is not None:
            if not sources:
                missing.add("identity.source_sha256")
            for name, digest in sources.items():
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("identity.source_sha256 must map source paths to hashes")
                if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
                    raise ValueError(f"identity.source_sha256[{name!r}] must be a SHA-256 hex digest")
        config = mapping("identity.evaluation_config")
        if config is not None and not config:
            missing.add("identity.evaluation_config")

    limits = _LIMITS[stage]
    if mapping("model") is not None:
        for path, limit in limits.items():
            if path.startswith("model."):
                upper(path, limit, integer=True)

    scores = {}
    if mapping("accuracy") is not None:
        for name in ("desktop_dev", "deployed_dev", "android_video_dev"):
            base = f"accuracy.{name}"
            if mapping(base) is None:
                continue
            wer = number(f"{base}.wer")
            counts = {key: number(f"{base}.{key}", integer=True)
                      for key in ("substitutions", "deletions", "insertions",
                                  "reference_tokens", "num_sentences")}
            if flag(f"{base}.complete") is False:
                missing.add(f"{base}.complete")
            if string(f"{base}.subset") not in (None, "dev"):
                missing.add(f"{base}.subset")
            for key, expected in (("reference_tokens", 8173), ("num_sentences", 1077)):
                if counts[key] is not None and counts[key] != expected:
                    missing.add(f"{base}.{key}")
            precision = string(f"{base}.precision")
            if precision not in (None, "fp32", "fp16", "int8"):
                raise ValueError(f"{base}.precision must be fp32, fp16 or int8")
            if name == "desktop_dev" and precision not in (None, "fp32"):
                failed.add(f"{base}.precision")
            refs = counts["reference_tokens"]
            if refs == 0:
                raise ValueError(f"{base}.reference_tokens must be greater than zero")
            edits = [counts[key] for key in ("substitutions", "deletions", "insertions")]
            if wer is not None and refs is not None and all(v is not None for v in edits):
                if counts["substitutions"] + counts["deletions"] > refs:
                    raise ValueError(f"{base} substitutions + deletions exceed reference_tokens")
                expected_wer = 100 * sum(edits) / refs
                if not math.isclose(wer, expected_wer, rel_tol=0, abs_tol=1e-6):
                    raise ValueError(f"{base}.wer disagrees with S/D/I and reference_tokens")
            scores[name] = wer
            if name != "android_video_dev" and wer is not None and not wer_passes(wer, stage):
                failed.add(f"{base}.wer")
        scores["streaming"] = number("accuracy.streaming_wer")
        for first, second, limit, gate in (
            ("desktop_dev", "deployed_dev", 0.3, "deployment_loss"),
            ("deployed_dev", "android_video_dev", 2, "video_loss"),
            ("android_video_dev", "streaming", 1, "streaming_loss"),
        ):
            if scores.get(first) is not None and scores.get(second) is not None:
                if scores[second] - scores[first] > limit + 1e-12:
                    failed.add(f"accuracy.{gate}")

    if mapping("device") is not None:
        for key in ("model", "soc", "android_version", "frontend", "thermal_state", "measurement_id"):
            string(f"device.{key}")
        for key in ("apk_sha256", "deployment_sha256"):
            string(f"device.{key}", digest=True)
        number("device.threads", integer=True, positive=True)
        number("device.active_fps", positive=True)
        if mapping("device.timings_ms") is not None:
            for path, limit in limits.items():
                if path.startswith("device.timings_ms."):
                    upper(path, limit)
            upper("device.timings_ms.final_p50", 1000)
            upper("device.timings_ms.frame_age_p95", 100)
        upper("device.load_mean", 1)
        upper("device.load_p95", 1.2)
        upper("device.max_queue_depth", 1, integer=True)
        upper("device.crashes", 0, integer=True)
        duration = number("device.duration_minutes")
        if duration is not None and duration < 30:
            failed.add("device.duration_minutes")
        for key, expected in (("latency_growth", False), ("lifecycle_reconciled", True),
                              ("long_sequence_verified", True), ("concurrent_verified", True)):
            value = flag(f"device.{key}")
            if value is not None and value is not expected:
                failed.add(f"device.{key}")

    return {"status": "incomplete" if missing else "fail" if failed else "pass",
            "failed_gates": sorted(failed), "missing_fields": sorted(missing)}
