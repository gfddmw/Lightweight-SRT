"""Numerical roadmap gate tests; a pass does not certify translation quality."""

from copy import deepcopy

import pytest

from src.student_model.evaluation.edge_candidate import assess_candidate, wer_passes


def accuracy(errors=2400, precision="fp32"):
    return dict(wer=100 * errors / 8173, substitutions=errors, deletions=0,
                insertions=0, reference_tokens=8173, num_sentences=1077,
                complete=True, subset="dev", precision=precision)


def complete_record():
    return {
        "schema_version": 1,
        "identity": {
            "candidate_id": "test", "checkpoint_sha256": "a" * 64,
            "source_sha256": {"model.py": "b" * 64},
            "index_sha256": "c" * 64, "vocab_sha256": "d" * 64,
            "input_sha256": "e" * 64,
            "evaluation_config": {"layout": "hand42", "blank_bias": -0.12},
            "protocol_id": "hand42-fp32-dev-v1",
        },
        "model": {"parameters": 10_000_000, "deployment_bytes": 25 * 2**20,
                  "model_assets_bytes": 50 * 2**20},
        "accuracy": {"desktop_dev": accuracy(), "deployed_dev": accuracy(),
                     "android_video_dev": accuracy(), "streaming_wer": 30},
        "device": {
            "model": "reference", "soc": "soc", "android_version": "14",
            "apk_sha256": "f" * 64, "deployment_sha256": "1" * 64,
            "threads": 4, "frontend": "cpu", "active_fps": 12,
            "thermal_state": "steady", "measurement_id": "run-1",
            "timings_ms": {"t32_p95": 100, "t96_p95": 180, "t160_p95": 250,
                           "first_result_p95": 1500, "refresh_gap_p95": 800,
                           "final_p50": 1000, "final_p95": 1000,
                           "frame_age_p95": 100},
            "load_mean": 1, "load_p95": 1.2, "max_queue_depth": 1,
            "duration_minutes": 30, "latency_growth": False, "crashes": 0,
            "lifecycle_reconciled": True, "long_sequence_verified": True,
            "concurrent_verified": True,
        },
    }


def set_path(record, path, value):
    parts = path.split(".")
    for key in parts[:-1]:
        record = record[key]
    record[parts[-1]] = value


@pytest.mark.parametrize("stage", ["A", "B"])
def test_complete_candidate_passes_without_mutation(stage):
    record = complete_record()
    original = deepcopy(record)
    assert assess_candidate(record, stage) == {
        "status": "pass", "failed_gates": [], "missing_fields": []}
    assert record == original


@pytest.mark.parametrize("wer,stage,expected", [
    (35, "A", False), (34.999, "A", True),
    (30, "B", True), (30.001, "B", False)])
def test_exact_wer_thresholds(wer, stage, expected):
    # These decimal percentages cannot all be represented by integer edits/8173.
    assert wer_passes(wer, stage) is expected


@pytest.mark.parametrize("stage,errors,expected", [
    ("A", 2860, "pass"), ("A", 2861, "fail"),
    ("B", 2451, "pass"), ("B", 2452, "fail")])
def test_count_consistent_wer_boundaries(stage, errors, expected):
    record = complete_record()
    for name in ("desktop_dev", "deployed_dev", "android_video_dev"):
        record["accuracy"][name] = accuracy(errors)
    record["accuracy"]["streaming_wer"] = record["accuracy"]["desktop_dev"]["wer"]
    assert assess_candidate(record, stage)["status"] == expected


def test_missing_device_overrides_known_accuracy_failure():
    record = complete_record()
    record["device"] = None
    record["accuracy"]["desktop_dev"] = accuracy(3157)
    result = assess_candidate(record, "A")
    assert result["status"] == "incomplete"
    assert "device" in result["missing_fields"]
    assert "accuracy.desktop_dev.wer" in result["failed_gates"]


@pytest.mark.parametrize("path", [
    "identity.protocol_id", "identity.source_sha256", "model.deployment_bytes",
    "accuracy.deployed_dev", "accuracy.streaming_wer", "device.soc",
    "device.timings_ms.t96_p95", "device.thermal_state",
    "device.concurrent_verified"])
def test_missing_evidence_is_incomplete(path):
    record = complete_record()
    set_path(record, path, None)
    result = assess_candidate(record, "A")
    assert result["status"] == "incomplete"
    assert path in result["missing_fields"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, True, "100"])
@pytest.mark.parametrize("path", ["model.parameters", "accuracy.desktop_dev.wer",
                                 "device.timings_ms.t32_p95", "device.load_mean"])
def test_invalid_measurements_are_rejected(path, value):
    record = complete_record()
    set_path(record, path, value)
    with pytest.raises(ValueError, match=path):
        assess_candidate(record, "A")


def test_inconsistent_edit_counts_are_rejected():
    record = complete_record()
    record["accuracy"]["desktop_dev"]["wer"] = 1
    with pytest.raises(ValueError, match="accuracy.desktop_dev.wer"):
        assess_candidate(record, "A")


@pytest.mark.parametrize("field,value", [("complete", False), ("subset", "test"),
                                        ("num_sentences", 10)])
def test_partial_or_wrong_split_is_incomplete(field, value):
    record = complete_record()
    record["accuracy"]["desktop_dev"][field] = value
    result = assess_candidate(record, "A")
    assert result["status"] == "incomplete"
    assert f"accuracy.desktop_dev.{field}" in result["missing_fields"]


def test_desktop_must_be_fp32_but_deployment_can_be_quantized():
    record = complete_record()
    record["accuracy"]["deployed_dev"]["precision"] = "int8"
    assert assess_candidate(record, "A")["status"] == "pass"
    record["accuracy"]["desktop_dev"]["precision"] = "fp16"
    assert "accuracy.desktop_dev.precision" in assess_candidate(record, "A")["failed_gates"]


@pytest.mark.parametrize("path,value", [
    ("model.parameters", 15_300_001), ("model.deployment_bytes", 60 * 2**20 + 1),
    ("model.model_assets_bytes", 85 * 2**20 + 1),
    ("device.timings_ms.t32_p95", 121), ("device.timings_ms.t96_p95", 251),
    ("device.timings_ms.t160_p95", 351), ("device.timings_ms.first_result_p95", 1801),
    ("device.timings_ms.refresh_gap_p95", 1001), ("device.timings_ms.final_p50", 1001),
    ("device.timings_ms.final_p95", 1201), ("device.timings_ms.frame_age_p95", 101),
    ("device.load_mean", 1.01), ("device.load_p95", 1.21),
    ("device.max_queue_depth", 2), ("device.duration_minutes", 29.9),
    ("device.latency_growth", True), ("device.crashes", 1),
    ("device.lifecycle_reconciled", False), ("device.long_sequence_verified", False),
    ("device.concurrent_verified", False)])
def test_each_stage_a_resource_or_device_gate(path, value):
    record = complete_record()
    set_path(record, path, value)
    result = assess_candidate(record, "A")
    assert result["status"] == "fail"
    assert path in result["failed_gates"]


@pytest.mark.parametrize("name,errors,gate", [
    ("deployed_dev", 2425, "accuracy.deployment_loss"),
    ("android_video_dev", 2564, "accuracy.video_loss")])
def test_accuracy_loss_gates(name, errors, gate):
    record = complete_record()
    record["accuracy"][name] = accuracy(errors)
    assert gate in assess_candidate(record, "A")["failed_gates"]


def test_streaming_loss_gate():
    record = complete_record()
    record["accuracy"]["streaming_wer"] = record["accuracy"]["android_video_dev"]["wer"] + 1.01
    assert "accuracy.streaming_loss" in assess_candidate(record, "A")["failed_gates"]


@pytest.mark.parametrize("stage", ["a", "C", None, 1])
def test_invalid_stage_rejected(stage):
    with pytest.raises(ValueError, match="stage"):
        assess_candidate(complete_record(), stage)


@pytest.mark.parametrize("path,value", [
    ("identity.checkpoint_sha256", "bad"), ("schema_version", 2),
    ("device.latency_growth", 0), ("accuracy.desktop_dev.substitutions", 1.5),
    ("accuracy.desktop_dev.precision", "auto"), ("device.threads", 0)])
def test_invalid_contract_fields_rejected(path, value):
    record = complete_record()
    set_path(record, path, value)
    with pytest.raises(ValueError, match=path):
        assess_candidate(record, "A")
