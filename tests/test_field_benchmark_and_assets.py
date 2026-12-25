# -*- coding: utf-8 -*-
"""Tests for mobile asset verifier/fetcher and smartphone field benchmark evaluator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.deploy.fetch_mobile_assets import (
    DEFAULT_ASSETS_DIR,
    check_manifest_portability,
    load_asset_specs,
    run_check,
)
from scripts.evaluation.field_benchmark import (
    check_regression_gates,
    load_manifest,
    load_results_jsonl,
    render_markdown_report,
    summarize_field_benchmark,
)


def test_bundled_mobile_assets_pass_manifest_verification_and_portability():
    specs = load_asset_specs(DEFAULT_ASSETS_DIR)
    names = {spec.name for spec in specs}
    assert "csl_daily_holistic77_conformer3_d7v2_int8_qdq.onnx" in names
    assert "gloss_lm_int8.onnx" in names
    assert "gloss_sentence_encoder_int8.onnx" in names
    assert "gloss_sentence_decoder_int8.onnx" in names
    assert check_manifest_portability(DEFAULT_ASSETS_DIR) == []
    assert run_check(DEFAULT_ASSETS_DIR, download=False) == 0


def test_asset_portability_check_detects_absolute_paths(tmp_path: Path):
    payload = {"source_checkpoint": "E:\\secret\\user\\model.pt"}
    (tmp_path / "demo.manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    issues = check_manifest_portability(tmp_path)
    assert len(issues) == 1
    assert "demo.manifest.json:source_checkpoint" in issues[0]


def test_asset_verification_catches_corruption(tmp_path: Path):
    blob = b"hello onnx"
    sha = hashlib.sha256(blob).hexdigest()
    (tmp_path / "csl_daily_holistic77_conformer3_d7v2_int8_qdq.onnx").write_bytes(blob)
    (tmp_path / "csl_daily_holistic77_conformer3_d7v2_int8_qdq.onnx.manifest.json").write_text(
        json.dumps(
            {
                "model_asset": "csl_daily_holistic77_conformer3_d7v2_int8_qdq.onnx",
                "model_bytes": len(blob),
                "model_sha256": sha,
            }
        ),
        encoding="utf-8",
    )
    assert run_check(tmp_path, download=False) == 0

    (tmp_path / "csl_daily_holistic77_conformer3_d7v2_int8_qdq.onnx").write_bytes(b"corrupted!")
    assert run_check(tmp_path, download=False) == 1


def test_vocab_json_verification_tolerates_lf_crlf_line_endings(tmp_path: Path):
    crlf_vocab = b'{\r\n  "tokens": ["[PAD]", "[UNK]"]\r\n}\r\n'
    lf_vocab = crlf_vocab.replace(b"\r\n", b"\n")
    expected_crlf_sha = hashlib.sha256(crlf_vocab).hexdigest()
    enc_blob = b"enc"
    dec_blob = b"dec"
    (tmp_path / "gloss_sentence_encoder_int8.onnx").write_bytes(enc_blob)
    (tmp_path / "gloss_sentence_decoder_int8.onnx").write_bytes(dec_blob)
    (tmp_path / "gloss_sentence_vocab.json").write_bytes(lf_vocab)
    (tmp_path / "gloss_sentence_onnx_manifest.json").write_text(
        json.dumps(
            {
                "encoder_asset": "gloss_sentence_encoder_int8.onnx",
                "encoder_bytes": len(enc_blob),
                "encoder_sha256": hashlib.sha256(enc_blob).hexdigest(),
                "decoder_asset": "gloss_sentence_decoder_int8.onnx",
                "decoder_bytes": len(dec_blob),
                "decoder_sha256": hashlib.sha256(dec_blob).hexdigest(),
                "vocabulary_sha256": expected_crlf_sha,
            }
        ),
        encoding="utf-8",
    )
    assert run_check(tmp_path, download=False) == 0


def test_field_benchmark_slices_lifecycle_and_gates(tmp_path: Path):
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "samples": [
                    {
                        "sample_id": "f01",
                        "reference_gloss": "我 明天 去 学校",
                        "expected_segments": 1,
                        "lighting": "indoor_bright",
                        "background": "plain_wall",
                        "camera_motion": "tripod",
                        "distance": "standard",
                        "signer": "s1",
                    },
                    {
                        "sample_id": "f02",
                        "reference_gloss": "今天 天气 很 好",
                        "expected_segments": 2,
                        "lighting": "indoor_dim",
                        "background": "cluttered_room",
                        "camera_motion": "handheld",
                        "distance": "close",
                        "signer": "s2",
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    results_file = tmp_path / "results.jsonl"
    results_lines = [
        {
            "sample_id": "f01",
            "prediction": "我 明天 去 学校",
            "latency_ms": 180.0,
            "video_duration_ms": 3000.0,
            "predicted_segments": 1,
            "framing_warning_frames": 0,
            "sampled_frames": 45,
            "camera_or_decoder_frames": 90,
            "gate_accepted": 45,
            "task_submitted": 45,
            "task_callbacks": 45,
            "task_busy_drops": 0,
            "queue_replacements": 0,
            "max_queue_depth": 1,
            "retained_frame_age_ms": 12.5,
            "finalization_started_at_ms": 3050,
            "finalization_completed_at_ms": 3230,
        },
        {
            "sample_id": "f02",
            "prediction": "今天 天气 好",
            "latency_ms": 240.0,
            "video_duration_ms": 2500.0,
            "predicted_segments": 1,
            "framing_warning_frames": 9,
            "sampled_frames": 36,
            "camera_or_decoder_frames": 75,
            "gate_accepted": 38,
            "task_submitted": 36,
            "task_callbacks": 36,
            "task_busy_drops": 0,
            "queue_replacements": 2,
            "max_queue_depth": 1,
            "retained_frame_age_ms": 28.0,
            "finalization_started_at_ms": 2600,
            "finalization_completed_at_ms": 2840,
        },
    ]
    results_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results_lines) + "\n",
        encoding="utf-8",
    )

    report = summarize_field_benchmark(
        load_manifest(manifest_file),
        load_results_jsonl(results_file),
        evaluation_semantics="realtime_replay",
        strict_lifecycle=True,
    )

    overall = report["overall"]
    assert overall["total_samples"] == 2
    assert overall["failed_samples"] == 0
    assert overall["lifecycle_records_validated"] == 2
    assert overall["wer"] == pytest.approx(1.0 / 8.0)
    assert overall["endpoint_segmentation"]["exact_segment_count_rate"] == pytest.approx(0.5)
    assert overall["endpoint_segmentation"]["segment_count_mae"] == pytest.approx(0.5)
    assert overall["framing_warning_rate_mean"] == pytest.approx(0.125)

    assert report["slices"]["lighting"]["indoor_bright"]["wer"] == pytest.approx(0.0)
    assert report["slices"]["lighting"]["indoor_dim"]["wer"] == pytest.approx(0.25)

    assert check_regression_gates(report, max_wer=0.20, max_failure_rate=0.05, max_p95_rtf=0.20) == []
    assert len(check_regression_gates(report, max_wer=0.10)) == 1

    md = render_markdown_report(report)
    assert "# Smartphone Field Benchmark Summary" in md
    assert "indoor_dim" in md
    assert "Endpoint Split Exact Rate" in md
