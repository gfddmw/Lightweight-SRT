import pytest

from scripts.evaluation.csl_daily_device_metrics import (
    edit_counts,
    summarize_device_results,
)


def test_edit_counts_separates_substitutions_insertions_and_deletions():
    assert edit_counts("你们 好", "你们 真 好") == {
        "substitutions": 0,
        "deletions": 0,
        "insertions": 1,
    }
    assert edit_counts("我 喜欢 学习", "我 热爱") == {
        "substitutions": 1,
        "deletions": 1,
        "insertions": 0,
    }


def test_summary_reports_corpus_metrics_failures_and_latency():
    summary = summarize_device_results(
        [
            {
                "sample_id": "ok",
                "reference": "你们 好",
                "prediction": "你们 好",
                "latency_ms": 10.0,
            },
            {
                "sample_id": "substitution",
                "reference": "我 学习",
                "prediction": "我 工作",
                "latency_ms": 30.0,
            },
            {
                "sample_id": "failed",
                "reference": "谢谢",
                "prediction": "",
                "error": "video decode failed",
            },
        ]
    )

    assert summary["total_samples"] == 3
    assert summary["successful_samples"] == 2
    assert summary["failed_samples"] == 1
    assert summary["failure_rate"] == pytest.approx(1 / 3)
    assert summary["reference_tokens"] == 4
    assert summary["substitutions"] == 1
    assert summary["deletions"] == 0
    assert summary["insertions"] == 0
    assert summary["wer"] == pytest.approx(0.25)
    assert summary["evaluated_exact_sentence_accuracy"] == pytest.approx(0.5)
    assert summary["overall_exact_sentence_accuracy"] == pytest.approx(1 / 3)
    assert summary["latency_ms"]["mean"] == pytest.approx(20.0)
    assert summary["latency_ms"]["p50"] == pytest.approx(20.0)
    assert summary["latency_ms"]["p95"] == pytest.approx(29.0)


def test_summary_rejects_a_run_with_no_successful_samples():
    with pytest.raises(ValueError, match="no successful samples"):
        summarize_device_results(
            [{"sample_id": "broken", "reference": "你好", "error": "boom"}]
        )
