import json
from pathlib import Path

import pytest
import torch

from src.student_model.architecture.logit_loss import MultiTaskLoss
from src.student_model.distillation.sequence_nbest_kd import (
    ConfidenceFilteredNBestKDLoss,
    SequenceNBestCache,
    build_confidence_filtered_record,
    combine_teacher_nbest_records,
)


def _accepted_record():
    return build_confidence_filtered_record(
        [
            {"tokens": [1, 2], "score": -1.0},
            {"tokens": [1], "score": -1.4},
            {"tokens": [2], "score": -3.0},
        ],
        target_student_ids=[7, 8],
        teacher_to_student_map=torch.tensor([9, 7, 8]),
        teacher_length=10,
        posterior_temperature=1.0,
        min_top1_posterior=0.45,
        min_score_margin=0.03,
        min_target_similarity=0.75,
        min_hypothesis_posterior=0.1,
        student_blank_id=9,
    )


def test_confidence_filter_maps_tokens_and_renormalizes_retained_posterior():
    record = _accepted_record()

    assert record["accepted"] is True
    assert record["reason"] == "accepted"
    assert record["normalized_margin"] == pytest.approx(0.04)
    assert record["target_similarity"] == pytest.approx(1.0)
    assert [item["tokens"] for item in record["hypotheses"]] == [[7, 8], [7]]
    assert sum(item["probability"] for item in record["hypotheses"]) == pytest.approx(1.0)
    assert record["sample_weight"] > 0


def test_confidence_filter_rejects_confident_but_wrong_teacher_sequence():
    record = build_confidence_filtered_record(
        [{"tokens": [1, 2], "score": 0.0}, {"tokens": [2], "score": -4.0}],
        target_student_ids=[8, 8],
        teacher_to_student_map=[9, 7, 8],
        teacher_length=8,
        min_top1_posterior=0.5,
        min_score_margin=0.1,
        min_target_similarity=0.75,
        min_hypothesis_posterior=0.0,
        student_blank_id=9,
    )

    assert record["accepted"] is False
    assert record["reason"] == "target_similarity"
    assert record["hypotheses"] == []


def test_sequence_kd_loss_is_finite_and_backpropagates():
    logits = torch.randn(2, 5, 10, requires_grad=True)
    records = [
        _accepted_record(),
        {"accepted": False, "reason": "top1_posterior", "hypotheses": []},
    ]
    criterion = ConfidenceFilteredNBestKDLoss(blank_id=9)

    loss = criterion(logits, torch.tensor([5, 5]), records)
    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0].abs().sum() > 0
    assert logits.grad[1].abs().sum() == 0
    assert criterion.last_diagnostics["accepted_samples"] == 1
    assert criterion.last_diagnostics["rejected_samples"] == 1
    assert criterion.last_diagnostics["valid_hypotheses"] == 2


def test_all_rejected_sequence_kd_returns_differentiable_zero():
    logits = torch.randn(1, 4, 5, requires_grad=True)
    criterion = ConfidenceFilteredNBestKDLoss(blank_id=4)

    loss = criterion(
        logits,
        torch.tensor([4]),
        [{"accepted": False, "reason": "score_margin", "hypotheses": []}],
    )
    loss.backward()

    assert loss.item() == 0.0
    assert logits.grad is not None
    assert logits.grad.abs().sum() == 0


def _record(tokens, *, probability=1.0, similarity=1.0, quality=1.0):
    return {
        "accepted": True,
        "reason": "accepted",
        "hypotheses": [
            {
                "tokens": list(tokens),
                "score": 0.0,
                "probability": float(probability),
            }
        ],
        "sample_weight": float(quality),
        "target_similarity": float(similarity),
        "top1_posterior": float(quality),
    }


def _student_logits_for(tokens, *, steps=4, classes=10):
    logits = torch.full((1, steps, classes), -8.0)
    for index in range(steps):
        logits[0, index, tokens[min(index, len(tokens) - 1)]] = 8.0
    return logits.requires_grad_()


def test_teacher_advantage_gate_rejects_teacher_equal_to_student():
    logits = _student_logits_for([7, 8, 8, 8])
    criterion = ConfidenceFilteredNBestKDLoss(
        blank_id=9,
        min_teacher_advantage=0.0,
    )

    loss = criterion(
        logits,
        torch.tensor([4]),
        [_record([7, 8])],
        target_ids=torch.tensor([[7, 8]]),
        target_lengths=torch.tensor([2]),
    )

    assert loss.item() == 0.0
    assert criterion.last_diagnostics["advantage_rejected_teachers"] == 1
    assert criterion.last_diagnostics["accepted_samples"] == 0


def test_teacher_advantage_gate_accepts_strictly_better_teacher():
    logits = _student_logits_for([7, 7, 7, 7])
    criterion = ConfidenceFilteredNBestKDLoss(
        blank_id=9,
        min_teacher_advantage=0.0,
    )

    loss = criterion(
        logits,
        torch.tensor([4]),
        [_record([7, 8])],
        target_ids=torch.tensor([[7, 8]]),
        target_lengths=torch.tensor([2]),
    )

    assert loss.item() > 0
    assert criterion.last_diagnostics["eligible_teachers"] == 1
    assert criterion.last_diagnostics["accepted_samples"] == 1


def test_multi_teacher_records_are_weighted_per_sample_and_merge_duplicates():
    combined = combine_teacher_nbest_records(
        {
            "cosign": {
                **_record([7, 8], quality=0.8),
                "hypotheses": [
                    {"tokens": [7, 8], "score": 0.0, "probability": 0.75},
                    {"tokens": [7], "score": -1.0, "probability": 0.25},
                ],
            },
            "corrnet": {
                **_record([7, 8], quality=0.2),
                "hypotheses": [
                    {"tokens": [7, 8], "score": 0.0, "probability": 0.5},
                    {"tokens": [8], "score": -1.0, "probability": 0.5},
                ],
            },
        }
    )

    assert combined["accepted"] is True
    assert [item["name"] for item in combined["teachers"]] == ["cosign", "corrnet"]
    assert [item["weight"] for item in combined["teachers"]] == pytest.approx([0.8, 0.2])
    probabilities = {
        tuple(item["tokens"]): item["probability"]
        for item in combined["hypotheses"]
    }
    assert probabilities[(7, 8)] == pytest.approx(0.7)
    assert sum(probabilities.values()) == pytest.approx(1.0)


def test_multi_teacher_advantage_selects_only_the_better_teacher():
    combined = combine_teacher_nbest_records(
        {
            "cosign": _record([7, 8], similarity=1.0, quality=0.8),
            "corrnet": _record([7], similarity=0.5, quality=0.9),
        }
    )
    logits = _student_logits_for([7, 7, 7, 7])
    criterion = ConfidenceFilteredNBestKDLoss(
        blank_id=9,
        min_teacher_advantage=0.0,
    )

    loss = criterion(
        logits,
        torch.tensor([4]),
        [combined],
        target_ids=torch.tensor([[7, 8]]),
        target_lengths=torch.tensor([2]),
    )

    assert loss.item() > 0
    assert criterion.last_diagnostics["eligible_teachers"] == 1
    assert criterion.last_diagnostics["advantage_rejected_teachers"] == 1


def test_multitask_loss_adds_sequence_kd_without_raw_teacher_tensors():
    logits = torch.randn(1, 5, 10, requires_grad=True)
    record = _accepted_record()
    criterion = MultiTaskLoss(
        kd_weight=0.0,
        feature_kd_weight=0.0,
        sequence_kd_weight=0.02,
        ctc_blank=9,
        student_num_classes=10,
    )

    losses = criterion(
        student_logits=logits,
        teacher_logits=None,
        gloss_ids=torch.tensor([[7, 8]]),
        student_lengths=torch.tensor([5]),
        teacher_lengths=torch.tensor([0]),
        gloss_lengths=torch.tensor([2]),
        sequence_kd_targets=[record],
    )

    assert "sequence_kd" in losses
    torch.testing.assert_close(
        losses["total"], losses["ctc"] + 0.02 * losses["sequence_kd"]
    )


def test_sequence_nbest_cache_validates_manifest_and_reads_batches(tmp_path: Path):
    sample_dir = tmp_path / "samples"
    sample_dir.mkdir()
    record = _accepted_record()
    (sample_dir / "sample-a.json").write_text(json.dumps(record), encoding="utf-8")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "complete",
                "sample_ids": ["sample-a"],
                "source_teacher_manifest_sha256": "abc123",
            }
        ),
        encoding="utf-8",
    )

    cache = SequenceNBestCache(
        tmp_path,
        required_sample_ids=["sample-a"],
        expected_source_manifest_sha256="abc123",
    )

    assert cache.get_many(["sample-a"])[0]["accepted"] is True
    assert cache.get("sample-a") is cache.get("sample-a")


def test_sequence_nbest_cache_fails_closed_for_missing_sample(tmp_path: Path):
    (tmp_path / "samples").mkdir()
    (tmp_path / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "status": "complete", "sample_ids": []}),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="missing"):
        SequenceNBestCache(tmp_path, required_sample_ids=["sample-a"])


def test_sequence_nbest_cache_fails_closed_for_student_vocab_mismatch(tmp_path: Path):
    (tmp_path / "samples").mkdir()
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "complete",
                "sample_ids": [],
                "build_config": {
                    "student_vocab_sha256": "cached-vocab",
                    "student_blank_id": 2004,
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="vocabulary"):
        SequenceNBestCache(
            tmp_path,
            required_sample_ids=[],
            expected_student_vocab_sha256="current-vocab",
            expected_student_blank_id=2004,
        )
