import copy
import json

import numpy as np
import pytest

from scripts.cache_csl_daily_teacher_nbest import (
    build_config,
    build_parser,
    build_record_from_logits,
    validate_build_config,
)
from scripts.merge_csl_daily_teacher_nbest import merge_cache_roots


def test_parser_exposes_sequence_kd_cache_controls():
    args = build_parser().parse_args(
        [
            "--teacher-cache-root",
            "teacher-cache",
            "--output-root",
            "nbest-cache",
            "--subset",
            "train",
            "--beam-width",
            "12",
            "--nbest-size",
            "5",
            "--min-top1-posterior",
            "0.6",
            "--workers",
            "3",
            "--resume",
        ]
    )

    assert args.teacher_cache_root == "teacher-cache"
    assert args.output_root == "nbest-cache"
    assert args.subset == "train"
    assert args.beam_width == 12
    assert args.nbest_size == 5
    assert args.min_top1_posterior == pytest.approx(0.6)
    assert args.workers == 3
    assert args.resume is True


def test_parser_supports_cosign_native_vocabulary_and_blank():
    args = build_parser().parse_args(
        [
            "--teacher-cache-root",
            "cosign-cache",
            "--output-root",
            "cosign-nbest",
            "--teacher-vocab-mode",
            "native",
            "--teacher-blank-id",
            "2004",
        ]
    )

    assert args.teacher_vocab_mode == "native"
    assert args.teacher_blank_id == 2004


def test_build_record_from_logits_maps_and_accepts_reliable_top1():
    logits = np.asarray(
        [
            [-4.0, 6.0, -4.0],
            [6.0, -4.0, -4.0],
            [-4.0, -4.0, 6.0],
        ],
        dtype=np.float32,
    )

    record = build_record_from_logits(
        logits,
        target_student_ids=[7, 8],
        teacher_to_student_map=[9, 7, 8],
        beam_width=4,
        nbest_size=2,
        token_top_k=3,
        posterior_temperature=1.0,
        min_top1_posterior=0.5,
        min_score_margin=0.0,
        min_target_similarity=1.0,
        min_hypothesis_posterior=0.0,
        student_blank_id=9,
    )

    assert record["accepted"] is True
    assert record["hypotheses"][0]["tokens"] == [7, 8]
    assert record["teacher_length"] == 3


def test_build_record_from_logits_supports_native_teacher_blank():
    logits = np.full((3, 10), -6.0, dtype=np.float32)
    logits[0, 7] = 6.0
    logits[1, 9] = 6.0
    logits[2, 8] = 6.0

    record = build_record_from_logits(
        logits,
        target_student_ids=[7, 8],
        teacher_to_student_map=list(range(10)),
        teacher_blank_id=9,
        beam_width=4,
        nbest_size=2,
        token_top_k=3,
        posterior_temperature=1.0,
        min_top1_posterior=0.5,
        min_score_margin=0.0,
        min_target_similarity=1.0,
        min_hypothesis_posterior=0.0,
        student_blank_id=9,
    )

    assert record["accepted"] is True
    assert record["hypotheses"][0]["tokens"] == [7, 8]


def test_resume_build_config_rejects_changed_confidence_gate():
    requested = build_config(
        source_teacher_manifest_sha256="abc",
        subset="train",
        sample_ids=["a", "b"],
        beam_width=10,
        nbest_size=4,
        token_top_k=20,
        posterior_temperature=1.0,
        min_top1_posterior=0.5,
        min_score_margin=0.0,
        min_target_similarity=0.75,
        min_hypothesis_posterior=0.05,
        student_blank_id=2004,
    )
    existing = copy.deepcopy(requested)
    existing["confidence_filter"]["min_target_similarity"] = 0.5

    with pytest.raises(RuntimeError, match="configuration"):
        validate_build_config(existing, requested)


def _write_nbest_cache(root, *, teacher_name, sample_record):
    samples = root / "samples"
    samples.mkdir(parents=True)
    (samples / "sample-a.json").write_text(
        json.dumps(sample_record), encoding="utf-8"
    )
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "complete",
                "sample_ids": ["sample-a"],
                "source_teacher_manifest_sha256": f"{teacher_name}-source",
                "build_config": {
                    "student_vocab_sha256": "shared-vocab",
                    "student_blank_id": 9,
                },
            }
        ),
        encoding="utf-8",
    )


def test_merge_cache_roots_keeps_per_teacher_provenance(tmp_path):
    from src.student_model.distillation.sequence_nbest_kd import (
        build_confidence_filtered_record,
    )

    record = build_confidence_filtered_record(
        [{"tokens": [1, 2], "score": 0.0}],
        target_student_ids=[7, 8],
        teacher_to_student_map=[9, 7, 8],
        teacher_length=3,
        min_top1_posterior=0.0,
        min_target_similarity=1.0,
        min_hypothesis_posterior=0.0,
        student_blank_id=9,
    )
    cosign = tmp_path / "cosign"
    corrnet = tmp_path / "corrnet"
    output = tmp_path / "merged"
    _write_nbest_cache(cosign, teacher_name="cosign", sample_record=record)
    _write_nbest_cache(corrnet, teacher_name="corrnet", sample_record=record)

    manifest = merge_cache_roots(
        {"cosign": cosign, "corrnet": corrnet},
        output,
    )

    merged = json.loads(
        (output / "samples" / "sample-a.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "complete"
    assert manifest["source_caches"][0]["name"] == "cosign"
    assert [item["name"] for item in merged["teachers"]] == ["cosign", "corrnet"]
