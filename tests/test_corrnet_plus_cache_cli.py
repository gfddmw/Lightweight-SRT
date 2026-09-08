from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from scripts.feature_extraction.extract_corrnet_plus_teacher_features import (
    build_parser,
    cached_sample_metadata,
    enrich_corrnet_plus_manifest,
    validate_resume_manifest,
)
from scripts.evaluation.validate_teacher_cache import (
    build_parser as build_validator_parser,
    load_manifest,
    resolve_gloss_dict_path,
    resolve_inference_precision,
    runner_class_for_arch,
)
from src.common.corrnet_plus_teacher import OFFICIAL_SOURCE_COMMIT
from src.common.teacher_cache import sha256_file


def test_extractor_parser_exposes_required_corrnet_plus_options():
    parser = build_parser()

    args = parser.parse_args(
        [
            "--output-root",
            "cache",
            "--checkpoint",
            "teacher.pt",
            "--gloss-dict",
            "gloss.npy",
            "--subset",
            "dev",
            "--limit",
            "30",
            "--device",
            "cpu",
            "--precision",
            "fp32",
        ]
    )

    assert args.output_root == "cache"
    assert args.checkpoint == "teacher.pt"
    assert args.gloss_dict == "gloss.npy"
    assert args.subset == "dev"
    assert args.limit == 30
    assert args.device == "cpu"
    assert args.precision == "fp32"
    assert args.resume is False


def test_extractor_parser_exposes_resume_flag():
    args = build_parser().parse_args(
        [
            "--output-root",
            "cache",
            "--subset",
            "all",
            "--resume",
        ]
    )

    assert args.resume is True


def test_manifest_records_teacher_source_gloss_hash_and_official_preprocessing(tmp_path):
    gloss_dict = tmp_path / "gloss_dict.npy"
    gloss_dict.write_bytes(b"gloss-fixture")
    manifest = {"schema_version": 2}

    enriched = enrich_corrnet_plus_manifest(
        manifest,
        gloss_dict_path=gloss_dict,
        source_root=Path("src/teacher_model/CorrNet_Plus").resolve(),
        source_commit=OFFICIAL_SOURCE_COMMIT,
    )

    assert enriched is manifest
    assert manifest["teacher"]["family"] == "CorrNet+"
    assert manifest["teacher"]["source_commit"] == OFFICIAL_SOURCE_COMMIT
    assert manifest["teacher"]["source_root"].endswith(
        "src\\teacher_model\\CorrNet_Plus"
    )
    assert manifest["teacher"]["gloss_dict"]["path"] == str(gloss_dict.resolve())
    assert manifest["teacher"]["gloss_dict"]["sha256"] == sha256_file(gloss_dict)
    assert manifest["preprocessing"]["resize"] == [256, 256]
    assert manifest["preprocessing"]["crop"] == [224, 224]
    assert (
        manifest["preprocessing"]["temporal_padding"]
        == "official_conv_type_2_replicate"
    )


def test_manifest_records_fp32_inference_precision(tmp_path):
    gloss_dict = tmp_path / "gloss_dict.npy"
    gloss_dict.write_bytes(b"gloss-fixture")

    manifest = enrich_corrnet_plus_manifest(
        {"schema_version": 2},
        gloss_dict_path=gloss_dict,
        source_root=Path("src/teacher_model/CorrNet_Plus").resolve(),
        source_commit=OFFICIAL_SOURCE_COMMIT,
        precision="fp32",
    )

    assert manifest["preprocessing"]["compute_precision"] == "fp32"


def _resume_manifest(
    *,
    checkpoint,
    gloss_dict,
    annotations,
    videos,
    sample_ids,
):
    return {
        "schema_version": 2,
        "status": "extracting",
        "checkpoint": {
            "path": str(checkpoint.resolve()),
            "sha256": sha256_file(checkpoint),
        },
        "preprocessing": {
            "decoder": "opencv.VideoCapture",
            "color": "BGR_to_RGB",
            "resize": [256, 256],
            "resize_interpolation": "cv2.INTER_LANCZOS4",
            "crop": [224, 224],
            "crop_mode": "center",
            "normalization": "float32(x) / 127.5 - 1.0",
            "temporal_padding": "official_conv_type_2_replicate",
            "temporal_kernels": ["K5", "P2", "K5", "P2"],
            "layout": "T,C,H,W",
            "compute_precision": "fp16",
        },
        "output_branch": "sequence_logits",
        "subset": "all",
        "sample_count": len(sample_ids),
        "sample_ids": list(sample_ids),
        "teacher": {
            "family": "CorrNet+",
            "source_commit": OFFICIAL_SOURCE_COMMIT,
            "gloss_dict": {
                "path": str(gloss_dict.resolve()),
                "sha256": sha256_file(gloss_dict),
            },
        },
        "paths": {
            "annotations": str(annotations.resolve()),
            "videos": str(videos.resolve()),
        },
    }


def test_resume_manifest_accepts_exact_compatible_task(tmp_path):
    checkpoint = tmp_path / "teacher.pt"
    checkpoint.write_bytes(b"teacher")
    gloss_dict = tmp_path / "gloss.npy"
    gloss_dict.write_bytes(b"gloss")
    annotations = tmp_path / "annotations.json"
    annotations.write_text("{}", encoding="utf-8")
    videos = tmp_path / "videos"
    videos.mkdir()
    sample_ids = ["sample-a", "sample-b"]
    manifest = _resume_manifest(
        checkpoint=checkpoint,
        gloss_dict=gloss_dict,
        annotations=annotations,
        videos=videos,
        sample_ids=sample_ids,
    )

    validate_resume_manifest(
        manifest,
        checkpoint=checkpoint,
        gloss_dict=gloss_dict,
        source_commit=OFFICIAL_SOURCE_COMMIT,
        precision="fp16",
        subset="all",
        sample_ids=sample_ids,
        annotations_path=annotations,
        video_dir=videos,
    )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda manifest: manifest["checkpoint"].update(sha256="wrong"),
            "checkpoint",
        ),
        (
            lambda manifest: manifest["teacher"]["gloss_dict"].update(
                sha256="wrong"
            ),
            "gloss",
        ),
        (
            lambda manifest: manifest["preprocessing"].update(
                compute_precision="fp32"
            ),
            "precision",
        ),
        (
            lambda manifest: manifest.update(sample_ids=["different"]),
            "sample",
        ),
    ],
)
def test_resume_manifest_rejects_incompatible_task(tmp_path, mutate, message):
    checkpoint = tmp_path / "teacher.pt"
    checkpoint.write_bytes(b"teacher")
    gloss_dict = tmp_path / "gloss.npy"
    gloss_dict.write_bytes(b"gloss")
    annotations = tmp_path / "annotations.json"
    annotations.write_text("{}", encoding="utf-8")
    videos = tmp_path / "videos"
    videos.mkdir()
    sample_ids = ["sample-a", "sample-b"]
    manifest = _resume_manifest(
        checkpoint=checkpoint,
        gloss_dict=gloss_dict,
        annotations=annotations,
        videos=videos,
        sample_ids=sample_ids,
    )
    incompatible = copy.deepcopy(manifest)
    mutate(incompatible)

    with pytest.raises(RuntimeError, match=message):
        validate_resume_manifest(
            incompatible,
            checkpoint=checkpoint,
            gloss_dict=gloss_dict,
            source_commit=OFFICIAL_SOURCE_COMMIT,
            precision="fp16",
            subset="all",
            sample_ids=sample_ids,
            annotations_path=annotations,
            video_dir=videos,
        )


def test_cached_sample_metadata_accepts_only_complete_valid_pair(tmp_path):
    feature_path = tmp_path / "feature.npy"
    logit_path = tmp_path / "logit.npy"
    np.save(feature_path, np.zeros((2, 1024), dtype=np.float32))
    np.save(logit_path, np.zeros((2, 2001), dtype=np.float32))

    metadata = cached_sample_metadata(
        feature_path,
        logit_path,
        frame_count=5,
    )

    assert metadata == {
        "frame_count": 5,
        "teacher_length": 2,
        "feature_shape": [2, 1024],
        "logit_shape": [2, 2001],
    }

    logit_path.unlink()
    assert (
        cached_sample_metadata(feature_path, logit_path, frame_count=5) is None
    )

    np.save(logit_path, np.zeros((2, 2000), dtype=np.float32))
    assert (
        cached_sample_metadata(feature_path, logit_path, frame_count=5) is None
    )


def test_validator_parser_selects_corrnet_plus():
    args = build_validator_parser().parse_args(
        [
            "--cache-root",
            "cache",
            "--mode",
            "pilot",
            "--teacher-arch",
            "corrnet_plus",
        ]
    )

    assert args.teacher_arch == "corrnet_plus"
    assert runner_class_for_arch(args.teacher_arch).__name__ == "CorrNetPlusRunner"


def test_validator_uses_manifest_gloss_dictionary_for_corrnet_plus(tmp_path):
    gloss_dict = tmp_path / "gloss_dict.npy"
    gloss_dict.write_bytes(b"fixture")
    manifest = {
        "teacher": {
            "family": "CorrNet+",
            "gloss_dict": {"path": str(gloss_dict)},
        }
    }

    resolved = resolve_gloss_dict_path(
        teacher_arch="corrnet_plus",
        explicit_path=None,
        manifest=manifest,
    )

    assert resolved == gloss_dict.resolve()


def test_validator_uses_manifest_inference_precision_for_corrnet_plus():
    assert (
        resolve_inference_precision(
            teacher_arch="corrnet_plus",
            manifest={"preprocessing": {"compute_precision": "fp32"}},
        )
        == "fp32"
    )
    assert (
        resolve_inference_precision(
            teacher_arch="corrnet_plus",
            manifest={"preprocessing": {}},
        )
        == "fp16"
    )
    assert (
        resolve_inference_precision(
            teacher_arch="corrnet",
            manifest={"preprocessing": {"compute_precision": "fp32"}},
        )
        is None
    )


def test_validator_rejects_tampered_manifest_gloss_dictionary(tmp_path):
    checkpoint = tmp_path / "teacher.pt"
    checkpoint.write_bytes(b"checkpoint")
    gloss_dict = tmp_path / "gloss_dict.npy"
    gloss_dict.write_bytes(b"original")
    manifest = {
        "status": "complete",
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": sha256_file(checkpoint),
        },
        "teacher": {
            "family": "CorrNet+",
            "gloss_dict": {
                "path": str(gloss_dict),
                "sha256": sha256_file(gloss_dict),
            },
        },
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(__import__("json").dumps(manifest), encoding="utf-8")
    gloss_dict.write_bytes(b"tampered")

    try:
        load_manifest(tmp_path)
    except RuntimeError as error:
        assert "gloss dictionary SHA256" in str(error)
    else:
        raise AssertionError("tampered glossary was accepted")
