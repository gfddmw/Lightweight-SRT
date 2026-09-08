from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.feature_extraction.extract_cosign_teacher_features import (
    COSIGN_SOURCE_COMMIT,
    build_parser,
    enrich_cosign_manifest,
    tensors_to_cache_results,
    validate_cosign_arrays,
)


def test_parser_defaults_to_native_csldaily_cache_contract():
    args = build_parser().parse_args(
        ["--checkpoint", "teacher.pt", "--output-root", "cache", "--subset", "dev"]
    )

    assert args.teacher_num_classes == 2005
    assert args.teacher_blank_id == 2004
    assert args.skeleton_dir.endswith("skeletons77")
    assert args.hand42_skeleton_dir.endswith("skeletons")


def test_tensors_to_cache_results_slices_each_sample_to_its_valid_length():
    output = {
        "features": torch.arange(2 * 4 * 3).reshape(2, 4, 3).float(),
        "logits": torch.arange(2 * 4 * 5).reshape(2, 4, 5).float(),
        "lengths": torch.tensor([4, 2]),
    }

    results = tensors_to_cache_results(output, ["a", "b"], [9, 7])

    assert results["a"]["features"].shape == (4, 3)
    assert results["b"]["logits"].shape == (2, 5)
    assert results["b"]["input_length"] == 7
    assert results["b"]["teacher_length"] == 2
    assert results["a"]["features"].dtype == np.float32


def test_validate_cosign_arrays_fails_closed_on_shape_or_nonfinite_values():
    validate_cosign_arrays(
        np.zeros((3, 1024), dtype=np.float32),
        np.zeros((3, 2005), dtype=np.float32),
        feature_dim=1024,
        num_classes=2005,
    )

    with pytest.raises(ValueError, match="logits"):
        validate_cosign_arrays(
            np.zeros((3, 1024), dtype=np.float32),
            np.zeros((3, 2004), dtype=np.float32),
            feature_dim=1024,
            num_classes=2005,
        )
    with pytest.raises(ValueError, match="finite"):
        validate_cosign_arrays(
            np.full((3, 1024), np.nan, dtype=np.float32),
            np.zeros((3, 2005), dtype=np.float32),
            feature_dim=1024,
            num_classes=2005,
        )


def test_manifest_records_cosign_source_layout_and_native_vocabulary(tmp_path: Path):
    vocab = tmp_path / "gloss_vocab.json"
    vocab.write_text('{"vocab": {"<PAD>": 0}}\n', encoding="utf-8")
    manifest = {"preprocessing": {}}

    enriched = enrich_cosign_manifest(
        manifest,
        gloss_vocab_path=vocab,
        feature_dim=1024,
        num_classes=2005,
        blank_id=2004,
    )

    assert enriched["teacher"]["family"] == "CoSign"
    assert enriched["teacher"]["source_commit"] == COSIGN_SOURCE_COMMIT
    assert enriched["teacher"]["blank_id"] == 2004
    assert enriched["teacher"]["gloss_vocab"]["path"] == str(vocab.resolve())
    assert len(enriched["teacher"]["gloss_vocab"]["sha256"]) == 64
    assert enriched["preprocessing"]["input_layout"] == "holistic77"
    assert enriched["preprocessing"]["part_splits"] == [9, 30, 51, 71, 77]
