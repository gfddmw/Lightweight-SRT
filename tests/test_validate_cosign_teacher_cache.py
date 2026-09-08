import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.evaluation.validate_cosign_teacher_cache import (
    build_parser,
    load_native_reference,
    validate_full_dev,
)


def _logits(path, *, steps, classes, tokens):
    logits = np.full((steps, classes), -10.0, dtype=np.float32)
    for step, token in enumerate(tokens):
        logits[step, token] = 10.0
    np.save(path, logits)


def test_parser_exposes_pilot_and_full_dev_modes():
    args = build_parser().parse_args(
        ["--cache-root", "cache", "--mode", "full-dev"]
    )
    assert args.mode == "full-dev"
    assert args.pilot_count == 30


def test_native_reference_rejects_blank_in_ground_truth():
    assert load_native_reference({"gloss_ids": [4, 8]}, blank_id=9) == [4, 8]
    with pytest.raises(ValueError, match="blank"):
        load_native_reference({"gloss_ids": [4, 9]}, blank_id=9)


def test_full_dev_gate_scores_native_ids_and_manifest_dimensions(tmp_path: Path):
    global_index = tmp_path / "global_index.json"
    global_index.write_text(
        json.dumps(
            {
                "dev-a": {"subset": "dev", "gloss_ids": [4, 5]},
                "dev-b": {"subset": "dev", "gloss_ids": [6]},
                "train-a": {"subset": "train", "gloss_ids": [4]},
            }
        ),
        encoding="utf-8",
    )
    logits_dir = tmp_path / "logits"
    logits_dir.mkdir()
    _logits(logits_dir / "dev-a.npy", steps=5, classes=10, tokens=[9, 4, 4, 9, 5])
    _logits(logits_dir / "dev-b.npy", steps=3, classes=10, tokens=[6, 6, 9])
    manifest = {
        "sample_ids": ["dev-a", "dev-b", "train-a"],
        "teacher": {"num_classes": 10, "blank_id": 9},
        "paths": {"global_index": str(global_index)},
    }
    args = SimpleNamespace(
        beam_width=3,
        beam_token_top_k=10,
        max_greedy_wer=0.0,
        max_beam_wer=0.0,
    )

    result = validate_full_dev(args, tmp_path, manifest)

    assert result["passed"] is True
    assert result["sample_count"] == 2
    assert result["greedy_wer"] == 0.0
    assert result["blank_id"] == 9
