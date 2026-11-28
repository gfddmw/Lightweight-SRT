"""Pinned deployment contract for the best validated CSL-Daily pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class CslDailyContract:
    checkpoint_path: Path
    checkpoint_sha256: str
    vocabulary_path: Path
    output_path: Path
    android_lite_runtime_version: str = "1.13.1"
    point_count: int = 77
    class_count: int = 2005
    blank_id: int = 2004
    token_min_id: int = 4
    token_max_id: int = 2003
    residual_scale: float = 0.2
    pipeline: str = "holistic77_geom_asym_conformer3_prefix_beam"
    temperature: float = 1.8
    blank_bias: float = -0.30
    beam_width: int = 10
    token_top_k: int = 12
    dev_wer: float = 35.445980668053345
    dev_bleu_4: float = 40.14362896535606
    dev_rouge_l: float = 71.28346838400422
    test_wer: float = 34.081315263274824
    test_bleu_4: float = 42.30871307092035
    test_rouge_l: float = 72.25900822043452
    body_indices: tuple[int, ...] = (0, 11, 12, 13, 14, 15, 16, 23, 24)
    face_indices: tuple[int, ...] = (
        10,
        70,
        63,
        105,
        336,
        296,
        334,
        33,
        159,
        133,
        362,
        386,
        263,
        1,
        2,
        98,
        327,
        61,
        13,
        291,
        14,
        78,
        308,
        234,
        454,
        152,
    )


CONTRACT = CslDailyContract(
    checkpoint_path=(
        PROJECT_ROOT
        / "work_dir/CSL/stage_d5_conformer3_e0init_seed123_20261128_d5_lowram/"
        "best_model_by_dev_wer.pt"
    ),
    checkpoint_sha256=(
        "fea9917f7d170ddd2a89403fc97cc203e81291ca45a7d5e065dccdfebd9b009a"
    ),
    vocabulary_path=(
        PROJECT_ROOT / "data/csl_daily/vocabularies/gloss_vocab.json"
    ),
    output_path=(
        PROJECT_ROOT
        / "android/app/src/main/assets/"
        "csl_daily_holistic77_conformer3_v2.ptl"
    ),
)


def load_gloss_tokens(path: Path = CONTRACT.vocabulary_path) -> list[str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    idx2word = payload["idx2word"]
    tokens = [idx2word[str(index)] for index in range(len(idx2word))]
    if len(tokens) != CONTRACT.token_max_id + 1:
        raise ValueError(
            f"Expected {CONTRACT.token_max_id + 1} vocabulary entries, "
            f"got {len(tokens)}"
        )
    return tokens


def export_android_vocabulary(
    output: Path = (
        PROJECT_ROOT / "android/app/src/main/assets/csl_daily_gloss_vocab.txt"
    ),
) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(load_gloss_tokens()) + "\n", encoding="utf-8")
    return output
