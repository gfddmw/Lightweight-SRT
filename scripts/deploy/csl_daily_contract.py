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
    temperature: float = 1.9
    blank_bias: float = -0.16
    beam_width: int = 10
    token_top_k: int = 12
    dev_wer: float = 38.70059953505445
    dev_bleu_4: float = 35.55197307277955
    dev_rouge_l: float = 68.7401840837515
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
        / "work_dir/holistic77_d3_residual_phase1_seed42_20260802/"
        "best_model_by_dev_wer.pt"
    ),
    checkpoint_sha256=(
        "c8b8142181da2207fd59e0ab1ff766f6809429f022cd72891f0119d867c6833d"
    ),
    vocabulary_path=(
        PROJECT_ROOT / "data/csl_daily/vocabularies/gloss_vocab.json"
    ),
    output_path=(
        PROJECT_ROOT
        / "android/app/src/main/assets/"
        "csl_daily_holistic77_residual020_v1.ptl"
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
