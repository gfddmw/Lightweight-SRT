"""Local-only semantic similarity: synthetic pairs, never dataset examples."""
import importlib
from pathlib import Path

import pytest


def module():
    try:
        return importlib.import_module("src.student_model.evaluation.sentence_similarity")
    except ModuleNotFoundError as exc:
        pytest.fail(f"Sentence similarity implementation is missing: {exc}")


def test_quality_selection_score_is_explicit_weighted_heuristic():
    assert module().quality_selection_score(20.0, 0.80, 0.75) == pytest.approx(57.5)


def test_missing_critical_rate_contributes_zero():
    assert module().quality_selection_score(20.0, None, 0.75) == pytest.approx(29.5)


def test_blank_pairs_score_zero_without_loading_a_model(tmp_path):
    scorer = module().ChineseSentenceSimilarity(tmp_path)
    assert scorer.score_pairs(["你好", "", "   "], ["  ", "你好", ""]) == [0.0] * 3
    assert scorer.score_pairs([], []) == []


def test_pair_length_and_batch_size_are_validated(tmp_path):
    scorer = module().ChineseSentenceSimilarity(tmp_path)
    with pytest.raises(ValueError, match="same length"):
        scorer.score_pairs(["你好"], [])
    with pytest.raises(ValueError, match="batch_size"):
        scorer.score_pairs([], [], batch_size=0)


def test_real_local_model_identical_paraphrase_and_batch_parity():
    model_dir = Path(__file__).resolve().parents[1] / "pretrained" / "bge_small_zh_v15_7999e1d"
    if not (model_dir / "model.safetensors").is_file():
        pytest.skip("Pinned local BGE artifacts are not installed")
    pytest.importorskip("transformers")
    scorer = module().ChineseSentenceSimilarity(model_dir)
    reference = "小女孩正在公园里骑自行车。"
    hypotheses = [reference, "一个女孩在公园骑车。", "服务器的硬盘昨天发生了故障。", ""]
    batched = scorer.score_pairs([reference] * len(hypotheses), hypotheses, batch_size=2)
    # A fresh scorer avoids testing only cache lookup instead of padding parity.
    scalar_scorer = module().ChineseSentenceSimilarity(model_dir)
    scalar = [scalar_scorer.score_pairs([reference], [hypothesis], batch_size=1)[0] for hypothesis in hypotheses]
    assert batched[0] == pytest.approx(1.0, abs=1e-5)
    assert batched[1] > batched[2]
    assert batched[3] == 0.0
    assert batched == pytest.approx(scalar, abs=1e-5)
    assert scorer.metadata["revision"] == "7999e1d3359715c523056ef9478215996d62a620"
    assert scorer.metadata["pooling"] == "CLS"
    assert scorer.metadata["normalization"] == "L2"
    assert scorer.metadata["device"] == "cpu"
    assert "model.safetensors" in scorer.metadata["artifact_sha256"]
