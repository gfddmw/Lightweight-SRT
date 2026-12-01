from __future__ import annotations

from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

from src.student_model.evaluation.neural_gloss_lm import NeuralGlossLM
from scripts.deploy.export_neural_gloss_lm_onnx import (
    OnnxCausalGlossLMWrapper,
    export_gloss_lm_to_onnx,
    ort_score_sequences,
)


def test_onnx_causal_wrapper_matches_eager_forward_with_padding():
    torch.manual_seed(123)
    lm = NeuralGlossLM(
        vocab_size=64,
        d_model=32,
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        dropout=0.1,
        max_len=32,
    ).eval()
    wrapper = OnnxCausalGlossLMWrapper(lm).eval()

    # Variable-length batch including empty body (BOS only), 1-token, 3-token, and full 5-token rows
    batch = torch.tensor(
        [
            [64, 4, 9, 15, 0, 0],
            [64, 7, 12, 19, 25, 31],
            [64, 0, 0, 0, 0, 0],
            [64, 5, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    valid_lens = [4, 6, 1, 2]

    with torch.no_grad():
        ref_log_probs = F.log_softmax(lm(batch).float(), dim=-1)
        got_log_probs = wrapper(batch)
        unpadded_row0 = wrapper(torch.tensor([[64, 4, 9, 15]], dtype=torch.long))

    assert got_log_probs.dtype == torch.float32
    assert got_log_probs.shape == (4, 6, 66)
    assert torch.isfinite(got_log_probs).all()
    for row_idx, vlen in enumerate(valid_lens):
        assert torch.allclose(
            ref_log_probs[row_idx, :vlen],
            got_log_probs[row_idx, :vlen],
            atol=1e-5,
        )
    # Strict causal + padding invariance: trailing pad tokens do not perturb valid prefix positions
    assert torch.allclose(unpadded_row0[0], got_log_probs[0, :4], atol=1e-5)


def test_gloss_lm_onnx_fp32_fp16_int8_match_pytorch_sequence_scores(tmp_path: Path):
    torch.manual_seed(20261201)
    lm = NeuralGlossLM(
        vocab_size=64,
        d_model=32,
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        dropout=0.1,
        max_len=32,
    ).eval()
    ckpt_path = tmp_path / "tiny_lm.pt"
    torch.save(
        {
            "model_state_dict": lm.state_dict(),
            "config": {
                "vocab_size": 64,
                "d_model": 32,
                "nhead": 4,
                "num_layers": 2,
                "dim_feedforward": 64,
                "dropout": 0.1,
                "max_len": 32,
            },
        },
        ckpt_path,
    )

    manifest = export_gloss_lm_to_onnx(ckpt_path, tmp_path)
    fp32_path = tmp_path / manifest["fp32_asset"]
    fp16_path = tmp_path / manifest["fp16_asset"]
    int8_path = tmp_path / manifest["int8_asset"]
    assert fp32_path.is_file()
    assert fp16_path.is_file()
    assert int8_path.is_file()
    assert fp16_path.stat().st_size < fp32_path.stat().st_size
    assert int8_path.stat().st_size < fp32_path.stat().st_size

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_fp16 = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    seqs = [[], [4, 9, 15], [7, 12, 19, 25, 31], [5]]
    ref_scores = lm.score_sequences(seqs, torch.device("cpu"))

    got_fp32 = ort_score_sequences(sess_fp32, seqs, bos_id=64, eos_id=65, pad_id=0, max_len=32)
    got_fp16 = ort_score_sequences(sess_fp16, seqs, bos_id=64, eos_id=65, pad_id=0, max_len=32)
    got_int8 = ort_score_sequences(sess_int8, seqs, bos_id=64, eos_id=65, pad_id=0, max_len=32)

    assert np.allclose(ref_scores, got_fp32, atol=1e-4)
    assert np.allclose(ref_scores, got_fp16, atol=2e-2)
    assert np.isfinite(got_int8).all()
    assert np.allclose(ref_scores, got_int8, atol=2.5e-1)

    # Edge cases: empty batch and single empty-hypothesis batch (seq_len == 1, BOS -> EOS)
    assert ort_score_sequences(sess_fp16, [], bos_id=64, eos_id=65, pad_id=0, max_len=32) == []
    ref_empty_only = lm.score_sequences([[]], torch.device("cpu"))
    got_empty_fp32 = ort_score_sequences(sess_fp32, [[]], bos_id=64, eos_id=65, pad_id=0, max_len=32)
    got_empty_fp16 = ort_score_sequences(sess_fp16, [[]], bos_id=64, eos_id=65, pad_id=0, max_len=32)
    assert np.allclose(ref_empty_only, got_empty_fp32, atol=1e-4)
    assert np.allclose(ref_empty_only, got_empty_fp16, atol=2e-2)
