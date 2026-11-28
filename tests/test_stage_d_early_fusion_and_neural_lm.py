#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Unit tests for Stage D: HolisticEarlyFusionEncoder, NeuralGlossLM, and export parity."""

from __future__ import annotations

import torch
import torch.nn as nn

from scripts.deploy.export_for_android import (
    CslDailyAndroidWrapper,
    _build_model,
    _detect_sequence_head_config,
)
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.holistic_early_fusion import HolisticEarlyFusionEncoder
from src.student_model.evaluation.neural_gloss_lm import (
    NeuralGlossLM,
    rescore_nbest_hypotheses,
)


def test_early_fusion_encoder_exact_lengths_and_zero_batchnorm():
    enc = HolisticEarlyFusionEncoder(in_channels=3, out_channels=768, dropout=0.1, drop_path=0.1)
    # Zero BatchNorm layers anywhere in the encoder
    bn_modules = [m for m in enc.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))]
    assert len(bn_modules) == 0

    enc.eval()
    for t_len in (17, 64, 91, 93, 96, 128):
        j = torch.randn(2, 3, t_len, 77, 1)
        b = torch.randn(2, 3, t_len, 77, 1)
        m = torch.randn(2, 3, t_len, 77, 1)
        out = enc(j, b, m, return_sequence=True)
        expected_t = (t_len - 1) // 4 + 1
        assert out.shape == (2, expected_t, 768)
        assert torch.isfinite(out).all()


def test_early_fusion_breaks_left_right_hand_symmetry_from_step_zero():
    torch.manual_seed(7)
    enc = HolisticEarlyFusionEncoder(in_channels=3, out_channels=768, dropout=0.0, drop_path=0.0).eval()
    j = torch.randn(1, 3, 32, 77, 1)
    b = torch.randn(1, 3, 32, 77, 1)
    m = torch.randn(1, 3, 32, 77, 1)

    j_swap = j.clone()
    b_swap = b.clone()
    m_swap = m.clone()
    # Swap left hand [9:30] and right hand [30:51]
    j_swap[:, :, :, 9:30, :] = j[:, :, :, 30:51, :]
    j_swap[:, :, :, 30:51, :] = j[:, :, :, 9:30, :]
    b_swap[:, :, :, 9:30, :] = b[:, :, :, 30:51, :]
    b_swap[:, :, :, 30:51, :] = b[:, :, :, 9:30, :]
    m_swap[:, :, :, 9:30, :] = m[:, :, :, 30:51, :]
    m_swap[:, :, :, 30:51, :] = m[:, :, :, 9:30, :]

    with torch.no_grad():
        y1 = enc(j, b, m)
        y2 = enc(j_swap, b_swap, m_swap)
    diff = (y1 - y2).abs().max().item()
    assert diff > 1e-2, f"Expected asymmetric L/R response, got max diff {diff}"


def test_early_fusion_cslt_training_step_and_variable_length_torchscript_parity():
    torch.manual_seed(11)
    enc = HolisticEarlyFusionEncoder(in_channels=3, out_channels=768, dropout=0.1, drop_path=0.1)
    model = CSLTModel(
        encoder=enc,
        in_channels=768,
        out_channels=1024,
        num_classes=2005,
        temporal_adapter_type="legacy",
        sequence_head="bilstm",
        seq_hidden=256,
        seq_layers=2,
        seq_dropout=0.2,
        holistic_context_head="none",
    )
    # 1. Verify forward + backward gradient flow
    model.train()
    j = torch.randn(2, 3, 48, 77, 1)
    b = torch.randn(2, 3, 48, 77, 1)
    m = torch.randn(2, 3, 48, 77, 1)
    out = model(j, b, m, output_lengths=torch.tensor([12, 10]))
    assert out["ctc_logits"].shape == (2, 12, 2005)
    assert out["conv_logits"].shape == (2, 12, 2005)
    assert out["encoder_feat"].shape == (2, 12, 768)
    loss = out["ctc_logits"].pow(2).mean() + out["conv_logits"].pow(2).mean()
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing gradient on {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"

    # 2. Verify checkpoint config detection & _build_model round-trip
    cfg = _detect_sequence_head_config(model.state_dict())
    assert cfg["encoder_arch"] == "holistic_early_fusion"
    assert cfg["sequence_head"] == "bilstm"
    assert cfg["holistic_context_head"] == "none"

    rebuilt = _build_model(**cfg)
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    wrapper = CslDailyAndroidWrapper(rebuilt).eval()

    # 3. Verify TorchScript variable-length trace parity (trace T=96, run T=64 and T=113)
    ex96 = torch.randn(1, 3, 96, 77, 1)
    ex64 = torch.randn(1, 3, 64, 77, 1)
    ex113 = torch.randn(1, 3, 113, 77, 1)
    with torch.inference_mode():
        traced = torch.jit.trace(wrapper, ex96, strict=False)
        traced = torch.jit.freeze(traced.eval())
        for ex in (ex96, ex64, ex113):
            eager_y = wrapper(ex)
            traced_y = traced(ex)
            assert traced_y.shape == eager_y.shape
            torch.testing.assert_close(traced_y, eager_y, rtol=1e-4, atol=1e-4)


def test_neural_gloss_lm_strict_causality_and_rescoring():
    torch.manual_seed(42)
    lm = NeuralGlossLM(vocab_size=50, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.0).eval()

    seq_a = torch.tensor([[50, 5, 10, 15, 20]], dtype=torch.long)
    seq_b = torch.tensor([[50, 5, 10, 33, 44]], dtype=torch.long)
    with torch.no_grad():
        logits_a = lm(seq_a)
        logits_b = lm(seq_b)
    # Positions 0, 1, 2 must NOT depend on tokens at positions 3, 4
    torch.testing.assert_close(logits_a[:, :3, :], logits_b[:, :3, :], rtol=1e-5, atol=1e-5)

    scores = lm.score_sequences([[5, 10, 15], [5, 10], []], torch.device("cpu"))
    assert len(scores) == 3
    assert all(isinstance(s, float) and s < 0.0 for s in scores)

    nbest = [
        {"tokens": [5, 10], "score": -2.0},
        {"tokens": [5, 11], "score": -2.1},
    ]
    picked = rescore_nbest_hypotheses(nbest, [-10.0, -1.0], lm_weight=0.2, word_bonus=0.0)
    assert picked == [5, 11]
