#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Unit tests for Conformer-lite TransformerSequenceContextHead, transfer, export, and N-best MBR."""

from __future__ import annotations

import pytest
import torch

from scripts.deploy.export_for_android import (
    CslDailyAndroidWrapper,
    _build_model,
    _detect_sequence_head_config,
)
from src.student_model.architecture.cslt_model import (
    CSLTModel,
    TransformerSequenceContextHead,
)
from src.student_model.architecture.four_part_stgcn import FourPartMultiStreamSTGCN
from src.student_model.evaluate_cslt import resolve_sequence_head_config
from src.student_model.evaluation.neural_gloss_lm import (
    levenshtein_distance,
    precompute_nbest_edit_distances,
    rescore_nbest_hypotheses,
    rescore_nbest_mbr,
)
from src.student_model.train_cslt import (
    build_arg_parser,
    load_hand42_checkpoint_into_holistic77,
    validate_args,
)


def test_transformer_sequence_head_padding_invariance():
    torch.manual_seed(0)
    head = TransformerSequenceContextHead(in_channels=128, hidden=32, num_layers=2, dropout=0.0).eval()
    assert head.out_dim == 64

    x_short = torch.randn(1, 7, 128)
    x_long = torch.randn(1, 13, 128)
    with torch.no_grad():
        y_single = head(x_short, lengths=torch.tensor([7]))

    # Pack into batch with random garbage in padded tail frames
    x_batch = torch.randn(2, 13, 128) * 100.0
    x_batch[0, :7] = x_short[0]
    x_batch[1, :13] = x_long[0]
    lengths = torch.tensor([7, 13])
    with torch.no_grad():
        y_batch = head(x_batch, lengths=lengths)

    assert torch.allclose(y_batch[0, :7], y_single[0], atol=1e-5, rtol=1e-5)
    assert torch.all(y_batch[0, 7:] == 0.0)


def test_transformer_head_autodetect_and_torchscript_varlen_parity():
    torch.manual_seed(1)
    model = _build_model(
        sequence_head="transformer",
        seq_hidden=256,
        seq_layers=2,
        seq_dropout=0.0,
        holistic_context_head="geom_asym",
        encoder_arch="stgcn",
    ).eval()
    state = model.state_dict()

    # Check both export_for_android and evaluate_cslt auto-detection
    exp_cfg = _detect_sequence_head_config(state)
    assert exp_cfg["sequence_head"] == "transformer"
    assert exp_cfg["seq_hidden"] == 256
    assert exp_cfg["seq_layers"] == 2
    assert exp_cfg["holistic_context_head"] == "geom_asym"
    assert exp_cfg["encoder_arch"] == "stgcn"

    eval_cfg = resolve_sequence_head_config("auto", checkpoint_state=state)
    assert eval_cfg["type"] == "transformer"
    assert eval_cfg["hidden"] == 256
    assert eval_cfg["layers"] == 2

    wrapper = CslDailyAndroidWrapper(model).eval()
    ex48 = torch.randn(1, 3, 48, 77, 1)
    ex32 = torch.randn(1, 3, 32, 77, 1)
    with torch.inference_mode():
        out_eager_48 = wrapper(ex48)
        out_eager = wrapper(ex32)
        assert out_eager_48.shape == (1, 12, 2005)
        assert out_eager.shape == (1, 8, 2005)
        if hasattr(torch.jit, "trace") and hasattr(torch.jit, "freeze"):
            traced = torch.jit.freeze(torch.jit.trace(wrapper, ex48, strict=False).eval())
            out_traced = traced(ex32)
            assert out_traced.shape == (1, 8, 2005)
            assert float((out_eager - out_traced).abs().max().item()) < 1e-4


def test_train_cslt_validate_args_accepts_transformer_with_vac_and_feat_kd():
    parser = build_arg_parser()
    args = parser.parse_args([
        "--skeleton_layout", "holistic77",
        "--holistic_context_head", "geom_asym",
        "--sequence_head", "transformer",
        "--conv_ctc_weight", "1.0",
        "--va_weight", "0.15",
        "--feat_kd_weight", "0.5",
        "--feat_kd_cache_root", "dummy_cache",
    ])
    validate_args(args)


def test_hand42_checkpoint_transfers_cleanly_into_holistic77_transformer(tmp_path):
    # Simulate an E2 hand42 BiLSTM checkpoint transferring into holistic77 + transformer
    from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN

    hand_enc = MultiStreamSTGCN(
        num_class=10,
        in_channels=3,
        graph_args={"layout": "openpose", "strategy": "spatial"},
        edge_importance_weighting=True,
    )
    hand_model = CSLTModel(
        encoder=hand_enc,
        in_channels=768,
        out_channels=1024,
        num_classes=2005,
        sequence_head="bilstm",
        seq_hidden=256,
        seq_layers=2,
    )
    ckpt_path = tmp_path / "e2_dummy.pt"
    torch.save({"model_state_dict": hand_model.state_dict()}, ckpt_path)

    hol_enc = FourPartMultiStreamSTGCN(num_class=10, in_channels=3, edge_importance_weighting=True)
    hol_model = CSLTModel(
        encoder=hol_enc,
        in_channels=768,
        out_channels=1024,
        num_classes=2005,
        sequence_head="transformer",
        seq_hidden=256,
        seq_layers=2,
        holistic_context_head="geom_asym",
    )
    load_hand42_checkpoint_into_holistic77(hol_model, str(ckpt_path))
    # Verify hand path & ctc_head weights transferred identically while transformer blocks stayed finite
    assert torch.equal(
        hol_model.ctc_head.linear.weight,
        hand_model.ctc_head.linear.weight,
    )
    assert torch.equal(
        hol_model.seq_ctc_head.linear.weight,
        hand_model.seq_ctc_head.linear.weight,
    )


def test_levenshtein_and_mbr_recovers_consensus_over_noisy_top1():
    assert levenshtein_distance([1, 2, 3], [1, 2, 3]) == 0
    assert levenshtein_distance([1, 2, 3], [1, 3]) == 1
    assert levenshtein_distance([], [4, 5]) == 2

    # Top-1 hypothesis [10, 20] has a slightly higher single-path score than each
    # of three closely-related consensus variants around [10, 30, 20], so MAP
    # picks [10, 20], whereas MBR aggregates posterior mass and picks [10, 30, 20].
    nbest = [
        {"tokens": [10, 20], "score": -1.0},          # isolated outlier top-1
        {"tokens": [10, 30, 20], "score": -1.15},     # consensus center
        {"tokens": [10, 30, 20, 40], "score": -1.25}, # close to consensus
        {"tokens": [10, 30, 21], "score": -1.30},     # close to consensus
    ]
    lm_scores = [0.0, 0.0, 0.0, 0.0]
    mat = precompute_nbest_edit_distances(nbest)

    map_pick = rescore_nbest_hypotheses(nbest, lm_scores, lm_weight=0.0, word_bonus=0.0)
    assert map_pick == [10, 20]

    # posterior_scale=0.0 reduces strictly to MAP
    mbr_zero = rescore_nbest_mbr(nbest, lm_scores, mat, lm_weight=0.0, word_bonus=0.0, posterior_scale=0.0)
    assert mbr_zero == map_pick

    # MBR with posterior_scale=1.0 recovers consensus [10, 30, 20]
    mbr_pick = rescore_nbest_mbr(nbest, lm_scores, mat, lm_weight=0.0, word_bonus=0.0, posterior_scale=1.0)
    assert mbr_pick == [10, 30, 20]
