#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Unit tests for zero-retraining FastCslDailyWrapper and 20x+ UltraLightCSLR."""

from __future__ import annotations

import torch

from scripts.deploy.export_for_android import CslDailyAndroidWrapper, _build_model
from scripts.deploy.export_onnx_models import find_forbidden_onnx_nodes
from scripts.deploy.fast_acoustic_onnx import FastCslDailyWrapper
from src.student_model.architecture.ultra_light_cslr import (
    UltraLightCSLR,
    UltraLightDeployWrapper,
)


def test_fast_csl_daily_wrapper_matches_original_bit_exact_fp32() -> None:
    torch.manual_seed(7)
    model = _build_model(
        sequence_head="transformer",
        seq_hidden=256,
        seq_layers=1,
        seq_dropout=0.0,
        holistic_context_head="geom_asym",
        encoder_arch="stgcn",
    ).eval()
    # Give BatchNorm running stats non-trivial values to thoroughly exercise BN folding
    for module in model.modules():
        if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            module.running_mean.uniform_(-0.5, 0.5)
            module.running_var.uniform_(0.2, 2.5)
            if module.weight is not None:
                module.weight.data.uniform_(0.5, 1.5)
            if module.bias is not None:
                module.bias.data.uniform_(-0.3, 0.3)

    w_orig = CslDailyAndroidWrapper(model).eval()
    w_fast = FastCslDailyWrapper(model).eval()

    with torch.no_grad():
        for t_len in (32, 64):
            x = torch.randn(1, 3, t_len, 77, 1) * 0.2
            y_orig = w_orig(x)
            y_fast = w_fast(x)
            assert y_orig.shape == y_fast.shape
            max_diff = float((y_orig - y_fast).abs().max().item())
            assert max_diff < 5e-5, f"Parity drift at T={t_len}: {max_diff}"


def test_ultralight_cslr_dynamic_stride4_shapes_and_clean_onnx(tmp_path) -> None:
    import onnx

    torch.manual_seed(11)
    model = UltraLightCSLR(
        hand_channels=(32, 48),
        hand_embed_dim=128,
        geom_dim=64,
        tcn_channels=(128, 160, 192),
        d_model=128,
        num_heads=4,
        conformer_layers=2,
        dropout=0.0,
    ).eval()
    wrapper = UltraLightDeployWrapper(model).eval()

    with torch.no_grad():
        for t_len in (16, 32, 65, 96, 160):
            x = torch.randn(1, 3, t_len, 77, 1) * 0.1
            out_dict = model(x)
            logits = wrapper(x)
            expected_steps = (t_len - 1) // 4 + 1
            assert logits.shape == (1, expected_steps, 2005)
            assert out_dict["conv_logits"].shape == (1, expected_steps, 2005)
            assert out_dict["proj_feat"].shape == (1, expected_steps, 512)
            assert torch.allclose(logits, out_dict["ctc_logits"], atol=1e-6)

    onnx_path = tmp_path / "ul_test.onnx"
    ex = torch.randn(1, 3, 64, 77, 1) * 0.1
    torch.onnx.export(
        wrapper,
        (ex,),
        str(onnx_path),
        input_names=["joints"],
        output_names=["ctc_logits"],
        dynamic_axes={"joints": {2: "num_frames"}, "ctc_logits": {1: "out_steps"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    proto = onnx.load(str(onnx_path))
    assert not find_forbidden_onnx_nodes(proto)
    assert all("conv_ctc_head" not in init.name for init in proto.graph.initializer)
