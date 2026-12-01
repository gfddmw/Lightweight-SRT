from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.transformers import float16 as ort_float16
import pytest
import torch

from scripts.deploy.csl_daily_contract import CONTRACT
from scripts.deploy.export_for_android import (
    CslDailyAndroidWrapper,
    _build_model,
    _detect_sequence_head_config,
)
from scripts.deploy.export_onnx_models import _prune_unused_initializers
from src.student_model.architecture.aux_gloss_decoder import (
    BiDirectionalGlossAttentionDecoder,
)
from src.student_model.architecture.cslt_model import (
    CSLTModel,
    ConformerV2Block,
    GatedHolisticContextHead,
    TransformerV2SequenceContextHead,
)
from src.student_model.architecture.four_part_stgcn import FourPartMultiStreamSTGCN
from src.student_model.evaluate_cslt import (
    resolve_holistic_context_head_config,
    resolve_sequence_head_config,
)


def _fp16_op_block_list() -> list[str]:
    return [
        "LayerNormalization",
        "GroupNormalization",
        "InstanceNormalization",
        "BatchNormalization",
        "ReduceMean",
        "Pow",
        "Sqrt",
        "Softmax",
        "Tanh",
        "Range",
        "Where",
        "Cast",
        "ConstantOfShape",
        "Reshape",
        "Shape",
        "Slice",
        "Resize",
    ]


def test_conformer_v2_padding_invariance_and_shape():
    torch.set_num_threads(1)
    torch.manual_seed(42)

    head = TransformerV2SequenceContextHead(
        in_channels=128,
        hidden=64,
        num_layers=2,
        dropout=0.0,
        max_rel_pos=16,
    ).eval()
    assert head.out_dim == 128
    assert isinstance(head.blocks[0], ConformerV2Block)

    # Give non-zero relative positional biases to verify rel-pos invariance too
    with torch.no_grad():
        for blk in head.blocks:
            blk.rel_pos_emb.weight.normal_(mean=0.0, std=0.25)

    x_short = torch.randn(1, 20, 128)
    x_padded = torch.cat([x_short, torch.randn(1, 12, 128) * 50.0], dim=1)
    with torch.no_grad():
        y_short = head(x_short, lengths=torch.tensor([20]))
        y_padded_full = head(x_padded, lengths=torch.tensor([20]))
        y_padded = y_padded_full[:, :20]

    assert y_short.shape == (1, 20, 128)
    assert y_padded_full.shape == (1, 32, 128)
    assert torch.allclose(y_short, y_padded, atol=1e-5)
    assert torch.all(y_padded_full[:, 20:] == 0.0)


def test_gated_holistic_context_step0_identity_and_gradients():
    torch.set_num_threads(1)
    torch.manual_seed(7)

    enc_none = FourPartMultiStreamSTGCN(
        num_class=10,
        in_channels=3,
        edge_importance_weighting=True,
    )
    model_none = CSLTModel(
        encoder=enc_none,
        in_channels=768,
        out_channels=1024,
        num_classes=64,
        sequence_head="none",
        holistic_context_head="none",
    ).eval()

    enc_gated = FourPartMultiStreamSTGCN(
        num_class=10,
        in_channels=3,
        edge_importance_weighting=True,
    )
    model_gated = CSLTModel(
        encoder=enc_gated,
        in_channels=768,
        out_channels=1024,
        num_classes=64,
        sequence_head="none",
        holistic_context_head="geom_asym_gated",
        holistic_context_dropout=0.0,
    ).eval()
    assert isinstance(model_gated.holistic_context_head, GatedHolisticContextHead)

    # Copy all shared weights so Step-0 comparison is exact
    missing, unexpected = model_gated.load_state_dict(model_none.state_dict(), strict=False)
    assert unexpected == []
    assert all(k.startswith("holistic_context_head.") for k in missing)

    joints = torch.randn(2, 3, 24, 77, 1) * 0.2
    bones = torch.randn(2, 3, 24, 77, 1) * 0.2
    motion = torch.randn(2, 3, 24, 77, 1) * 0.1

    with torch.no_grad():
        out_none = model_none(joints, bones, motion)
        out_gated = model_gated(joints, bones, motion)

    assert torch.equal(out_gated["adapted_feat"], out_none["adapted_feat"])
    assert torch.equal(out_gated["ctc_logits"], out_none["ctc_logits"])

    # Verify non-zero finite gradients flow into gate_proj.weight and out_proj.weight at Step 0
    model_gated.train()
    out_train = model_gated(joints, bones, motion)
    loss = (out_train["adapted_feat"] ** 2).mean()
    loss.backward()

    gate_grad = model_gated.holistic_context_head.gate_proj.weight.grad
    out_grad = model_gated.holistic_context_head.out_proj.weight.grad
    assert gate_grad is not None and torch.isfinite(gate_grad).all().item()
    assert out_grad is not None and torch.isfinite(out_grad).all().item()
    assert gate_grad.abs().max().item() > 0.0
    assert out_grad.abs().max().item() > 0.0


def test_auto_resolvers_distinguish_conformer_v2_and_geom_asym_gated():
    torch.set_num_threads(1)

    model_v2 = _build_model(
        sequence_head="conformer_v2",
        seq_hidden=256,
        seq_layers=3,
        holistic_context_head="geom_asym_gated",
    )
    state_v2 = model_v2.state_dict()

    seq_cfg_v2 = resolve_sequence_head_config(requested_type="auto", checkpoint_state=state_v2)
    ctx_cfg_v2 = resolve_holistic_context_head_config(requested_type="auto", checkpoint_state=state_v2)
    android_cfg_v2 = _detect_sequence_head_config(state_v2)

    assert seq_cfg_v2["type"] == "conformer_v2"
    assert seq_cfg_v2["hidden"] == 256
    assert seq_cfg_v2["layers"] == 3
    assert ctx_cfg_v2["type"] == "geom_asym_gated"
    assert android_cfg_v2["sequence_head"] == "conformer_v2"
    assert android_cfg_v2["seq_hidden"] == 256
    assert android_cfg_v2["seq_layers"] == 3
    assert android_cfg_v2["holistic_context_head"] == "geom_asym_gated"

    # Legacy transformer + geom_asym must remain accurately detected
    model_v1 = _build_model(
        sequence_head="transformer",
        seq_hidden=256,
        seq_layers=2,
        holistic_context_head="geom_asym",
    )
    state_v1 = model_v1.state_dict()

    seq_cfg_v1 = resolve_sequence_head_config(requested_type="auto", checkpoint_state=state_v1)
    ctx_cfg_v1 = resolve_holistic_context_head_config(requested_type="auto", checkpoint_state=state_v1)
    android_cfg_v1 = _detect_sequence_head_config(state_v1)

    assert seq_cfg_v1["type"] == "transformer"
    assert seq_cfg_v1["hidden"] == 256
    assert seq_cfg_v1["layers"] == 2
    assert ctx_cfg_v1["type"] == "geom_asym"
    assert android_cfg_v1["sequence_head"] == "transformer"
    assert android_cfg_v1["seq_hidden"] == 256
    assert android_cfg_v1["seq_layers"] == 2
    assert android_cfg_v1["holistic_context_head"] == "geom_asym"

    # Rebuild from detected config and strict-load state_dict
    rebuilt_v2 = _build_model(**android_cfg_v2)
    rebuilt_v2.load_state_dict(state_v2, strict=True)


def test_conformer_v2_gated_onnx_opset17_fp16_dynamic_export_and_size_budget(tmp_path: Path):
    torch.set_num_threads(1)
    torch.manual_seed(123)

    model = _build_model(
        sequence_head="conformer_v2",
        seq_hidden=256,
        seq_layers=3,
        seq_dropout=0.0,
        holistic_context_head="geom_asym_gated",
    ).eval()
    # Non-zero relative positional bias & gate weights so ONNX graph exercises them actively
    with torch.no_grad():
        for blk in model.sequence_head.blocks:
            blk.rel_pos_emb.weight.normal_(mean=0.0, std=0.05)
        model.holistic_context_head.gate_proj.weight.normal_(mean=0.0, std=0.02)
        model.holistic_context_head.out_proj.weight.normal_(mean=0.0, std=0.02)

    wrapper = CslDailyAndroidWrapper(model).eval()
    example = torch.randn(1, 3, 96, CONTRACT.point_count, 1, dtype=torch.float32) * 0.1

    fp32_path = tmp_path / "conformer_v2_gated_fp32.onnx"
    fp16_path = tmp_path / "conformer_v2_gated_fp16.onnx"

    torch.onnx.export(
        wrapper,
        (example,),
        str(fp32_path),
        input_names=["joints"],
        output_names=["ctc_logits"],
        dynamic_axes={
            "joints": {2: "num_frames"},
            "ctc_logits": {1: "out_steps"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    m_fp32 = _prune_unused_initializers(onnx.load(str(fp32_path)))
    onnx.save(m_fp32, str(fp32_path))

    m_fp16 = ort_float16.convert_float_to_float16(
        m_fp32,
        keep_io_types=True,
        op_block_list=_fp16_op_block_list(),
    )
    m_fp16 = _prune_unused_initializers(m_fp16)
    onnx.save(m_fp16, str(fp16_path))

    fp16_mib = fp16_path.stat().st_size / (1024 * 1024)
    assert fp16_mib < 49.5, f"FP16 ONNX size {fp16_mib:.2f} MiB exceeds 49.5 MiB budget"

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_fp32 = ort.InferenceSession(str(fp32_path), sess_opts, providers=["CPUExecutionProvider"])
    sess_fp16 = ort.InferenceSession(str(fp16_path), sess_opts, providers=["CPUExecutionProvider"])

    for t_len in [16, 64, 96, 208]:
        x = np.random.RandomState(t_len).randn(1, 3, t_len, 77, 1).astype(np.float32) * 0.1
        with torch.no_grad():
            y_eager = wrapper(torch.from_numpy(x)).numpy()
        y_fp32 = sess_fp32.run(None, {"joints": x})[0]
        y_fp16 = sess_fp16.run(None, {"joints": x})[0]

        assert y_fp32.shape == y_eager.shape
        assert y_fp16.shape == y_eager.shape
        assert np.isfinite(y_fp32).all()
        assert np.isfinite(y_fp16).all()
        assert np.max(np.abs(y_fp32 - y_eager)) < 1e-4
        assert np.max(np.abs(y_fp16 - y_eager)) < 5e-2


def test_bidirectional_aux_decoder_loss_grad_padding_invariance_and_empty_batch():
    torch.set_num_threads(1)
    torch.manual_seed(99)

    dec = BiDirectionalGlossAttentionDecoder(
        d_model=128,
        vocab_size=2005,
        nhead=4,
        num_layers=2,
        dim_feedforward=256,
        dropout=0.0,
        max_len=64,
        label_smoothing=0.1,
        r2l_weight=0.3,
        blank_id=2004,
    ).eval()

    assert dec.lm_head.weight is dec.token_emb.weight
    assert dec.pad_id == 0
    assert dec.bos_id == 2005
    assert dec.eos_id == 2006
    assert dec.total_vocab == 2007

    mem_clean = torch.randn(2, 18, 128, requires_grad=True)
    mem_lens = torch.tensor([18, 14])
    gloss_ids = torch.tensor([[5, 12, 33, 0], [8, 19, 0, 0]])
    gloss_lens = torch.tensor([3, 2])

    loss_clean = dec.compute_loss(mem_clean, mem_lens, gloss_ids, gloss_lens)
    loss_clean.backward()

    assert torch.isfinite(loss_clean).item()
    assert loss_clean.item() > 0.0
    assert mem_clean.grad is not None and torch.isfinite(mem_clean.grad).all().item()
    # Non-zero gradients on valid frames
    assert mem_clean.grad[0, :18].abs().max().item() > 0.0
    assert mem_clean.grad[1, :14].abs().max().item() > 0.0
    # Strict zero gradients on padded tail frames of sample 1
    assert torch.all(mem_clean.grad[1, 14:] == 0.0)
    assert dec.last_diagnostics["total_target_tokens"] == 7  # (3+1) + (2+1)

    # Corrupt padded tail frames with huge noise -> identical loss & valid gradients
    mem_noisy_data = mem_clean.detach().clone()
    mem_noisy_data[1, 14:] = torch.randn(4, 128) * 100.0
    mem_noisy = mem_noisy_data.requires_grad_(True)

    dec.zero_grad(set_to_none=True)
    loss_noisy = dec.compute_loss(mem_noisy, mem_lens, gloss_ids, gloss_lens)
    loss_noisy.backward()

    assert torch.allclose(loss_clean.detach(), loss_noisy.detach(), atol=1e-6)
    assert torch.allclose(mem_clean.grad[1, :14], mem_noisy.grad[1, :14], atol=1e-6)
    assert torch.all(mem_noisy.grad[1, 14:] == 0.0)

    # Empty gloss_lengths == 0 safety (returns 0 connected to graph)
    mem_empty = torch.randn(2, 10, 128, requires_grad=True)
    zero_loss = dec.compute_loss(
        mem_empty,
        torch.tensor([10, 8]),
        torch.zeros((2, 4), dtype=torch.long),
        torch.tensor([0, 0]),
    )
    assert zero_loss.item() == 0.0
    assert zero_loss.requires_grad
    zero_loss.backward()
    assert mem_empty.grad is not None and torch.all(mem_empty.grad == 0.0)
    assert dec.last_diagnostics["total_target_tokens"] == 0
