import math
from argparse import Namespace

import pytest
import torch
import torch.nn as nn

from src.student_model.architecture.cslt_model import (
    CSLTModel,
    SequenceContextHead,
)
from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.ema import ModelEMA
from src.student_model.evaluate_cslt import (
    FrameLogitEnsemble,
    evaluate_model,
    resolve_sequence_head_config,
)
from src.student_model.train_cslt import (
    build_optimizer,
    load_model_checkpoint,
    make_cosine_warmup_lambda,
    validate_args,
)


def _tiny_encoder(dropout=0.0):
    return MultiStreamSTGCN(
        num_class=5,
        in_channels=3,
        graph_args={"layout": "openpose", "strategy": "spatial"},
        edge_importance_weighting=True,
        channel_cfg=[4, 4, 4, 4, 8, 8, 8, 16, 16, 16],
        dropout=dropout,
    )


def _tiny_model(sequence_head="none", seq_hidden=16, seq_layers=2, seq_dropout=0.2, dropout=0.0):
    encoder = _tiny_encoder(dropout=dropout)
    return CSLTModel(
        encoder=encoder,
        in_channels=48,
        out_channels=32,
        num_classes=11,
        sequence_head=sequence_head,
        seq_hidden=seq_hidden,
        seq_layers=seq_layers,
        seq_dropout=seq_dropout,
    )


def test_sequence_context_head_padding_invariance_cpu():
    torch.manual_seed(7)
    head = SequenceContextHead(in_channels=32, hidden=16, num_layers=2, dropout=0.2).eval()
    short_len, long_len = 9, 21
    short_x = torch.randn(1, short_len, 32)
    long_x = torch.randn(1, long_len, 32)

    # Put large adversarial garbage into the padded tail of sample 0 so any leak
    # through the reverse LSTM direction would cause a huge error.
    batched_x = torch.zeros(2, long_len, 32)
    batched_x[0, :short_len] = short_x[0]
    batched_x[0, short_len:] = 1e3
    batched_x[1] = long_x[0]
    lengths = torch.tensor([short_len, long_len])

    with torch.no_grad():
        solo_short = head(short_x, lengths=None)
        solo_long = head(long_x, lengths=None)
        batched = head(batched_x, lengths=lengths)

    assert (batched[0, :short_len] - solo_short[0]).abs().max().item() < 1e-5
    assert (batched[1, :long_len] - solo_long[0]).abs().max().item() < 1e-5
    assert torch.count_nonzero(batched[0, short_len:]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sequence_context_head_padding_invariance_and_amp_backward_cuda():
    torch.manual_seed(11)
    device = torch.device("cuda")
    head = SequenceContextHead(in_channels=32, hidden=16, num_layers=2, dropout=0.2).to(device)
    head.eval()
    short_len, long_len = 7, 17
    short_x = torch.randn(1, short_len, 32, device=device)
    batched_x = torch.randn(2, long_len, 32, device=device)
    batched_x[0, :short_len] = short_x[0]
    batched_x[0, short_len:] = 500.0
    lengths = torch.tensor([short_len, long_len], device=device)

    with torch.no_grad():
        solo = head(short_x, lengths=None)
        packed = head(batched_x, lengths=lengths)
    assert (packed[0, :short_len] - solo[0]).abs().max().item() < 1e-4

    # Verify AMP forward + backward with pack_padded_sequence succeeds with finite grads.
    head.train()
    batched_x.requires_grad_(True)
    with torch.cuda.amp.autocast(enabled=True):
        out = head(batched_x, lengths=lengths)
        loss = out[:, :short_len].pow(2).mean()
    loss.backward()
    assert batched_x.grad is not None and torch.isfinite(batched_x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())


def test_cslt_model_none_matches_legacy_and_bilstm_exposes_conv_and_seq_logits():
    torch.manual_seed(0)
    legacy = _tiny_model(sequence_head="none").eval()
    assert legacy.sequence_head is None
    assert legacy.seq_ctc_head is None
    assert not any(k.startswith(("sequence_head.", "seq_ctc_head.")) for k in legacy.state_dict())

    x = torch.randn(2, 3, 16, 21, 2)
    out_legacy = legacy(x, x, x, output_lengths=torch.tensor([4, 3]))
    out_legacy_nolens = legacy(x, x, x)
    assert "conv_logits" not in out_legacy
    assert torch.equal(out_legacy["ctc_logits"], out_legacy_nolens["ctc_logits"])

    bilstm = _tiny_model(sequence_head="bilstm", seq_hidden=16, seq_layers=2).eval()
    out_bilstm = bilstm(x, x, x, output_lengths=torch.tensor([4, 3]))
    assert out_bilstm["conv_logits"].shape == (2, 4, 11)
    assert out_bilstm["ctc_logits"].shape == (2, 4, 11)
    assert out_bilstm["seq_feat"].shape == (2, 4, 32)
    trainable = {id(p) for p in bilstm.get_trainable_params()}
    assert all(id(p) in trainable for p in bilstm.sequence_head.parameters())
    assert all(id(p) in trainable for p in bilstm.seq_ctc_head.parameters())


def test_load_legacy_checkpoint_into_bilstm_allows_only_seq_head_missing(tmp_path):
    torch.manual_seed(3)
    legacy = _tiny_model(sequence_head="none")
    ckpt_path = tmp_path / "legacy.pt"
    torch.save({"model_state_dict": legacy.state_dict()}, ckpt_path)

    bilstm = _tiny_model(sequence_head="bilstm", seq_hidden=16, seq_layers=2)
    load_model_checkpoint(bilstm, ckpt_path)

    # Every backbone/adapter/conv_head tensor matches legacy bitwise.
    for key, tensor in legacy.state_dict().items():
        assert torch.equal(bilstm.state_dict()[key], tensor)

    # Unexpected keys must still fail loudly.
    bad_state = dict(legacy.state_dict())
    bad_state["unexpected.weight"] = torch.zeros(1)
    bad_path = tmp_path / "bad_unexpected.pt"
    torch.save({"model_state_dict": bad_state}, bad_path)
    with pytest.raises(RuntimeError, match="Unexpected keys"):
        load_model_checkpoint(bilstm, bad_path)

    # Missing encoder/adapter keys must still fail loudly.
    missing_enc = {k: v for k, v in legacy.state_dict().items() if k != "ctc_head.linear.bias"}
    missing_path = tmp_path / "bad_missing.pt"
    torch.save({"model_state_dict": missing_enc}, missing_path)
    with pytest.raises(RuntimeError, match="Missing non-sequence-head"):
        load_model_checkpoint(bilstm, missing_path)

    # Complete bilstm checkpoint loads strictly.
    full_path = tmp_path / "full_bilstm.pt"
    torch.save({"model_state_dict": bilstm.state_dict()}, full_path)
    bilstm2 = _tiny_model(sequence_head="bilstm", seq_hidden=16, seq_layers=2)
    load_model_checkpoint(bilstm2, full_path)
    for key, tensor in bilstm.state_dict().items():
        assert torch.equal(bilstm2.state_dict()[key], tensor)


def test_resolve_sequence_head_config_infers_bilstm_and_legacy():
    legacy = _tiny_model(sequence_head="none")
    cfg_legacy = resolve_sequence_head_config("auto", checkpoint_state=legacy.state_dict())
    assert cfg_legacy["type"] == "none"

    bilstm = _tiny_model(sequence_head="bilstm", seq_hidden=24, seq_layers=2)
    cfg_bilstm = resolve_sequence_head_config("auto", checkpoint_state=bilstm.state_dict())
    assert cfg_bilstm["type"] == "bilstm"
    assert cfg_bilstm["hidden"] == 24
    assert cfg_bilstm["layers"] == 2


def test_bilstm_torchscript_trace_matches_eager_variable_lengths():
    torch.manual_seed(5)
    model = _tiny_model(sequence_head="bilstm", seq_hidden=16, seq_layers=2).eval()

    class _ExportWrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(x, x, x)["ctc_logits"]

    wrapper = _ExportWrapper(model).eval()
    ex1 = torch.randn(1, 3, 24, 21, 2)
    ex2 = torch.randn(1, 3, 40, 21, 2)
    with torch.inference_mode():
        traced = torch.jit.trace(wrapper, ex1, strict=False)
        traced = torch.jit.freeze(traced.eval())
        for sample in (ex1, ex2):
            eager = wrapper(sample)
            scripted = traced(sample)
            assert (eager - scripted).abs().max().item() < 1e-4


def test_model_ema_updates_params_copies_buffers_and_roundtrips():
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4))
    ema = ModelEMA(model, decay=0.9, warmup=False)

    # Shadow starts identical, eval mode, frozen.
    assert not ema.module.training
    assert all(not p.requires_grad for p in ema.module.parameters())
    assert torch.equal(ema.module[0].weight, model[0].weight)

    w0 = model[0].weight.detach().clone()
    with torch.no_grad():
        model[0].weight.add_(2.0)
    # Run forward in train mode to mutate BN buffers.
    model.train()
    _ = model(torch.ones(3, 4) * 5.0)
    ema.update(model)

    expected_w = 0.9 * w0 + 0.1 * model[0].weight.detach()
    torch.testing.assert_close(ema.module[0].weight, expected_w)
    assert torch.equal(ema.module[1].running_mean, model[1].running_mean)
    assert torch.equal(ema.module[1].num_batches_tracked, model[1].num_batches_tracked)
    assert ema.num_updates == 1

    # State dict round-trip.
    saved = ema.state_dict()
    ema2 = ModelEMA(nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4)), decay=0.5, warmup=True)
    ema2.load_state_dict(saved)
    assert ema2.num_updates == 1
    assert ema2.decay == pytest.approx(0.9)
    assert torch.equal(ema2.module[0].weight, ema.module[0].weight)


def test_cosine_warmup_lambda_schedule():
    fn = make_cosine_warmup_lambda(epochs=20, warmup_epochs=2, min_lr_ratio=0.01)
    assert fn(0) == pytest.approx(0.5)
    assert fn(1) == pytest.approx(1.0)
    assert fn(19) == pytest.approx(0.01)
    # Monotonically decreasing after warmup.
    vals = [fn(e) for e in range(1, 20)]
    assert all(vals[i] >= vals[i + 1] - 1e-12 for i in range(len(vals) - 1))


def test_build_optimizer_three_way_lr_groups():
    model = _tiny_model(sequence_head="bilstm", seq_hidden=16, seq_layers=2)
    opt = build_optimizer(
        model,
        optimizer_name="adamw",
        lr=1e-3,
        encoder_lr_scale=0.1,
        weight_decay=1e-2,
        adapter_lr_scale=0.3,
        sequence_head_lr_scale=1.0,
    )
    by_name = {g["name"]: g for g in opt.param_groups}
    assert set(by_name) == {"encoder", "adapter_head", "sequence_head"}
    assert by_name["encoder"]["lr"] == pytest.approx(1e-4)
    assert by_name["adapter_head"]["lr"] == pytest.approx(3e-4)
    assert by_name["sequence_head"]["lr"] == pytest.approx(1e-3)
    total_params = sum(len(g["params"]) for g in opt.param_groups)
    assert total_params == len(list(model.parameters()))


def test_validate_args_rejects_invalid_vac_warmup_ema():
    base = dict(
        kd_weight=0.0, fused_kd_weight=None, hand_kd_weight=0.0,
        kd_final_weight=None, hand_kd_final_weight=None,
        kd_temperature=2.0, kd_window_radius=2, kd_blank_frame_weight=0.1,
        kd_gloss_min_confidence=0.1, teacher_cache_root=None,
        fused_teacher_cache_root=None, hand_teacher_cache_root=None,
        ce_weight=0.0, accumulation_steps=8, batch_size=2, epochs=20,
        lr=1e-3, encoder_lr_scale=0.1, weight_decay=1e-2,
        eval_interval=1, eval_batch_size=8, eval_beam_width=10,
        eval_beam_token_top_k=12, eval_ctc_temperature=1.0, eval_ctc_blank_bias=0.0,
        lr_scheduler="cosine", early_stopping_patience=0, skeleton_layout="hand42",
        holistic_parts="all", evaluate_part_ablations=False,
        hand42_skeleton_dir=None, load_hand42_model_checkpoint=None,
        anchor_freeze_epochs=0, anchor_lr_scale=1.0,
        temporal_adapter_dropout=0.1, temporal_adapter_bottleneck=256,
        sequence_head="none", conv_ctc_weight=0.0, va_weight=0.0, va_temperature=8.0,
        warmup_epochs=2, ema_decay=0.999, encoder_dropout=0.1,
    )
    validate_args(Namespace(**base))

    with pytest.raises(ValueError, match="sequence_head bilstm"):
        validate_args(Namespace(**{**base, "conv_ctc_weight": 1.0}))
    with pytest.raises(ValueError, match="sequence_head bilstm"):
        validate_args(Namespace(**{**base, "va_weight": 0.5}))
    with pytest.raises(ValueError, match="cosine"):
        validate_args(Namespace(**{**base, "lr_scheduler": "plateau", "warmup_epochs": 2}))
    with pytest.raises(ValueError, match="ema_decay"):
        validate_args(Namespace(**{**base, "ema_decay": 1.0}))
    with pytest.raises(ValueError, match="encoder_dropout"):
        validate_args(Namespace(**{**base, "encoder_dropout": 1.0}))


def test_evaluate_model_passes_output_lengths_to_supported_model():
    seen_lengths = []

    class LengthAwareModel(nn.Module):
        supports_output_lengths = True

        def forward(self, joints, bones, motion, output_lengths=None):
            seen_lengths.append(output_lengths.tolist() if output_lengths is not None else None)
            B, _, T, _, _ = joints.shape
            T_out = (T - 1) // 4 + 1
            logits = torch.full((B, T_out, 2005), -10.0)
            logits[:, :, 2004] = 10.0
            logits[:, 0, 4] = 20.0
            return {"ctc_logits": logits}

    batch = {
        "joints": torch.zeros(2, 3, 16, 42, 1),
        "bones": torch.zeros(2, 3, 16, 42, 1),
        "motion": torch.zeros(2, 3, 16, 42, 1),
        "input_lengths": torch.tensor([16, 9]),
        "gloss_ids": torch.tensor([[4], [4]]),
        "gloss_lengths": torch.tensor([1, 1]),
    }
    metrics = evaluate_model(
        LengthAwareModel(),
        [batch],
        torch.device("cpu"),
        {4: "你好"},
        show_progress=False,
        decoder="greedy",
    )
    assert metrics["wer"] == 0.0
    assert seen_lengths == [[4, 3]]
