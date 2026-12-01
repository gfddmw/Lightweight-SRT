"""Tests for smoothed inverse-frequency LocalGloss, KD-safe smooth concat augment, and MultiTaskLoss/train_cslt wiring."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from src.common.datasets.cslt_dataset import cslt_collate_fn
from src.common.skeleton_layouts import parent_array_for_layout
from src.common.transforms.cslt_augment import rebuild_bones_and_motion
from src.common.transforms.cslt_concat_augment import (
    ConcatAugmentDataset,
    concat_skeleton_pair_smooth,
)
from src.student_model import train_cslt
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.four_part_stgcn import FourPartMultiStreamSTGCN
from src.student_model.architecture.local_gloss_classification import (
    LocalGlossClassification,
    build_smoothed_inverse_freq_weights,
)
from src.student_model.architecture.logit_loss import MultiTaskLoss
from src.student_model.tools.trajectory_soup import verify_same_trajectory


def test_smoothed_inverse_freq_weights_boosts_rare_and_clips_extremes():
    counts = {4: 1000, 5: 25, 6: 1}
    w = build_smoothed_inverse_freq_weights(
        counts, num_classes=10, blank_id=9, power=0.35, min_w=0.5, max_w=3.0
    )
    assert w.shape == (10,)
    assert w.dtype == torch.float32
    assert w[5] > w[4] * 1.8
    assert w[6] <= 3.0 + 1e-6
    assert w[4] >= 0.5 - 1e-6
    assert w[9] == 0.0
    assert w[0] == 0.0
    # Median is 25 -> w[5] == 1.0, w[4] == clip((25/1000)^0.35, 0.5, 3.0) == 0.5, w[6] == clip((25/1)^0.35, 0.5, 3.0) == 3.0
    torch.testing.assert_close(w[4], torch.tensor(0.5))
    torch.testing.assert_close(w[5], torch.tensor(1.0))
    torch.testing.assert_close(w[6], torch.tensor(3.0))

    # Default LocalGlossClassification has no class_weights key in state_dict
    unweighted = LocalGlossClassification(in_channels=4, num_classes=10, blank=9, min_confidence=0.0)
    assert "class_weights" not in unweighted.state_dict()

    # Weighted LocalGlossClassification registers buffer and computes exact FP32 weighted CE
    weighted = LocalGlossClassification(
        in_channels=4, num_classes=10, blank=9, min_confidence=0.0, class_weights=w
    )
    assert "class_weights" in weighted.state_dict()
    torch.testing.assert_close(weighted.class_weights, w)
    with torch.no_grad():
        for p_u, p_w in zip(unweighted.parameters(), weighted.parameters()):
            p_w.copy_(p_u)

    features = torch.randn(1, 4, 4, requires_grad=True)
    # Frame 0 -> token 4, frame 1 -> blank 9, frame 2 -> token 6, frame 3 -> blank 9
    logits = torch.full((1, 4, 10), -8.0)
    logits[0, 0, 4] = 8.0
    logits[0, 1, 9] = 8.0
    logits[0, 2, 6] = 8.0
    logits[0, 3, 9] = 8.0
    input_lengths = torch.tensor([16])
    gloss_ids = torch.tensor([[4, 6]])
    gloss_lengths = torch.tensor([2])

    loss_val = weighted(features, logits, input_lengths, gloss_ids, gloss_lengths)
    assert loss_val.dtype == torch.float32 and torch.isfinite(loss_val).item()

    # Manual verification
    norm, linear = weighted.classifier
    pooled = torch.stack([features[0, 0], features[0, 2]])
    normed = F.layer_norm(pooled, (4,), norm.weight.float(), norm.bias.float(), norm.eps)
    cls_logits = F.linear(normed, linear.weight.float(), linear.bias.float())
    expected = F.cross_entropy(cls_logits, torch.tensor([4, 6]), weight=w, reduction="sum") / 2.0
    torch.testing.assert_close(loss_val, expected, atol=1e-6, rtol=1e-5)

    loss_val.backward()
    assert features.grad is not None and torch.isfinite(features.grad).all().item()
    # Rare token 6 (weight 3.0) gets stronger gradient than frequent token 4 (weight 0.5) on identical features
    same_feat = torch.tensor([[[1.0, -0.5, 0.25, 0.75], [0.0, 0.0, 0.0, 0.0], [1.0, -0.5, 0.25, 0.75], [0.0, 0.0, 0.0, 0.0]]], requires_grad=True)
    weighted.zero_grad(set_to_none=True)
    l2 = weighted(same_feat, logits, input_lengths, gloss_ids, gloss_lengths)
    l2.backward()
    assert same_feat.grad[0, 2].norm() > same_feat.grad[0, 0].norm()


def test_concat_skeleton_pair_smooth_inserts_linear_bridge_and_merges_glosses():
    sk_a = torch.zeros((40, 77, 3), dtype=torch.float32)
    sk_b = torch.ones((36, 77, 3), dtype=torch.float32)
    merged_sk, merged_gloss = concat_skeleton_pair_smooth(
        sk_a, [10, 11], sk_b, [22, 23, 24], bridge_frames=4
    )
    assert merged_sk.shape == (80, 77, 3)
    assert merged_gloss == [10, 11, 22, 23, 24]
    # Bridge frames (40..43) must linearly interpolate strictly between 0 and 1
    assert torch.all((merged_sk[40:44] > 0.0) & (merged_sk[40:44] < 1.0))
    for k in range(4):
        expected_alpha = (k + 1) / 5.0
        torch.testing.assert_close(
            merged_sk[40 + k],
            torch.full((77, 3), expected_alpha, dtype=torch.float32),
        )

    # Also check NumPy array support
    np_merged, np_gloss = concat_skeleton_pair_smooth(
        sk_a.numpy(), [10], sk_b.numpy(), [22], bridge_frames=4
    )
    assert isinstance(np_merged, np.ndarray)
    assert np_merged.shape == (80, 77, 3)
    assert np_gloss == [10, 22]

    # Verify ConcatAugmentDataset recomputes exact holistic77 bones & motion and sets kd_valid/temporal_unscaled
    parents = tuple(int(p) for p in parent_array_for_layout("holistic77"))

    class DummyTrainDataset(torch.utils.data.Dataset):
        subset = "train"

        def __init__(self):
            self.items = []
            for idx, (t_len, g_ids, fill_val) in enumerate(
                [(32, [10, 11], 0.2), (28, [22, 23, 24], 0.8)]
            ):
                joints = torch.full((3, t_len, 77), fill_val, dtype=torch.float32)
                # Vary coordinates across vertices/time so bones & motion are non-trivial
                joints[0] += torch.linspace(0.0, 0.5, t_len).view(t_len, 1)
                joints[1] += torch.linspace(0.0, 0.3, 77).view(1, 77)
                bones, motion = rebuild_bones_and_motion(joints, parents)
                self.items.append(
                    {
                        "vid": f"s{idx}",
                        "joints": joints,
                        "bones": bones,
                        "motion": motion,
                        "input_length": t_len,
                        "teacher_feat": torch.ones((t_len // 4, 16), dtype=torch.float32),
                        "teacher_logits": torch.ones((t_len // 4, 10), dtype=torch.float32),
                        "hand_teacher_logits": torch.zeros((0, 10), dtype=torch.float32),
                        "teacher_num_classes": 10,
                        "teacher_length": t_len // 4,
                        "hand_teacher_length": 0,
                        "gloss_ids": torch.tensor(g_ids, dtype=torch.long),
                        "sentence_ids_word": torch.tensor([1, 2], dtype=torch.long),
                        "sentence_ids_char": torch.tensor([1, 2], dtype=torch.long),
                        "sequence_candidates": {
                            "hypotheses": [g_ids],
                            "teacher_log_probs": [-0.1],
                        },
                    }
                )

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            return {
                k: v.clone() if torch.is_tensor(v) else v
                for k, v in self.items[idx].items()
            }

    base = DummyTrainDataset()
    ds_concat = ConcatAugmentDataset(
        base,
        probability=1.0,
        bridge_frames=4,
        max_total_frames=320,
        max_total_glosses=32,
        skeleton_layout="holistic77",
    )
    ds_no_concat = ConcatAugmentDataset(
        base,
        probability=0.0,
        bridge_frames=4,
        max_total_frames=320,
        max_total_glosses=32,
        skeleton_layout="holistic77",
    )

    concat_item = ds_concat[0]
    plain_item = ds_no_concat[0]
    assert concat_item["kd_valid"] is False
    assert concat_item["temporal_unscaled"] is False
    assert concat_item["input_length"] == 32 + 4 + 28
    assert concat_item["joints"].shape == (3, 64, 77)
    assert concat_item["gloss_ids"].tolist() == [10, 11, 22, 23, 24]
    exp_bones, exp_motion = rebuild_bones_and_motion(concat_item["joints"], parents)
    torch.testing.assert_close(concat_item["bones"], exp_bones)
    torch.testing.assert_close(concat_item["motion"], exp_motion)

    assert plain_item["kd_valid"] is True
    assert plain_item["input_length"] == 32

    # Collate mixed batch (1 normal + 1 concatenated) and verify kd_valid tensor
    batch = cslt_collate_fn([plain_item, concat_item])
    assert batch["kd_valid"].dtype == torch.bool
    assert batch["kd_valid"].tolist() == [True, False]
    assert batch["temporal_unscaled"].tolist() == [True, False]

    # Backward compatibility: items without kd_valid collate to all True
    raw_batch = cslt_collate_fn([base[0], base[1]])
    assert raw_batch["kd_valid"].dtype == torch.bool
    assert raw_batch["kd_valid"].tolist() == [True, True]

    # Respects max_total_frames cap -> falls back to plain item with kd_valid=True
    ds_capped = ConcatAugmentDataset(
        base,
        probability=1.0,
        bridge_frames=4,
        max_total_frames=40,
        max_total_glosses=32,
        skeleton_layout="holistic77",
    )
    capped_item = ds_capped[0]
    assert capped_item["kd_valid"] is True
    assert capped_item["input_length"] == 32


def test_multitask_loss_kd_valid_mask_handles_partial_and_all_concat_batches():
    torch.manual_seed(17)
    num_classes = 12
    blank = 11
    feat_dim = 16
    enc_dim = 12
    loss_fn = MultiTaskLoss(
        ctc_weight=1.0,
        kd_weight=0.25,
        kd_type="ctc_sequence",
        ctc_normalization="token",
        ctc_blank=blank,
        student_num_classes=num_classes,
        teacher_blank=blank,
        conv_ctc_weight=0.5,
        va_weight=0.1,
        feat_kd_weight=0.4,
        student_feat_dim=feat_dim,
        teacher_feat_dim=24,
        hybrid_window_kd_weight=0.2,
        local_gloss_weight=0.08,
        local_gloss_min_confidence=0.0,
        local_gloss_in_channels=enc_dim,
        aux_aed_weight=0.2,
        aux_aed_d_model=feat_dim,
        aux_aed_layers=1,
        aux_aed_nhead=4,
        aux_aed_dropout=0.0,
    )

    s_logits = torch.randn(2, 8, num_classes, requires_grad=True)
    c_logits = torch.randn(2, 8, num_classes, requires_grad=True)
    s_feat = torch.randn(2, 8, feat_dim, requires_grad=True)
    enc_feat = torch.randn(2, 8, enc_dim, requires_grad=True)
    t_feat = torch.randn(2, 8, 24)
    t_logits = torch.randn(2, 8, num_classes)
    gloss_ids = torch.tensor([[4, 5, 0, 0], [6, 7, 8, 9]])
    gloss_lengths = torch.tensor([2, 4])
    student_lengths = torch.tensor([8, 8])
    teacher_lengths = torch.tensor([8, 0])
    teacher_feat_lengths = torch.tensor([8, 0])
    input_lengths = torch.tensor([32, 32])
    # Deliberately give sample 1 invalid/mismatched sequence_candidates; kd_valid_mask=False must skip it!
    candidates = [
        {"hypotheses": [[4, 5], [4]], "teacher_log_probs": [-0.2, -1.5]},
        {"hypotheses": [], "teacher_log_probs": []},
    ]

    # 1. Partial batch: sample 0 valid for KD, sample 1 concatenated (kd_valid=False)
    losses_partial = loss_fn(
        student_logits=s_logits,
        teacher_logits=t_logits,
        gloss_ids=gloss_ids,
        student_lengths=student_lengths,
        teacher_lengths=teacher_lengths,
        gloss_lengths=gloss_lengths,
        sequence_candidates=candidates,
        encoder_features=enc_feat,
        input_lengths=input_lengths,
        conv_logits=c_logits,
        student_seq_feat=s_feat,
        teacher_feats=t_feat,
        teacher_feat_lengths=teacher_feat_lengths,
        temporal_unscaled=torch.tensor([True, False]),
        kd_valid_mask=torch.tensor([True, False]),
    )
    for k in ("ctc", "conv_ctc", "va", "local_gloss", "aux_aed", "kd", "feat_kd", "hybrid_window_kd", "total"):
        assert k in losses_partial, f"missing loss key {k}"
        assert torch.isfinite(losses_partial[k]).all().item(), f"non-finite {k}"
    assert losses_partial["kd"].item() > 0.0
    assert losses_partial["feat_kd"].item() > 0.0
    assert losses_partial["hybrid_window_kd"].item() > 0.0
    assert losses_partial["aux_aed"].item() > 0.0
    assert loss_fn.last_kd_diagnostics["sequence"]["total_samples"] == 1
    assert loss_fn.last_local_gloss_diagnostics["total_tokens"] == 6
    assert loss_fn.last_aux_aed_diagnostics["total_target_tokens"] == (2 + 1) + (4 + 1)

    # Verify sample 0 KD value matches running KD alone on sample 0
    kd_single = loss_fn.kd_loss(
        s_logits[:1].detach(),
        student_lengths[:1],
        [candidates[0]],
        gloss_lengths[:1],
    )
    torch.testing.assert_close(losses_partial["kd"].detach(), kd_single, atol=1e-6, rtol=1e-5)

    losses_partial["total"].backward()
    # Both sample 0 and sample 1 must receive finite non-zero gradients via GT CTC, local_gloss, and aux_aed
    assert torch.isfinite(s_logits.grad).all().item()
    assert s_logits.grad[0].abs().sum().item() > 0.0
    assert s_logits.grad[1].abs().sum().item() > 0.0
    assert s_feat.grad[0].abs().sum().item() > 0.0
    assert s_feat.grad[1].abs().sum().item() > 0.0
    assert enc_feat.grad[0].abs().sum().item() > 0.0
    assert enc_feat.grad[1].abs().sum().item() > 0.0

    # Verify feat_kd alone produces STRICTLY ZERO gradient on sample 1 when kd_valid_mask=[True, False]
    loss_feat_only = MultiTaskLoss(
        ctc_weight=0.0,
        feat_kd_weight=1.0,
        student_feat_dim=feat_dim,
        teacher_feat_dim=24,
        ctc_blank=blank,
        student_num_classes=num_classes,
    )
    s_feat_iso = torch.randn(2, 8, feat_dim, requires_grad=True)
    out_iso = loss_feat_only(
        student_logits=s_logits.detach(),
        teacher_logits=None,
        gloss_ids=gloss_ids,
        student_lengths=student_lengths,
        teacher_lengths=None,
        gloss_lengths=gloss_lengths,
        student_seq_feat=s_feat_iso,
        teacher_feats=t_feat,
        teacher_feat_lengths=torch.tensor([8, 8]),
        temporal_unscaled=torch.tensor([True, True]),
        kd_valid_mask=torch.tensor([True, False]),
    )
    out_iso["total"].backward()
    assert s_feat_iso.grad[0].abs().sum().item() > 0.0
    assert s_feat_iso.grad[1].abs().sum().item() == 0.0

    # 2. All-concatenated batch (kd_valid_mask = [False, False]): offline KD returns finite 0.0 safely
    loss_fn.zero_grad(set_to_none=True)
    s_logits2 = torch.randn(2, 8, num_classes, requires_grad=True)
    c_logits2 = torch.randn(2, 8, num_classes, requires_grad=True)
    s_feat2 = torch.randn(2, 8, feat_dim, requires_grad=True)
    enc_feat2 = torch.randn(2, 8, enc_dim, requires_grad=True)
    losses_all_concat = loss_fn(
        student_logits=s_logits2,
        teacher_logits=t_logits,
        gloss_ids=gloss_ids,
        student_lengths=student_lengths,
        teacher_lengths=torch.tensor([0, 0]),
        gloss_lengths=gloss_lengths,
        sequence_candidates=[{"hypotheses": [], "teacher_log_probs": []}, {"hypotheses": [], "teacher_log_probs": []}],
        encoder_features=enc_feat2,
        input_lengths=input_lengths,
        conv_logits=c_logits2,
        student_seq_feat=s_feat2,
        teacher_feats=t_feat,
        teacher_feat_lengths=torch.tensor([0, 0]),
        temporal_unscaled=torch.tensor([False, False]),
        kd_valid_mask=torch.tensor([False, False]),
    )
    assert losses_all_concat["kd"].item() == 0.0
    assert losses_all_concat["feat_kd"].item() == 0.0
    assert losses_all_concat["hybrid_window_kd"].item() == 0.0
    assert losses_all_concat["ctc"].item() > 0.0
    assert losses_all_concat["aux_aed"].item() > 0.0
    assert losses_all_concat["local_gloss"].item() > 0.0
    losses_all_concat["total"].backward()
    for p in loss_fn.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all().item()
    assert torch.isfinite(s_logits2.grad).all().item() and s_logits2.grad.abs().sum().item() > 0.0
    assert torch.isfinite(s_feat2.grad).all().item() and s_feat2.grad.abs().sum().item() > 0.0


def test_multitask_loss_with_aux_aed_and_conformer_v2_backward_smoke():
    torch.set_num_threads(1)
    torch.manual_seed(23)

    num_classes = 20
    blank = 19
    encoder = FourPartMultiStreamSTGCN(
        num_class=10,
        in_channels=3,
        edge_importance_weighting=True,
        hand_channel_cfg=[8] * 9 + [16],
        auxiliary_channel_cfg=[8] * 9 + [16],
    )
    model = CSLTModel(
        encoder=encoder,
        in_channels=48,
        out_channels=64,
        num_classes=num_classes,
        sequence_head="conformer_v2",
        seq_hidden=16,
        seq_layers=2,
        seq_dropout=0.1,
        holistic_context_head="geom_asym_gated",
        holistic_context_dropout=0.1,
    )

    # Confirm deployment model contains ZERO training-only keys
    model_keys = list(model.state_dict().keys())
    assert not any("aux_aed" in k for k in model_keys)
    assert not any("local_gloss" in k for k in model_keys)
    assert not any("feat_kd" in k for k in model_keys)

    freq_weights = build_smoothed_inverse_freq_weights(
        {4: 500, 5: 40, 6: 5, 7: 2, 8: 1},
        num_classes=num_classes,
        blank_id=blank,
        power=0.35,
    )
    criterion = MultiTaskLoss(
        ctc_weight=1.0,
        kd_weight=0.35,
        kd_type="ctc_sequence",
        ctc_normalization="token",
        ctc_blank=blank,
        student_num_classes=num_classes,
        teacher_blank=blank,
        conv_ctc_weight=0.5,
        va_weight=0.1,
        feat_kd_weight=0.45,
        student_feat_dim=32,
        teacher_feat_dim=48,
        hybrid_window_kd_weight=0.25,
        local_gloss_weight=0.08,
        local_gloss_min_confidence=0.0,
        local_gloss_in_channels=48,
        local_gloss_class_weights=freq_weights,
        aux_aed_weight=0.20,
        aux_aed_d_model=32,
        aux_aed_layers=2,
        aux_aed_nhead=4,
        aux_aed_dropout=0.1,
        aux_aed_label_smoothing=0.1,
        aux_aed_r2l_weight=0.3,
    )

    joints = torch.randn(2, 3, 32, 77, 1) * 0.1
    bones = torch.randn(2, 3, 32, 77, 1) * 0.1
    motion = torch.randn(2, 3, 32, 77, 1) * 0.05
    input_lengths = torch.tensor([32, 28])
    student_lengths = (input_lengths - 1) // 4 + 1  # [8, 7]
    gloss_ids = torch.tensor([[4, 5, 0], [6, 7, 8]])
    gloss_lengths = torch.tensor([2, 3])

    outputs = model(joints=joints, bones=bones, motion=motion, output_lengths=student_lengths)
    losses = criterion(
        student_logits=outputs["ctc_logits"].float(),
        teacher_logits=torch.randn(2, 8, num_classes),
        gloss_ids=gloss_ids,
        student_lengths=student_lengths,
        teacher_lengths=torch.tensor([8, 0]),
        gloss_lengths=gloss_lengths,
        sequence_candidates=[
            {"hypotheses": [[4, 5], [4]], "teacher_log_probs": [-0.15, -2.0]},
            {"hypotheses": [], "teacher_log_probs": []},
        ],
        encoder_features=outputs["encoder_feat"],
        input_lengths=input_lengths,
        conv_logits=outputs["conv_logits"].float(),
        student_seq_feat=outputs["seq_feat"].float(),
        teacher_feats=torch.randn(2, 8, 48),
        teacher_feat_lengths=torch.tensor([8, 0]),
        temporal_unscaled=torch.tensor([True, False]),
        kd_valid_mask=torch.tensor([True, False]),
    )

    assert torch.isfinite(losses["aux_aed"]).item() and losses["aux_aed"].item() > 0.0
    assert torch.isfinite(losses["total"]).item()
    losses["total"].backward()

    # Check gradients flow into encoder, ConformerV2, GatedHolisticContextHead, aux_aed, and local_gloss
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.sequence_head.parameters())
    assert model.holistic_context_head.gate_proj.weight.grad is not None
    assert model.holistic_context_head.gate_proj.weight.grad.abs().sum().item() > 0.0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in criterion.aux_aed.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in criterion.local_gloss.parameters())
    assert all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
    assert all(torch.isfinite(p.grad).all().item() for p in criterion.parameters() if p.grad is not None)


def test_train_cslt_cli_validation_train_only_counts_and_resume_lineage(tmp_path: Path, monkeypatch):
    parser = train_cslt.build_arg_parser()
    args = parser.parse_args(
        [
            "--skeleton_layout",
            "holistic77",
            "--sequence_head",
            "conformer_v2",
            "--holistic_context_head",
            "geom_asym_gated",
            "--aux_aed_weight",
            "0.2",
            "--aux_aed_layers",
            "2",
            "--aux_aed_label_smoothing",
            "0.1",
            "--aux_aed_r2l_weight",
            "0.3",
            "--local_gloss_weight",
            "0.08",
            "--local_gloss_freq_power",
            "0.35",
            "--concat_augment_probability",
            "0.2",
            "--concat_bridge_frames",
            "4",
            "--concat_max_frames",
            "320",
        ]
    )
    train_cslt.validate_args(args)

    # Reject aux_aed without sequence head
    bad_aed = parser.parse_args(["--aux_aed_weight", "0.2", "--sequence_head", "none"])
    with pytest.raises(ValueError, match="aux_aed_weight"):
        train_cslt.validate_args(bad_aed)

    # Reject local_gloss_freq_power without local_gloss_weight
    bad_freq = parser.parse_args(["--local_gloss_freq_power", "0.35", "--local_gloss_weight", "0.0"])
    with pytest.raises(ValueError, match="local_gloss_freq_power"):
        train_cslt.validate_args(bad_freq)

    # Train-only frequency counts strictly ignore dev and test splits
    fake_index = {
        "tr1": {"subset": "train", "gloss_ids": [4, 5, 4]},
        "tr2": {"subset": "train", "gloss_ids": [5]},
        "dv1": {"subset": "dev", "gloss_ids": [6, 6, 6]},
        "ts1": {"subset": "test", "gloss_ids": [7, 7, 7, 7]},
    }
    counts = train_cslt.build_train_gloss_counts(fake_index)
    assert counts == {4: 2, 5: 2}
    assert 6 not in counts and 7 not in counts

    # Verify resume lineage carry-forward passes verify_same_trajectory
    class TinySeqStudent(torch.nn.Module):
        supports_output_lengths = True

        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(1, 768)
            self.seq_proj = torch.nn.Linear(768, 32)
            self.head = torch.nn.Linear(32, 2005)

        def forward(self, joints, bones, motion, output_lengths=None):
            t = (joints.size(2) - 1) // 4 + 1
            enc = self.encoder(joints.new_ones(joints.size(0), t, 1))
            seq = self.seq_proj(enc)
            return dict(ctc_logits=self.head(seq), encoder_feat=enc, seq_feat=seq)

    idx_map = {}
    for vid, subset, ids in [("a", "train", [4, 5]), ("b", "train", [5, 6])]:
        sk = tmp_path / f"{vid}.npy"
        np.save(sk, np.zeros((16, 42, 9), dtype=np.float32))
        idx_map[vid] = {
            "subset": subset,
            "skeleton": str(sk),
            "gloss_ids": ids,
            "sentence_ids_word": [1],
            "sentence_ids_char": [1],
            "teacher_feat": "",
            "teacher_logits": "",
        }
    index_path = tmp_path / "index.json"
    index_path.write_text(json.dumps(idx_map), encoding="utf-8")
    init_ckpt = tmp_path / "init_model.pt"
    torch.save(TinySeqStudent().state_dict(), init_ckpt)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train_cslt, "build_model", lambda _args: TinySeqStudent())

    run_dir = tmp_path / "run_lineage"
    common = [
        "--global_index_path",
        str(index_path),
        "--work_dir",
        str(run_dir),
        "--sequence_head",
        "conformer_v2",
        "--seq_hidden",
        "16",
        "--seq_layers",
        "2",
        "--aux_aed_weight",
        "0.2",
        "--aux_aed_layers",
        "1",
        "--local_gloss_weight",
        "0.05",
        "--local_gloss_min_confidence",
        "0.0",
        "--local_gloss_freq_power",
        "0.35",
        "--concat_augment_probability",
        "0.5",
        "--batch_size",
        "2",
        "--accumulation_steps",
        "1",
        "--num_workers",
        "0",
        "--torch_threads",
        "1",
        "--eval_interval",
        "0",
        "--lr",
        "0.001",
    ]
    train_cslt.main([*common, "--epochs", "1", "--load_model_checkpoint", str(init_ckpt)])
    ep1_path = next(run_dir.glob("epoch_1_*.pt"))
    ep1 = torch.load(ep1_path, weights_only=True)
    assert math.isfinite(ep1["aux_aed_loss"]) and ep1["aux_aed_loss"] > 0.0
    assert not any("aux_aed" in k for k in ep1["model_state_dict"])
    assert any(k.startswith("aux_aed.") for k in ep1["loss_state_dict"])
    assert "local_gloss.class_weights" in ep1["loss_state_dict"]

    # Resume for epoch 2 and check lineage compatibility with verify_same_trajectory
    train_cslt.main([*common, "--epochs", "2", "--resume_checkpoint", str(ep1_path)])
    ep2_path = next(run_dir.glob("epoch_2_*.pt"))
    ep2 = torch.load(ep2_path, weights_only=True)
    assert ep2["run_metadata"]["load_model_checkpoint"] == str(init_ckpt)
    verify_same_trajectory([ep1, ep2])
