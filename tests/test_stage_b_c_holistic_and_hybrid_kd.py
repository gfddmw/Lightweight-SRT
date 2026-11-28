import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from scripts.deploy.export_for_android import CslDailyAndroidWrapper
from src.common.transforms.cslt_augment import SkeletonTemporalAugment
from src.student_model.architecture.cslt_model import CSLTModel, HolisticContextHead
from src.student_model.architecture.four_part_stgcn import FourPartMultiStreamSTGCN
from src.student_model.architecture.logit_loss import MultiTaskLoss
from src.student_model.ema import ModelEMA
from src.student_model.train_cslt import build_optimizer, load_hand42_checkpoint_into_holistic77
from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN


def _small_holistic_model(holistic_context_head="geom_asym"):
    encoder = FourPartMultiStreamSTGCN(
        num_class=10,
        in_channels=3,
        edge_importance_weighting=True,
        hand_channel_cfg=[8] * 9 + [16],
        auxiliary_channel_cfg=[8] * 9 + [16],
    )
    return CSLTModel(
        encoder=encoder,
        in_channels=48,
        out_channels=64,
        num_classes=20,
        sequence_head="bilstm",
        seq_hidden=16,
        seq_layers=2,
        seq_dropout=0.1,
        holistic_context_head=holistic_context_head,
        holistic_context_dropout=0.1,
    )


class StageBHolisticContextAndEMATest(unittest.TestCase):
    def test_step0_zero_init_preserves_anchor_output_and_flows_gradients(self):
        torch.manual_seed(7)
        base_enc = FourPartMultiStreamSTGCN(
            num_class=10, in_channels=3, edge_importance_weighting=True,
            hand_channel_cfg=[8] * 9 + [16], auxiliary_channel_cfg=[8] * 9 + [16],
        )
        m_none = CSLTModel(
            encoder=base_enc, in_channels=48, out_channels=64, num_classes=20,
            sequence_head="bilstm", seq_hidden=16, seq_layers=2, seq_dropout=0.0,
            holistic_context_head="none",
        ).eval()
        m_ctx = CSLTModel(
            encoder=base_enc, in_channels=48, out_channels=64, num_classes=20,
            sequence_head="bilstm", seq_hidden=16, seq_layers=2, seq_dropout=0.0,
            holistic_context_head="geom_asym", holistic_context_dropout=0.0,
        ).eval()
        # Copy shared weights
        m_ctx.load_state_dict(m_none.state_dict(), strict=False)

        for t_len in (17, 64, 91, 93, 96):
            joints = torch.randn(2, 3, t_len, 77, 1)
            bones = torch.randn(2, 3, t_len, 77, 1)
            motion = torch.randn(2, 3, t_len, 77, 1)
            out_lens = torch.tensor([(t_len - 1) // 4 + 1, (t_len - 1) // 4 + 1])
            y_none = m_none(joints, bones, motion, output_lengths=out_lens)["ctc_logits"]
            y_ctx = m_ctx(joints, bones, motion, output_lengths=out_lens)["ctc_logits"]
            self.assertEqual(y_ctx.shape, (2, (t_len - 1) // 4 + 1, 20))
            torch.testing.assert_close(y_ctx, y_none, atol=1e-6, rtol=1e-6)

        # Verify Step-0 backward produces non-zero gradient on out_proj, and Step-1 breaks L/R symmetry
        m_ctx.train()
        opt = torch.optim.AdamW(m_ctx.parameters(), lr=1e-2)
        joints = torch.randn(2, 3, 40, 77, 1)
        bones = torch.randn(2, 3, 40, 77, 1)
        motion = torch.randn(2, 3, 40, 77, 1)
        loss = m_ctx(joints, bones, motion, output_lengths=torch.tensor([10, 10]))["ctc_logits"].pow(2).mean()
        loss.backward()
        self.assertGreater(float(m_ctx.holistic_context_head.out_proj.weight.grad.abs().sum()), 0.0)
        opt.step()
        opt.zero_grad()

        # After 1 update, swapping left_hand (9:30) and right_hand (30:51) must yield DIFFERENT logits!
        m_ctx.eval()
        swapped_j = joints.clone()
        swapped_j[:, :, :, 9:30, :] = joints[:, :, :, 30:51, :]
        swapped_j[:, :, :, 30:51, :] = joints[:, :, :, 9:30, :]
        swapped_b = bones.clone()
        swapped_b[:, :, :, 9:30, :] = bones[:, :, :, 30:51, :]
        swapped_b[:, :, :, 30:51, :] = bones[:, :, :, 9:30, :]
        swapped_m = motion.clone()
        swapped_m[:, :, :, 9:30, :] = motion[:, :, :, 30:51, :]
        swapped_m[:, :, :, 30:51, :] = motion[:, :, :, 9:30, :]
        out_orig = m_ctx(joints, bones, motion)["ctc_logits"]
        out_swap = m_ctx(swapped_j, swapped_b, swapped_m)["ctc_logits"]
        self.assertGreater(float((out_orig - out_swap).abs().max()), 1e-4)

    def test_torchscript_variable_length_trace_parity(self):
        torch.manual_seed(11)
        model = _small_holistic_model("geom_asym").eval()
        # Non-zero out_proj to exercise active geom_asym branch in TorchScript!
        nn.init.normal_(model.holistic_context_head.out_proj.weight, std=0.02)
        wrapper = CslDailyAndroidWrapper(model).eval()
        ex96 = torch.randn(1, 3, 96, 77, 1)
        with torch.inference_mode():
            traced = torch.jit.freeze(torch.jit.trace(wrapper, ex96, strict=False).eval())
            for length in (64, 93, 96, 128):
                inp = torch.randn(1, 3, length, 77, 1)
                eager = wrapper(inp)
                scripted = traced(inp)
                self.assertEqual(scripted.shape, (1, (length - 1) // 4 + 1, 20))
                torch.testing.assert_close(scripted, eager, atol=1e-4, rtol=1e-4)

    def test_hand42_bilstm_transfer_and_optimizer_groups(self):
        hand_enc = MultiStreamSTGCN(
            num_class=10, in_channels=3, graph_args={"layout": "openpose", "strategy": "spatial"},
            edge_importance_weighting=True, channel_cfg=[8] * 9 + [16],
        )
        src_model = CSLTModel(
            encoder=hand_enc, in_channels=48, out_channels=64, num_classes=20,
            sequence_head="bilstm", seq_hidden=16, seq_layers=2,
        )
        dst_model = _small_holistic_model("geom_asym")
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "e2.pt"
            torch.save({"model_state_dict": src_model.state_dict()}, ckpt)
            load_hand42_checkpoint_into_holistic77(dst_model, ckpt)
        torch.testing.assert_close(
            dst_model.sequence_head.lstm.weight_ih_l0,
            src_model.sequence_head.lstm.weight_ih_l0,
        )
        torch.testing.assert_close(dst_model.seq_ctc_head.linear.weight, src_model.seq_ctc_head.linear.weight)

        opt = build_optimizer(
            dst_model, "adamw", lr=3e-4, encoder_lr_scale=0.2, weight_decay=1e-2,
            anchor_lr_scale=0.5, adapter_lr_scale=0.5, sequence_head_lr_scale=0.5,
        )
        by_name = {g["name"]: g["lr"] for g in opt.param_groups}
        self.assertAlmostEqual(by_name["holistic_context_head"], 3e-4)
        self.assertAlmostEqual(by_name["sequence_head"], 1.5e-4)
        self.assertAlmostEqual(by_name["anchor_encoder"], 3e-5)

    def test_ema_bn_buffer_smoothing(self):
        m = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4))
        ema_hard = ModelEMA(m, decay=0.99, warmup=False, bn_buffer_decay=0.0)
        ema_smooth = ModelEMA(m, decay=0.99, warmup=False, bn_buffer_decay=0.9)
        m.train()
        _ = m(torch.full((4, 4), 10.0))
        ema_hard.update(m)
        ema_smooth.update(m)
        # Hard copy immediately jumps to m[1].running_mean (~1.0), smooth takes only 0.1x of it (~0.1)
        self.assertTrue(torch.allclose(ema_hard.module[1].running_mean, m[1].running_mean))
        self.assertLess(
            float(ema_smooth.module[1].running_mean.abs().mean()),
            float(ema_hard.module[1].running_mean.abs().mean()) * 0.5,
        )


class StageCHybridDistillationTest(unittest.TestCase):
    def test_conditional_temporal_augment_marks_unscaled_flag(self):
        aug = SkeletonTemporalAugment(
            probability=1.0, length_min=1.25, length_max=1.25,
            layout="holistic77", infeasible_policy="preserve",
            allow_conditional_frame_teacher=True,
        )
        sample = {
            "joints": torch.ones(3, 40, 77),
            "bones": torch.ones(3, 40, 77),
            "motion": torch.ones(3, 40, 77),
            "gloss_ids": torch.tensor([4, 5]),
            "teacher_feat": torch.ones(10, 512),
        }
        out_scaled = aug(sample)
        self.assertFalse(out_scaled["temporal_unscaled"])
        self.assertNotEqual(out_scaled["input_length"], 40)

        aug_keep = SkeletonTemporalAugment(
            probability=0.0, length_min=0.8, length_max=1.2,
            layout="holistic77", allow_conditional_frame_teacher=True,
        )
        out_unscaled = aug_keep(sample)
        self.assertTrue(out_unscaled["temporal_unscaled"])

    def test_hybrid_sequence_and_conditional_feature_window_kd_backward(self):
        loss_fn = MultiTaskLoss(
            ctc_weight=1.0,
            kd_weight=0.2,
            kd_type="ctc_sequence",
            ctc_normalization="token",
            ctc_blank=9,
            student_num_classes=10,
            teacher_blank=9,
            conv_ctc_weight=0.5,
            va_weight=0.1,
            feat_kd_weight=0.5,
            student_feat_dim=16,
            teacher_feat_dim=32,
            hybrid_window_kd_weight=0.2,
        )
        s_logits = torch.randn(2, 8, 10, requires_grad=True)
        c_logits = torch.randn(2, 8, 10, requires_grad=True)
        s_feat = torch.randn(2, 8, 16, requires_grad=True)
        t_feat = torch.randn(2, 8, 32)
        t_logits = torch.randn(2, 8, 10)
        # Sample 0 is unscaled (T=8 == teacher 8), Sample 1 was temporally rescaled (T=6 != teacher 8)
        losses = loss_fn(
            student_logits=s_logits,
            teacher_logits=t_logits,
            gloss_ids=torch.tensor([[4, 5], [6, 0]]),
            student_lengths=torch.tensor([8, 6]),
            teacher_lengths=torch.tensor([8, 8]),
            gloss_lengths=torch.tensor([2, 1]),
            sequence_candidates=[
                {"hypotheses": [[4, 5], [4]], "teacher_log_probs": [-0.2, -1.8]},
                {"hypotheses": [[6], [5]], "teacher_log_probs": [-0.1, -2.5]},
            ],
            conv_logits=c_logits,
            student_seq_feat=s_feat,
            teacher_feats=t_feat,
            teacher_feat_lengths=torch.tensor([8, 8]),
            temporal_unscaled=torch.tensor([True, False]),
        )
        self.assertIn("feat_kd", losses)
        self.assertIn("hybrid_window_kd", losses)
        self.assertGreater(float(losses["feat_kd"]), 0.0)
        self.assertGreater(float(losses["hybrid_window_kd"]), 0.0)
        losses["total"].backward()
        self.assertIsNotNone(s_feat.grad)
        self.assertGreater(float(s_feat.grad[0].abs().sum()), 0.0)
        self.assertEqual(float(s_feat.grad[1].abs().sum()), 0.0)  # scaled sample masked out cleanly!


if __name__ == "__main__":
    unittest.main()
