import unittest

import torch
import torch.nn as nn

from src.student_model.architecture import logit_loss
from src.student_model.architecture.cslt_model import CSLTModel, TemporalAdapter
from src.student_model.architecture.logit_loss import MultiTaskLoss


class SequenceFeatureKDLossApiTest(unittest.TestCase):
    def test_exposes_sequence_feature_kd_loss(self):
        self.assertTrue(
            hasattr(logit_loss, "SequenceFeatureKDLoss"),
            "logit_loss must expose SequenceFeatureKDLoss for temporal feature distillation",
        )

    def test_exposes_wlasl_hint_components(self):
        self.assertTrue(
            hasattr(logit_loss, "SimilarityPreservingLoss"),
            "WLASL-style feature KD requires similarity-preserving loss",
        )
        self.assertTrue(
            hasattr(logit_loss, "WLASLFeatureHintLoss"),
            "WLASL-style feature KD requires a masked global hint objective",
        )

    def test_exposes_training_only_feature_projector(self):
        self.assertTrue(
            hasattr(logit_loss, "FeatureProjector"),
            "feature KD must expose a trainable cross-modal projection head",
        )


class FeatureProjectorBehaviorTest(unittest.TestCase):
    def test_projector_preserves_sequence_shape_and_allows_signed_outputs(self):
        self.assertTrue(
            hasattr(logit_loss, "FeatureProjector"),
            "FeatureProjector is required before its behavior can be verified",
        )
        projector = logit_loss.FeatureProjector(
            input_dim=8,
            hidden_dim=4,
            output_dim=8,
        )
        with torch.no_grad():
            projector.output.weight.zero_()
            projector.output.bias.fill_(-1.0)

        inputs = torch.randn(2, 5, 8, requires_grad=True)
        outputs = projector(inputs)

        self.assertEqual(outputs.shape, inputs.shape)
        self.assertTrue((outputs < 0).all())
        outputs.sum().backward()
        self.assertIsNotNone(inputs.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all())


class WLASLFeatureHintLossBehaviorTest(unittest.TestCase):
    def test_similarity_preserving_loss_accepts_different_feature_dimensions(self):
        self.assertTrue(hasattr(logit_loss, "SimilarityPreservingLoss"))
        student = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        teacher = torch.cat([student, torch.zeros(3, 2)], dim=1)

        loss = logit_loss.SimilarityPreservingLoss()(student, teacher)

        self.assertLess(loss.item(), 1e-7)

    def test_wlasl_hint_ignores_padding_and_backpropagates_in_fp32(self):
        self.assertTrue(hasattr(logit_loss, "WLASLFeatureHintLoss"))
        torch.manual_seed(11)
        objective = logit_loss.WLASLFeatureHintLoss(
            student_dim=6,
            teacher_dim=8,
            adapter_hidden_dim=12,
            sp_weight=5.0,
        )
        student = torch.randn(3, 5, 6, dtype=torch.float16, requires_grad=True)
        teacher = torch.randn(3, 4, 8, dtype=torch.float16)
        student_lengths = torch.tensor([5, 3, 2])
        teacher_lengths = torch.tensor([4, 2, 3])

        original = objective(student, teacher, student_lengths, teacher_lengths)
        changed_student = student.detach().clone()
        changed_student[1, 3:] = 1000
        changed_student[2, 2:] = -1000
        changed_student.requires_grad_(True)
        changed_teacher = teacher.clone()
        changed_teacher[1, 2:] = -1000
        changed_teacher[2, 3:] = 1000
        changed = objective(
            changed_student,
            changed_teacher,
            student_lengths,
            teacher_lengths,
        )

        self.assertEqual(set(original), {"total", "mse", "sp"})
        for key in original:
            self.assertTrue(torch.allclose(original[key], changed[key], atol=1e-6))
            self.assertEqual(original[key].dtype, torch.float32)
            self.assertTrue(torch.isfinite(original[key]))

        original["total"].backward()
        self.assertIsNotNone(student.grad)
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertIsNotNone(objective.adapter.output.weight.grad)
        self.assertGreater(objective.adapter.output.weight.grad.abs().sum().item(), 0.0)

    def test_multitask_loss_reports_wlasl_hint_components(self):
        self.assertTrue(hasattr(logit_loss, "WLASLFeatureHintLoss"))
        loss_fn = MultiTaskLoss(
            ctc_weight=1.0,
            kd_weight=0.0,
            feature_kd_weight=0.04,
            feature_kd_loss="wlasl_hint",
            feature_kd_student_dim=6,
            feature_kd_teacher_dim=8,
            feature_kd_adapter_hidden_dim=12,
            feature_kd_sp_weight=5.0,
            ctc_blank=3,
        )
        losses = loss_fn(
            student_logits=torch.randn(3, 4, 4, requires_grad=True),
            teacher_logits=None,
            student_features=torch.randn(3, 4, 6, requires_grad=True),
            teacher_features=torch.randn(3, 3, 8),
            gloss_ids=torch.tensor([[1], [2], [1]]),
            student_lengths=torch.tensor([4, 3, 2]),
            teacher_lengths=torch.tensor([3, 2, 3]),
            gloss_lengths=torch.tensor([1, 1, 1]),
        )

        self.assertIn("feature_hint_mse", losses)
        self.assertIn("feature_hint_sp", losses)
        self.assertTrue(
            torch.allclose(
                losses["total"],
                losses["ctc"] + 0.04 * losses["feature_kd"],
            )
        )


class CSLTFeatureOutputTest(unittest.TestCase):
    def test_model_exposes_pre_adapter_encoder_sequence(self):
        class DummyEncoder(nn.Module):
            def forward(self, joints, bones, motion, return_sequence=False):
                self.sequence = joints
                return self.sequence

        encoder = DummyEncoder()
        model = CSLTModel(
            encoder=encoder,
            in_channels=4,
            out_channels=8,
            num_classes=5,
        )
        sequence = torch.randn(2, 6, 4)
        outputs = model(sequence, sequence, sequence)

        self.assertIn("encoder_feat", outputs)
        self.assertIs(outputs["encoder_feat"], encoder.sequence)


class SequenceFeatureKDLossBehaviorTest(unittest.TestCase):
    def test_identical_valid_features_have_near_zero_loss(self):
        features = torch.randn(2, 5, 8)
        lengths = torch.tensor([5, 3])

        loss = logit_loss.SequenceFeatureKDLoss(loss_type="cosine")(
            features,
            features.clone(),
            lengths,
            lengths,
        )

        self.assertLess(loss.item(), 1e-6)

    def test_aligns_each_sample_by_true_length_and_ignores_padding(self):
        student = torch.randn(2, 6, 8)
        teacher = torch.randn(2, 5, 8)
        student_lengths = torch.tensor([6, 4])
        teacher_lengths = torch.tensor([5, 2])

        changed_student_padding = student.clone()
        changed_student_padding[1, 4:] = 10000.0
        changed_teacher_padding = teacher.clone()
        changed_teacher_padding[1, 2:] = -10000.0

        loss_fn = logit_loss.SequenceFeatureKDLoss(loss_type="cosine")
        original = loss_fn(student, teacher, student_lengths, teacher_lengths)
        changed = loss_fn(
            changed_student_padding,
            changed_teacher_padding,
            student_lengths,
            teacher_lengths,
        )

        self.assertTrue(torch.allclose(original, changed, atol=1e-7))
        self.assertTrue(torch.isfinite(original))

    def test_gradient_reaches_temporal_adapter(self):
        torch.manual_seed(7)
        adapter = TemporalAdapter(input_channels=4, output_channels=8)
        student_features = adapter(torch.randn(2, 6, 4))
        teacher_features = torch.randn(2, 4, 8)

        loss = logit_loss.SequenceFeatureKDLoss(loss_type="cosine")(
            student_features,
            teacher_features,
            torch.tensor([6, 5]),
            torch.tensor([4, 3]),
        )
        loss.backward()

        gradient = adapter.conv.weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0.0)

    def test_float16_inputs_produce_finite_loss_and_gradient(self):
        student = torch.randn(2, 5, 8, dtype=torch.float16, requires_grad=True)
        teacher = torch.randn(2, 3, 8, dtype=torch.float16)

        loss = logit_loss.SequenceFeatureKDLoss(loss_type="cosine")(
            student,
            teacher,
            torch.tensor([5, 4]),
            torch.tensor([3, 2]),
        )
        loss.backward()

        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(student.grad)
        self.assertTrue(torch.isfinite(student.grad).all())

    def test_multitask_loss_combines_ctc_and_feature_kd(self):
        student_logits = torch.randn(1, 4, 4, requires_grad=True)
        student_features = torch.randn(1, 4, 8, requires_grad=True)
        teacher_features = torch.randn(1, 2, 8)
        student_lengths = torch.tensor([4])
        teacher_lengths = torch.tensor([2])

        loss_fn = MultiTaskLoss(
            ctc_weight=1.0,
            kd_weight=0.0,
            feature_kd_weight=0.25,
            feature_kd_loss="cosine",
            ctc_blank=3,
        )
        losses = loss_fn(
            student_logits=student_logits,
            teacher_logits=None,
            student_features=student_features,
            teacher_features=teacher_features,
            gloss_ids=torch.tensor([[1]]),
            student_lengths=student_lengths,
            teacher_lengths=teacher_lengths,
            gloss_lengths=torch.tensor([1]),
        )

        self.assertIn("feature_kd", losses)
        self.assertTrue(
            torch.allclose(
                losses["total"],
                losses["ctc"] + 0.25 * losses["feature_kd"],
            )
        )
        losses["total"].backward()
        self.assertIsNotNone(student_features.grad)
        self.assertGreater(student_features.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
