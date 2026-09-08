import unittest

import torch

from src.student_model.architecture import logit_loss
from src.student_model.architecture.logit_loss import MultiTaskLoss


class AuxiliaryCTCHeadTest(unittest.TestCase):
    def test_head_projects_encoder_sequence_to_ctc_classes(self):
        encoder = torch.nn.Linear(3, 6)
        head = logit_loss.AuxiliaryCTCHead(input_dim=6, num_classes=5)
        features = encoder(torch.randn(2, 4, 3))

        logits = head(features)

        self.assertEqual(logits.shape, (2, 4, 5))
        logits.sum().backward()
        self.assertIsNotNone(encoder.weight.grad)
        self.assertGreater(encoder.weight.grad.abs().sum().item(), 0.0)


class AuxiliaryCTCLossTest(unittest.TestCase):
    @staticmethod
    def _loss(auxiliary_logits, auxiliary_weight=0.2):
        objective = MultiTaskLoss(
            ctc_weight=1.0,
            kd_weight=0.0,
            feature_kd_weight=0.0,
            aux_ctc_weight=auxiliary_weight,
            ctc_blank=4,
        )
        return objective(
            student_logits=torch.randn(2, 4, 5, requires_grad=True),
            auxiliary_logits=auxiliary_logits,
            teacher_logits=None,
            gloss_ids=torch.tensor([[1, 2], [3, 0]]),
            student_lengths=torch.tensor([4, 2]),
            teacher_lengths=torch.tensor([0, 0]),
            gloss_lengths=torch.tensor([2, 1]),
        )

    def test_total_contains_weighted_auxiliary_ctc(self):
        auxiliary_logits = torch.randn(2, 4, 5, requires_grad=True)

        losses = self._loss(auxiliary_logits, auxiliary_weight=0.2)

        self.assertIn("aux_ctc", losses)
        self.assertTrue(
            torch.allclose(
                losses["total"],
                losses["ctc"] + 0.2 * losses["aux_ctc"],
            )
        )
        losses["total"].backward()
        self.assertIsNotNone(auxiliary_logits.grad)
        self.assertGreater(auxiliary_logits.grad.abs().sum().item(), 0.0)

    def test_padding_logits_do_not_change_auxiliary_ctc(self):
        torch.manual_seed(4)
        auxiliary_logits = torch.randn(2, 4, 5)
        changed_padding = auxiliary_logits.clone()
        changed_padding[1, 2:] = 1000.0

        original = self._loss(auxiliary_logits)["aux_ctc"]
        changed = self._loss(changed_padding)["aux_ctc"]

        self.assertTrue(torch.allclose(original, changed, atol=1e-7))

    def test_float16_auxiliary_logits_produce_finite_fp32_loss_and_gradient(self):
        auxiliary_logits = torch.randn(
            2, 4, 5, dtype=torch.float16, requires_grad=True
        )

        loss = self._loss(auxiliary_logits)["aux_ctc"]
        loss.backward()

        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(auxiliary_logits.grad)
        self.assertTrue(torch.isfinite(auxiliary_logits.grad).all())

    def test_disabled_auxiliary_ctc_preserves_original_loss(self):
        objective = MultiTaskLoss(
            ctc_weight=1.0,
            kd_weight=0.0,
            feature_kd_weight=0.0,
            aux_ctc_weight=0.0,
            ctc_blank=4,
        )
        losses = objective(
            student_logits=torch.randn(1, 3, 5, requires_grad=True),
            teacher_logits=None,
            gloss_ids=torch.tensor([[1]]),
            student_lengths=torch.tensor([3]),
            teacher_lengths=torch.tensor([0]),
            gloss_lengths=torch.tensor([1]),
        )

        self.assertNotIn("aux_ctc", losses)
        self.assertTrue(torch.equal(losses["total"], losses["ctc"]))

    def test_two_named_auxiliary_levels_are_weighted_independently(self):
        objective = MultiTaskLoss(
            ctc_weight=1.0,
            kd_weight=0.0,
            feature_kd_weight=0.0,
            aux_ctc_weights={"encoder": 0.03, "adapter": 0.05},
            c2st_weight=0.2,
            ctc_blank=4,
        )
        c2st_loss = torch.tensor(1.25, requires_grad=True)
        losses = objective(
            student_logits=torch.randn(2, 4, 5, requires_grad=True),
            auxiliary_logits={
                "encoder": torch.randn(2, 4, 5, requires_grad=True),
                "adapter": torch.randn(2, 4, 5, requires_grad=True),
            },
            c2st_loss=c2st_loss,
            teacher_logits=None,
            gloss_ids=torch.tensor([[1, 2], [3, 0]]),
            student_lengths=torch.tensor([4, 2]),
            teacher_lengths=torch.tensor([0, 0]),
            gloss_lengths=torch.tensor([2, 1]),
        )

        expected = (
            losses["ctc"]
            + 0.03 * losses["aux_ctc_encoder"]
            + 0.05 * losses["aux_ctc_adapter"]
            + 0.2 * losses["c2st"]
        )
        torch.testing.assert_close(losses["total"], expected)
        losses["total"].backward()
        self.assertGreater(c2st_loss.grad.item(), 0.0)

    def test_missing_enabled_auxiliary_level_is_rejected(self):
        objective = MultiTaskLoss(
            kd_weight=0.0,
            aux_ctc_weights={"encoder": 0.03, "adapter": 0.05},
            ctc_blank=4,
        )

        with self.assertRaisesRegex(ValueError, "adapter"):
            objective(
                student_logits=torch.randn(1, 3, 5),
                auxiliary_logits={"encoder": torch.randn(1, 3, 5)},
                teacher_logits=None,
                gloss_ids=torch.tensor([[1]]),
                student_lengths=torch.tensor([3]),
                teacher_lengths=torch.tensor([0]),
                gloss_lengths=torch.tensor([1]),
            )


if __name__ == "__main__":
    unittest.main()
