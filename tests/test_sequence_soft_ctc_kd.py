import unittest
import torch

from src.student_model.architecture import logit_loss
from src.student_model.architecture.logit_loss import MultiTaskLoss


class BlankAwareFrameKDLossTest(unittest.TestCase):
    def test_initialization_and_forward(self):
        self.assertTrue(
            hasattr(logit_loss, "BlankAwareFrameKDLoss"),
            "the temporal KL objective must not be presented as sequence-level SoftCTC",
        )
        class_map = torch.tensor([2004] + list(range(4, 2004)))
        loss_fn = logit_loss.BlankAwareFrameKDLoss(
            teacher_to_student_map=class_map,
            temperature=4.0,
            student_num_classes=2005,
            blank_filter_threshold=0.95,
        )

        torch.manual_seed(42)
        student_logits = torch.randn(2, 8, 2005, requires_grad=True)
        teacher_logits = torch.randn(2, 6, 2001)
        student_lengths = torch.tensor([8, 6])
        teacher_lengths = torch.tensor([6, 5])

        loss = loss_fn(
            student_logits,
            teacher_logits,
            student_lengths,
            teacher_lengths,
        )

        self.assertTrue(
            torch.isfinite(loss),
            f"blank-aware frame KD loss must be finite, got {loss.item()}",
        )
        self.assertGreater(loss.item(), 0.0)

        loss.backward()
        self.assertIsNotNone(student_logits.grad)
        self.assertTrue(torch.isfinite(student_logits.grad).all())

    def test_multitask_loss_supports_blank_aware_frame_kd(self):
        class_map = torch.tensor([2004] + list(range(4, 2004)))
        multi_loss = MultiTaskLoss(
            teacher_to_student_map=class_map,
            kd_weight=0.03,
            kd_temperature=4.0,
            kd_type="blank_aware_frame",
            blank_filter_threshold=0.95,
        )
        self.assertEqual(
            multi_loss.kd_loss.__class__.__name__,
            "BlankAwareFrameKDLoss",
        )

        student_logits = torch.randn(2, 8, 2005)
        teacher_logits = torch.randn(2, 6, 2001)
        student_lengths = torch.tensor([8, 6])
        teacher_lengths = torch.tensor([6, 5])
        gloss_ids = torch.tensor([[10, 20, 0], [15, 0, 0]])
        gloss_lengths = torch.tensor([2, 1])

        loss_dict = multi_loss(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            student_lengths=student_lengths,
            teacher_lengths=teacher_lengths,
            gloss_ids=gloss_ids,
            gloss_lengths=gloss_lengths,
        )

        self.assertIn("kd", loss_dict)
        self.assertTrue(torch.isfinite(loss_dict["total"]))

    def test_multitask_loss_supports_ctc_path_posterior_kd(self):
        multi_loss = MultiTaskLoss(
            teacher_to_student_map=torch.tensor([4, 1, 2]),
            student_num_classes=5,
            ctc_blank=4,
            teacher_blank=0,
            kd_weight=0.1,
            kd_temperature=1.0,
            kd_type="ctc_path_posterior",
        )
        self.assertEqual(
            multi_loss.kd_loss.__class__.__name__,
            "CTCPathPosteriorKDLoss",
        )
        student_logits = torch.randn(1, 4, 5, requires_grad=True)
        loss_dict = multi_loss(
            student_logits=student_logits,
            teacher_logits=torch.randn(1, 6, 3),
            student_lengths=torch.tensor([4]),
            teacher_lengths=torch.tensor([6]),
            gloss_ids=torch.tensor([[1, 2]]),
            gloss_lengths=torch.tensor([2]),
        )

        self.assertTrue(torch.isfinite(loss_dict["kd"]))
        loss_dict["total"].backward()
        self.assertTrue(torch.isfinite(student_logits.grad).all())

    def test_unknown_or_misleading_kd_type_is_rejected(self):
        class_map = torch.tensor([2004] + list(range(4, 2004)))
        for kd_type in ("sequence_soft_ctc", "unknown"):
            with self.subTest(kd_type=kd_type):
                with self.assertRaisesRegex(ValueError, "kd_type"):
                    MultiTaskLoss(
                        teacher_to_student_map=class_map,
                        kd_type=kd_type,
                    )

    def test_blank_filter_threshold_must_be_a_probability(self):
        class_map = torch.tensor([2004] + list(range(4, 2004)))
        for threshold in (-0.1, 1.1, float("nan")):
            with self.subTest(threshold=threshold):
                with self.assertRaisesRegex(ValueError, "blank_filter_threshold"):
                    logit_loss.BlankAwareFrameKDLoss(
                        teacher_to_student_map=class_map,
                        blank_filter_threshold=threshold,
                    )


if __name__ == "__main__":
    unittest.main()
