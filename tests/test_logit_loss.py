import unittest
import inspect

import torch

from src.student_model.architecture import logit_loss
from src.student_model.architecture.logit_loss import MultiTaskLoss, SequenceKDLoss


class SequenceKDLossTest(unittest.TestCase):
    def test_builds_complete_mapping_from_gloss_names(self):
        self.assertTrue(
            hasattr(logit_loss, "build_teacher_to_student_class_map"),
            "logit_loss must expose an explicit gloss-name based class mapper",
        )

        teacher_vocab = {
            "apple": [1, 10],
            "banana": [2, 8],
        }
        student_vocab = {
            "vocab": {
                "<PAD>": 0,
                "<BOS>": 1,
                "<EOS>": 2,
                "<UNK>": 3,
                "banana": 4,
                "apple": 5,
            }
        }

        mapping = logit_loss.build_teacher_to_student_class_map(
            teacher_vocab,
            student_vocab,
            teacher_blank=0,
            student_blank=6,
        )

        self.assertEqual(mapping.tolist(), [6, 5, 4])

    def test_vocabulary_alignment_uses_explicit_class_mapping(self):
        self.assertIn(
            "teacher_to_student_map",
            inspect.signature(SequenceKDLoss).parameters,
            "SequenceKDLoss must require an explicit teacher-to-student mapping",
        )

        loss_fn = SequenceKDLoss(
            temperature=1.0,
            teacher_to_student_map=torch.tensor([6, 5, 4]),
            student_num_classes=7,
        )
        teacher_logits = torch.tensor([[[10.0, 20.0, 30.0]]])

        aligned = loss_fn._align_vocabulary(teacher_logits)

        self.assertEqual(aligned[0, 0, 6].item(), 10.0)
        self.assertEqual(aligned[0, 0, 5].item(), 20.0)
        self.assertEqual(aligned[0, 0, 4].item(), 30.0)
        self.assertTrue(torch.isneginf(aligned[0, 0, :4]).all())

    def test_temporal_interpolation_keeps_loss_and_gradients_finite(self):
        torch.manual_seed(0)
        student_logits = torch.randn(2, 7, 2005, requires_grad=True)
        teacher_logits = torch.randn(2, 5, 2001)
        student_lengths = torch.tensor([7, 6])
        teacher_lengths = torch.tensor([5, 4])
        class_map = torch.tensor([2004] + list(range(4, 2004)))

        loss = SequenceKDLoss(
            teacher_to_student_map=class_map,
            temperature=5.0,
            student_num_classes=2005,
        )(
            student_logits,
            teacher_logits,
            student_lengths,
            teacher_lengths,
        )

        self.assertTrue(torch.isfinite(loss), f"KD loss must be finite, got {loss.item()}")
        loss.backward()
        self.assertIsNotNone(student_logits.grad)
        self.assertTrue(torch.isfinite(student_logits.grad).all())

    def test_temporal_alignment_uses_each_samples_true_lengths(self):
        loss_fn = SequenceKDLoss(
            teacher_to_student_map=torch.tensor([6, 5, 4]),
            temperature=1.0,
            student_num_classes=7,
        )
        student_logits = torch.zeros(2, 6, 7)
        student_lengths = torch.tensor([6, 4])
        teacher_lengths = torch.tensor([5, 2])

        teacher_logits = torch.tensor(
            [
                [[1.0, 2.0, 3.0]] * 5,
                [
                    [10.0, 20.0, 30.0],
                    [40.0, 50.0, 60.0],
                    [1000.0, 1000.0, 1000.0],
                    [1000.0, 1000.0, 1000.0],
                    [1000.0, 1000.0, 1000.0],
                ],
            ]
        )
        changed_padding = teacher_logits.clone()
        changed_padding[1, 2:] = -1000.0

        aligned = loss_fn._align_temporal(
            student_logits,
            teacher_logits,
            student_lengths,
            teacher_lengths,
        )
        aligned_with_changed_padding = loss_fn._align_temporal(
            student_logits,
            changed_padding,
            student_lengths,
            teacher_lengths,
        )

        self.assertTrue(
            torch.allclose(aligned[1, :4], aligned_with_changed_padding[1, :4]),
            "Teacher padding must not affect the aligned logits of a shorter sample",
        )
        mask = loss_fn._build_mask(student_lengths, student_logits, teacher_lengths)
        self.assertEqual(mask.sum(dim=1).tolist(), [6, 4])

    def test_multitask_loss_accepts_explicit_class_mapping(self):
        self.assertIn(
            "teacher_to_student_map",
            inspect.signature(MultiTaskLoss).parameters,
            "MultiTaskLoss must forward the validated class mapping to KD",
        )

    def test_native_frame_kd_accepts_identity_student_vocabulary(self):
        objective = MultiTaskLoss(
            kd_weight=1.0,
            kd_temperature=2.0,
            teacher_to_student_map=torch.arange(7),
            student_num_classes=7,
            teacher_blank=6,
            ctc_blank=6,
            kd_exclude_blank=False,
            kd_type="native_frame",
        )
        student_logits = torch.randn(1, 3, 7, requires_grad=True)
        teacher_logits = torch.randn(1, 3, 7)
        lengths = torch.tensor([3])
        losses = objective(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            gloss_ids=torch.tensor([[4]]),
            student_lengths=lengths,
            teacher_lengths=lengths,
            gloss_lengths=torch.tensor([1]),
        )

        self.assertTrue(torch.isfinite(losses["kd"]))
        losses["total"].backward()
        self.assertTrue(torch.isfinite(student_logits.grad).all())

    def test_native_ctc_path_kd_uses_target_conditioned_objective(self):
        objective = MultiTaskLoss(
            kd_weight=0.005,
            kd_temperature=1.0,
            teacher_to_student_map=torch.arange(7),
            student_num_classes=7,
            teacher_blank=6,
            ctc_blank=6,
            kd_exclude_blank=False,
            kd_type="native_ctc_path_posterior",
        )

        self.assertIsInstance(
            objective.kd_loss,
            logit_loss.CTCPathPosteriorKDLoss,
        )
        student_logits = torch.randn(1, 4, 7, requires_grad=True)
        teacher_logits = torch.randn(1, 5, 7)
        losses = objective(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            gloss_ids=torch.tensor([[4]]),
            student_lengths=torch.tensor([4]),
            teacher_lengths=torch.tensor([5]),
            gloss_lengths=torch.tensor([1]),
        )

        self.assertTrue(torch.isfinite(losses["kd"]))
        losses["total"].backward()
        self.assertTrue(torch.isfinite(student_logits.grad).all())

    def test_corrnet_multilevel_kd_reports_every_temporal_component(self):
        objective = MultiTaskLoss(
            kd_weight=0.1,
            kd_temperature=1.0,
            teacher_to_student_map=torch.tensor([4, 1, 2]),
            student_num_classes=5,
            teacher_blank=0,
            ctc_blank=4,
            kd_type="corrnet_multilevel",
            corrnet_frame_weight=0.3,
            corrnet_path_weight=0.7,
            corrnet_blank_weight=0.2,
            corrnet_peak_weight=0.4,
            corrnet_boundary_weight=0.6,
        )
        student_logits = torch.randn(1, 5, 5, requires_grad=True)
        teacher_logits = torch.randn(1, 6, 3)

        losses = objective(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            gloss_ids=torch.tensor([[1, 2]]),
            student_lengths=torch.tensor([5]),
            teacher_lengths=torch.tensor([6]),
            gloss_lengths=torch.tensor([2]),
        )

        for name in ("frame", "path", "blank", "peak", "boundary"):
            self.assertIn(f"kd_{name}", losses)
            self.assertTrue(torch.isfinite(losses[f"kd_{name}"]))
        expected_kd = (
            0.3 * losses["kd_frame"]
            + 0.7 * losses["kd_path"]
            + 0.2 * losses["kd_blank"]
            + 0.4 * losses["kd_peak"]
            + 0.6 * losses["kd_boundary"]
        )
        torch.testing.assert_close(losses["kd"], expected_kd)
        torch.testing.assert_close(
            losses["total"],
            losses["ctc"] + 0.1 * losses["kd"],
        )
        losses["total"].backward()
        self.assertTrue(torch.isfinite(student_logits.grad).all())

    def test_corrnet_multilevel_forwards_confidence_gate_configuration(self):
        objective = MultiTaskLoss(
            kd_weight=0.1,
            kd_temperature=1.0,
            teacher_to_student_map=torch.tensor([4, 1, 2]),
            student_num_classes=5,
            teacher_blank=0,
            ctc_blank=4,
            kd_type="corrnet_multilevel",
            corrnet_min_teacher_confidence=0.55,
            corrnet_min_target_similarity=0.75,
            corrnet_confidence_weighted=True,
        )

        self.assertEqual(objective.kd_loss.min_teacher_confidence, 0.55)
        self.assertEqual(objective.kd_loss.min_target_similarity, 0.75)
        self.assertTrue(objective.kd_loss.confidence_weighted)

    def test_excluding_blank_makes_kd_invariant_to_teacher_blank_logit(self):
        student_logits = torch.tensor(
            [[[0.0, 0.0, 0.0, 0.0, 1.2, -0.3, 2.0]]],
            dtype=torch.float32,
        )
        teacher_logits = torch.tensor([[[0.0, 1.0, -1.0]]], dtype=torch.float32)
        changed_blank = teacher_logits.clone()
        changed_blank[..., 0] = 100.0
        lengths = torch.tensor([1])

        excluded = SequenceKDLoss(
            teacher_to_student_map=torch.tensor([6, 5, 4]),
            temperature=1.0,
            student_num_classes=7,
            teacher_blank=0,
            exclude_blank=True,
        )
        included = SequenceKDLoss(
            teacher_to_student_map=torch.tensor([6, 5, 4]),
            temperature=1.0,
            student_num_classes=7,
            teacher_blank=0,
            exclude_blank=False,
        )

        excluded_before = excluded(student_logits, teacher_logits, lengths, lengths)
        excluded_after = excluded(student_logits, changed_blank, lengths, lengths)
        included_before = included(student_logits, teacher_logits, lengths, lengths)
        included_after = included(student_logits, changed_blank, lengths, lengths)

        self.assertTrue(torch.allclose(excluded_before, excluded_after, atol=1e-7))
        self.assertFalse(torch.allclose(included_before, included_after, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
