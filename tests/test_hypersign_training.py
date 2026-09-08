import unittest

import torch

from src.student_model.architecture.hypersign_training import (
    compute_uncertainty_aware_collaborative_distillation,
)


class HyperSignCollaborativeDistillationTest(unittest.TestCase):
    def test_identical_heads_have_zero_collaborative_loss(self):
        logits = torch.randn(2, 4, 6)
        result = compute_uncertainty_aware_collaborative_distillation(
            {"fused": logits, "body": logits.clone(), "hand": logits.clone()},
            valid_lengths=torch.tensor([4, 3]),
        )

        self.assertLess(abs(result["loss"].item()), 1e-6)

    def test_low_entropy_head_receives_larger_consensus_weight(self):
        confident = torch.tensor([[[8.0, -4.0, -4.0]]] * 2)
        uncertain = torch.zeros_like(confident)
        result = compute_uncertainty_aware_collaborative_distillation(
            {"confident": confident, "uncertain": uncertain},
            valid_lengths=torch.tensor([1, 1]),
        )

        weights = result["mean_confidence_weights"]
        self.assertGreater(weights["confident"].item(), weights["uncertain"].item())
        self.assertAlmostEqual(
            sum(value.item() for value in weights.values()),
            1.0,
            places=6,
        )

    def test_padding_is_excluded_from_loss(self):
        first = torch.randn(2, 4, 5)
        second = torch.randn(2, 4, 5)
        lengths = torch.tensor([4, 2])
        original = compute_uncertainty_aware_collaborative_distillation(
            {"first": first, "second": second},
            lengths,
        )["loss"]
        changed = second.clone()
        changed[1, 2:] = 1000.0 * torch.randn_like(changed[1, 2:])
        updated = compute_uncertainty_aware_collaborative_distillation(
            {"first": first, "second": changed},
            lengths,
        )["loss"]

        torch.testing.assert_close(original, updated)

    def test_collaborative_loss_backpropagates_to_every_student_head(self):
        heads = {
            name: torch.randn(2, 3, 4, requires_grad=True)
            for name in ("fused", "body", "face")
        }
        result = compute_uncertainty_aware_collaborative_distillation(
            heads,
            valid_lengths=torch.tensor([3, 2]),
        )
        result["loss"].backward()

        for logits in heads.values():
            self.assertIsNotNone(logits.grad)
            self.assertGreater(logits.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
