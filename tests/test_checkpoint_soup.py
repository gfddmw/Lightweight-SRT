import unittest

import torch

from src.common.checkpoint_soup import interpolate_state_dicts


class CheckpointSoupTest(unittest.TestCase):
    def test_interpolates_floating_tensors_and_preserves_equal_integer_buffers(self):
        baseline = {
            "weight": torch.tensor([0.0, 4.0]),
            "num_batches_tracked": torch.tensor(10, dtype=torch.long),
        }
        candidate = {
            "weight": torch.tensor([4.0, 0.0]),
            "num_batches_tracked": torch.tensor(10, dtype=torch.long),
        }

        result = interpolate_state_dicts(baseline, candidate, alpha=0.25)

        torch.testing.assert_close(result["weight"], torch.tensor([1.0, 3.0]))
        self.assertEqual(result["num_batches_tracked"].item(), 10)
        self.assertIsNot(result["weight"], baseline["weight"])

    def test_rejects_incompatible_keys_shapes_and_integer_buffers(self):
        with self.assertRaisesRegex(ValueError, "keys"):
            interpolate_state_dicts(
                {"a": torch.zeros(1)},
                {"b": torch.zeros(1)},
                alpha=0.25,
            )
        with self.assertRaisesRegex(ValueError, "shape"):
            interpolate_state_dicts(
                {"a": torch.zeros(1)},
                {"a": torch.zeros(2)},
                alpha=0.25,
            )
        with self.assertRaisesRegex(ValueError, "non-floating"):
            interpolate_state_dicts(
                {"a": torch.tensor(1, dtype=torch.long)},
                {"a": torch.tensor(2, dtype=torch.long)},
                alpha=0.25,
            )

    def test_rejects_alpha_outside_closed_unit_interval(self):
        state = {"a": torch.zeros(1)}
        with self.assertRaisesRegex(ValueError, "alpha"):
            interpolate_state_dicts(state, state, alpha=-0.1)
        with self.assertRaisesRegex(ValueError, "alpha"):
            interpolate_state_dicts(state, state, alpha=1.1)
