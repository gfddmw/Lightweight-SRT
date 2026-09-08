from pathlib import Path
import subprocess
import sys
import unittest

import torch

from src.common.checkpoint_soup_search import (
    generate_local_simplex_grid,
    generate_simplex_grid,
    search_candidates,
    weighted_average_state_dicts,
)


class CheckpointSoupSearchTests(unittest.TestCase):
    def test_generate_simplex_grid_covers_all_half_step_weights(self):
        weights = generate_simplex_grid(step=0.5, dimensions=3)

        self.assertEqual(
            weights,
            [
                (0.0, 0.0, 1.0),
                (0.0, 0.5, 0.5),
                (0.0, 1.0, 0.0),
                (0.5, 0.0, 0.5),
                (0.5, 0.5, 0.0),
                (1.0, 0.0, 0.0),
            ],
        )

    def test_generate_local_simplex_grid_stays_near_center(self):
        center = (0.5, 0.3, 0.2)

        weights = generate_local_simplex_grid(
            center=center,
            step=0.05,
            radius=0.1,
        )

        self.assertIn(center, weights)
        self.assertTrue(weights)
        for candidate in weights:
            self.assertAlmostEqual(sum(candidate), 1.0)
            self.assertLessEqual(
                max(abs(value - origin) for value, origin in zip(candidate, center)),
                0.1 + 1e-12,
            )

    def test_weighted_average_state_dicts_averages_float_tensors(self):
        first = {
            "weight": torch.tensor([0.0, 2.0]),
            "counter": torch.tensor(3, dtype=torch.int64),
        }
        second = {
            "weight": torch.tensor([4.0, 6.0]),
            "counter": torch.tensor(3, dtype=torch.int64),
        }

        result = weighted_average_state_dicts(
            [first, second],
            weights=[0.25, 0.75],
        )

        torch.testing.assert_close(
            result["weight"],
            torch.tensor([3.0, 5.0]),
        )
        self.assertEqual(result["counter"].item(), 3)

    def test_weighted_average_state_dicts_rejects_different_integer_buffers(self):
        first = {"counter": torch.tensor(1, dtype=torch.int64)}
        second = {"counter": torch.tensor(2, dtype=torch.int64)}

        with self.assertRaisesRegex(ValueError, "non-floating"):
            weighted_average_state_dicts(
                [first, second],
                weights=[0.5, 0.5],
            )

    def test_weighted_average_state_dicts_copies_bn_counter_from_largest_source(self):
        first = {
            "layer.num_batches_tracked": torch.tensor(10, dtype=torch.int64),
        }
        second = {
            "layer.num_batches_tracked": torch.tensor(20, dtype=torch.int64),
        }

        result = weighted_average_state_dicts(
            [first, second],
            weights=[0.25, 0.75],
        )

        self.assertEqual(result["layer.num_batches_tracked"].item(), 20)

    def test_search_candidates_selects_lowest_wer_and_reuses_results(self):
        states = [
            {"weight": torch.tensor([0.0])},
            {"weight": torch.tensor([10.0])},
        ]
        candidates = [(1.0, 0.0), (0.5, 0.5), (0.0, 1.0)]
        evaluated = []

        def evaluate(state_dict, weights):
            evaluated.append(tuple(weights))
            return {
                "wer": abs(state_dict["weight"].item() - 5.0),
                "bleu_4": 0.0,
                "rouge_l": 0.0,
            }

        results, best = search_candidates(
            state_dicts=states,
            candidates=candidates,
            evaluate_fn=evaluate,
            previous_results=[
                {
                    "weights": [1.0, 0.0],
                    "wer": 5.0,
                    "bleu_4": 0.0,
                    "rouge_l": 0.0,
                }
            ],
        )

        self.assertEqual(evaluated, [(0.5, 0.5), (0.0, 1.0)])
        self.assertEqual(len(results), 3)
        self.assertEqual(best["weights"], [0.5, 0.5])
        self.assertEqual(best["wer"], 0.0)

    def test_search_cli_exposes_three_source_checkpoints(self):
        project_root = Path(__file__).resolve().parents[1]
        script = project_root / "scripts" / "search_cslt_checkpoint_soup.py"

        result = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("--logits-checkpoint", result.stdout)
        self.assertIn("--hint-checkpoint", result.stdout)
        self.assertIn("--aux-checkpoint", result.stdout)
        self.assertIn("--canonical-top-k", result.stdout)
        self.assertIn("--canonical-batch-size", result.stdout)


if __name__ == "__main__":
    unittest.main()
