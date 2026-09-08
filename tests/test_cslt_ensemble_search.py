import unittest
import subprocess
import sys
from pathlib import Path

import torch

from src.student_model.tools.cslt_ensemble_search import (
    calibrate_log_probabilities,
    evaluate_beam_candidate,
    evaluate_greedy_candidate,
    fuse_log_probabilities,
    generate_simplex_weight_candidates,
    greedy_ctc_decode,
    normalize_weights,
    select_best_record,
    validate_cache_compatibility,
)


class CSLTEnsembleSearchTests(unittest.TestCase):
    def test_normalize_weights_returns_unit_sum(self):
        result = normalize_weights([1.0, 3.0])

        torch.testing.assert_close(
            result,
            torch.tensor([0.25, 0.75]),
        )

    def test_normalize_weights_rejects_negative_or_zero_total(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            normalize_weights([1.0, -1.0])
        with self.assertRaisesRegex(ValueError, "positive"):
            normalize_weights([0.0, 0.0])

    def test_fuse_log_probabilities_uses_normalized_weights(self):
        members = torch.tensor(
            [
                [[-0.1, -2.0, -4.0]],
                [[-2.0, -0.2, -4.0]],
            ]
        )

        fused = fuse_log_probabilities(members, [3.0, 1.0])

        expected = 0.75 * members[0] + 0.25 * members[1]
        torch.testing.assert_close(fused, expected)

    def test_calibration_blank_bias_can_change_blank_preference(self):
        log_probs = torch.tensor([[-0.1, -1.0, -0.2]])

        calibrated = calibrate_log_probabilities(
            log_probs,
            blank_id=2,
            blank_bias=1.0,
            temperature=1.0,
        )

        self.assertEqual(int(calibrated.argmax(dim=-1).item()), 2)
        torch.testing.assert_close(
            calibrated.logsumexp(dim=-1),
            torch.zeros(1),
        )

    def test_calibration_rejects_non_positive_temperature(self):
        with self.assertRaisesRegex(ValueError, "temperature"):
            calibrate_log_probabilities(
                torch.zeros(1, 3),
                blank_id=2,
                temperature=0.0,
            )

    def test_greedy_ctc_decode_collapses_repeats_and_blank(self):
        log_probs = torch.full((7, 4), -10.0)
        path = [0, 0, 3, 0, 1, 1, 3]
        for frame, token in enumerate(path):
            log_probs[frame, token] = 10.0

        decoded = greedy_ctc_decode(log_probs, blank_id=3)

        self.assertEqual(decoded, [0, 0, 1])

    def test_cache_compatibility_rejects_reference_mismatch(self):
        first = {
            "schema_version": 1,
            "blank_id": 2,
            "num_classes": 3,
            "references": [[0]],
            "log_probs": [torch.zeros(1, 3)],
        }
        second = {
            **first,
            "references": [[1]],
        }

        with self.assertRaisesRegex(ValueError, "references"):
            validate_cache_compatibility([first, second])

    def test_evaluate_greedy_candidate_returns_zero_wer(self):
        cache_one = {
            "schema_version": 1,
            "blank_id": 2,
            "num_classes": 3,
            "references": [[0, 1]],
            "log_probs": [
                torch.tensor(
                    [
                        [0.0, -5.0, -5.0],
                        [-5.0, -5.0, 0.0],
                        [-5.0, 0.0, -5.0],
                    ],
                    dtype=torch.float16,
                )
            ],
        }
        cache_two = {
            **cache_one,
            "log_probs": [
                torch.tensor(
                    [
                        [0.0, -4.0, -5.0],
                        [-5.0, -5.0, 0.0],
                        [-4.0, 0.0, -5.0],
                    ],
                    dtype=torch.float16,
                )
            ],
        }

        metrics = evaluate_greedy_candidate(
            [cache_one, cache_two],
            weights=[0.5, 0.5],
            id_to_gloss={0: "A", 1: "B"},
        )

        self.assertEqual(metrics["wer"], 0.0)
        self.assertEqual(metrics["num_sentences"], 1)

    def test_generate_simplex_weight_candidates_is_deterministic(self):
        candidates = generate_simplex_weight_candidates(
            member_count=2,
            step=0.5,
        )

        self.assertEqual(
            candidates,
            [(0.0, 1.0), (0.5, 0.5), (1.0, 0.0)],
        )

    def test_select_best_record_breaks_wer_ties_with_bleu_then_rouge(self):
        records = [
            {"wer": 10.0, "bleu_4": 20.0, "rouge_l": 40.0},
            {"wer": 10.0, "bleu_4": 21.0, "rouge_l": 39.0},
            {"wer": 11.0, "bleu_4": 99.0, "rouge_l": 99.0},
        ]

        best = select_best_record(records)

        self.assertIs(best, records[1])

    def test_evaluate_beam_candidate_decodes_cached_scores(self):
        cache = {
            "schema_version": 1,
            "blank_id": 2,
            "num_classes": 3,
            "references": [[0, 1]],
            "log_probs": [
                torch.tensor(
                    [
                        [0.0, -5.0, -5.0],
                        [-5.0, -5.0, 0.0],
                        [-5.0, 0.0, -5.0],
                    ],
                    dtype=torch.float16,
                )
            ],
        }

        metrics = evaluate_beam_candidate(
            [cache],
            weights=[1.0],
            id_to_gloss={0: "A", 1: "B"},
            beam_width=3,
            token_top_k=3,
        )

        self.assertEqual(metrics["wer"], 0.0)

    def test_cached_search_cli_exposes_manifest_and_target(self):
        project_root = Path(__file__).resolve().parents[1]

        result = subprocess.run(
            [
                sys.executable,
                "scripts/search_cached_cslt_ensemble.py",
                "--help",
            ],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("--cache-manifest", result.stdout)
        self.assertIn("--target-wer", result.stdout)
        self.assertIn("--max-members", result.stdout)

    def test_decoder_refine_cli_exposes_ensemble_and_top_k(self):
        project_root = Path(__file__).resolve().parents[1]

        result = subprocess.run(
            [
                sys.executable,
                "scripts/refine_cached_cslt_decoder.py",
                "--help",
            ],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("--cache-manifest", result.stdout)
        self.assertIn("--ensemble-config", result.stdout)
        self.assertIn("--beam-top-n", result.stdout)

    def test_local_residual_decoder_search_exposes_exact_grid_controls(self):
        project_root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [
                sys.executable,
                "scripts/search_cached_cslt_residual_decoder.py",
                "--help",
            ],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("--temperatures", result.stdout)
        self.assertIn("--blank-biases", result.stdout)
        self.assertIn("--beam-width", result.stdout)
        self.assertIn("--token-top-k", result.stdout)


if __name__ == "__main__":
    unittest.main()
