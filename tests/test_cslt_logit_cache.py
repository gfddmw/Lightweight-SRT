import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from src.student_model.tools.cslt_logit_cache import (
    CACHE_SCHEMA_VERSION,
    cache_matches_checkpoint,
    extract_model_state_dict,
    load_logit_cache,
    save_logit_cache,
    trim_valid_log_probabilities,
)


class CSLTLogitCacheTests(unittest.TestCase):
    def test_extract_model_state_dict_accepts_nested_epoch_checkpoint(self):
        state = {"weight": torch.tensor([1.0])}

        result = extract_model_state_dict(
            {"epoch": 3, "model_state_dict": state}
        )

        self.assertIs(result, state)

    def test_extract_model_state_dict_accepts_plain_state_dict(self):
        state = {
            "weight": torch.tensor([1.0]),
            "counter": torch.tensor(2),
        }

        result = extract_model_state_dict(state)

        self.assertIs(result, state)

    def test_extract_model_state_dict_rejects_non_tensor_mapping(self):
        with self.assertRaisesRegex(ValueError, "state_dict"):
            extract_model_state_dict({"epoch": 3})

    def test_trim_valid_log_probabilities_uses_model_stride(self):
        logits = torch.randn(2, 5, 4)
        input_lengths = torch.tensor([9, 16])

        result = trim_valid_log_probabilities(logits, input_lengths)

        self.assertEqual([tuple(value.shape) for value in result], [(3, 4), (4, 4)])
        self.assertEqual(result[0].dtype, torch.float16)
        torch.testing.assert_close(
            result[0].float().logsumexp(dim=-1),
            torch.zeros(3),
            atol=2e-3,
            rtol=0,
        )

    def test_cache_round_trip_is_atomic_and_keeps_schema(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "model.pt"
            torch.save({"weight": torch.tensor([1.0])}, checkpoint)
            output = Path(temp_dir) / "cache.pt"
            payload = {
                "schema_version": CACHE_SCHEMA_VERSION,
                "checkpoint_path": str(checkpoint.resolve()),
                "checkpoint_sha256": "",
                "blank_id": 2,
                "num_classes": 3,
                "references": [[0]],
                "log_probs": [torch.zeros(1, 3, dtype=torch.float16)],
            }

            save_logit_cache(payload, output)
            loaded = load_logit_cache(output)

            self.assertEqual(
                loaded["schema_version"],
                CACHE_SCHEMA_VERSION,
            )
            self.assertFalse(output.with_suffix(".pt.tmp").exists())

    def test_cache_match_uses_checkpoint_sha256(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "model.pt"
            torch.save({"weight": torch.tensor([1.0])}, checkpoint)
            output = Path(temp_dir) / "cache.pt"
            payload = {
                "schema_version": CACHE_SCHEMA_VERSION,
                "checkpoint_path": str(checkpoint.resolve()),
                "checkpoint_sha256": "",
                "blank_id": 2,
                "num_classes": 3,
                "references": [],
                "log_probs": [],
            }
            save_logit_cache(payload, output)

            self.assertFalse(cache_matches_checkpoint(output, checkpoint))

    def test_cli_exposes_checkpoint_and_output_arguments(self):
        project_root = Path(__file__).resolve().parents[1]

        result = subprocess.run(
            [
                sys.executable,
                "scripts/cache_search_cslt_ensemble.py",
                "--help",
            ],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("--checkpoint", result.stdout)
        self.assertIn("--output-dir", result.stdout)
        self.assertIn("--batch-size", result.stdout)
        self.assertIn("--skeleton-layout", result.stdout)
        self.assertIn("--hand42-skeleton-dir", result.stdout)
        self.assertIn("--residual-scale", result.stdout)

    def test_cache_model_builder_applies_holistic_residual_scale(self):
        from scripts.cache_search_cslt_ensemble import build_model

        model = build_model(
            skeleton_layout="holistic77",
            residual_scale=0.25,
        )

        self.assertEqual(model.encoder.joint_net.residual_scale, 0.25)
        self.assertEqual(model.encoder.bone_net.residual_scale, 0.25)
        self.assertEqual(model.encoder.motion_net.residual_scale, 0.25)


if __name__ == "__main__":
    unittest.main()
