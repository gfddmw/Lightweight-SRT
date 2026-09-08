import subprocess
import sys
import unittest
from pathlib import Path

import torch

from src.student_model.architecture import cslt_model
from src.student_model import evaluate_cslt


class ResidualMultiScaleTemporalAdapterTest(unittest.TestCase):
    def test_preserves_sequence_length_and_backpropagates_finite_gradients(self):
        self.assertTrue(
            hasattr(cslt_model, "ResidualMultiScaleTemporalAdapter"),
            "the residual multi-scale adapter must be implemented",
        )
        adapter = cslt_model.ResidualMultiScaleTemporalAdapter(
            input_channels=4,
            output_channels=8,
            bottleneck_channels=4,
            dropout=0.1,
        )
        inputs = torch.randn(2, 11, 4, requires_grad=True)

        outputs = adapter(inputs)

        self.assertEqual(outputs.shape, (2, 11, 8))
        self.assertEqual(
            [block.depthwise.dilation[0] for block in adapter.blocks],
            [1, 2, 4],
        )
        outputs.square().mean().backward()
        self.assertIsNotNone(inputs.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all())
        self.assertGreater(inputs.grad.abs().sum().item(), 0.0)

    def test_cslt_model_selects_new_adapter_without_changing_legacy_default(self):
        class DummyEncoder(torch.nn.Module):
            def forward(self, joints, bones, motion, return_sequence=False):
                return joints

        legacy = cslt_model.CSLTModel(
            encoder=DummyEncoder(),
            in_channels=4,
            out_channels=8,
            num_classes=5,
        )
        residual = cslt_model.CSLTModel(
            encoder=DummyEncoder(),
            in_channels=4,
            out_channels=8,
            num_classes=5,
            temporal_adapter_type="residual_multiscale",
            temporal_adapter_bottleneck_channels=4,
            temporal_adapter_dropout=0.2,
        )

        self.assertIsInstance(legacy.temporal_adapter, cslt_model.TemporalAdapter)
        self.assertIsInstance(
            residual.temporal_adapter,
            cslt_model.ResidualMultiScaleTemporalAdapter,
        )
        outputs = residual(
            torch.randn(2, 7, 4),
            torch.randn(2, 7, 4),
            torch.randn(2, 7, 4),
        )
        self.assertEqual(outputs["ctc_logits"].shape, (2, 7, 5))


class TemporalAdapterCheckpointDetectionTest(unittest.TestCase):
    def test_detects_residual_adapter_and_bottleneck_width_from_state_dict(self):
        adapter = cslt_model.ResidualMultiScaleTemporalAdapter(
            input_channels=4,
            output_channels=8,
            bottleneck_channels=3,
            dropout=0.1,
        )
        state_dict = {
            f"temporal_adapter.{key}": value
            for key, value in adapter.state_dict().items()
        }

        config = evaluate_cslt.resolve_temporal_adapter_config(
            requested_type="auto",
            checkpoint_state=state_dict,
            run_metadata={"temporal_adapter_dropout": 0.25},
        )

        self.assertEqual(config["type"], "residual_multiscale")
        self.assertEqual(config["bottleneck_channels"], 3)
        self.assertEqual(config["dropout"], 0.25)

    def test_old_checkpoint_defaults_to_legacy_adapter(self):
        state_dict = {
            "temporal_adapter.conv.weight": torch.randn(8, 4, 5),
        }

        config = evaluate_cslt.resolve_temporal_adapter_config(
            requested_type="auto",
            checkpoint_state=state_dict,
            run_metadata=None,
        )

        self.assertEqual(config["type"], "legacy")


class TemporalAdapterCLITest(unittest.TestCase):
    def test_training_and_evaluation_expose_adapter_controls(self):
        project_root = Path(__file__).resolve().parents[1]
        for script in (
            "src/student_model/train_cslt.py",
            "src/student_model/evaluate_cslt.py",
        ):
            result = subprocess.run(
                [sys.executable, script, "--help"],
                cwd=project_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--temporal_adapter", result.stdout)
            self.assertIn("--temporal_adapter_dropout", result.stdout)
            self.assertIn("--temporal_adapter_bottleneck", result.stdout)
            self.assertIn("residual_multiscale", result.stdout)


if __name__ == "__main__":
    unittest.main()
