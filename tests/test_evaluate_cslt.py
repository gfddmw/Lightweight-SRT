import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from src.student_model import evaluate_cslt


class EvaluationInputTest(unittest.TestCase):
    def test_default_checkpoint_prefers_best_dev_wer_then_falls_back(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            work_dir = Path(temp_dir)
            total_loss_path = work_dir / "best_model.pt"
            dev_wer_path = work_dir / "best_model_by_dev_wer.pt"
            total_loss_path.touch()
            dev_wer_path.touch()
            self.assertEqual(
                evaluate_cslt.resolve_checkpoint_path(work_dir), dev_wer_path
            )
            dev_wer_path.unlink()
            self.assertEqual(
                evaluate_cslt.resolve_checkpoint_path(work_dir), total_loss_path
            )

    def test_cli_exposes_only_supported_ctc_decoders(self):
        project_root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "src/student_model/evaluate_cslt.py", "--help"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--decoder {greedy,beam}", result.stdout)
        self.assertIn("--ensemble_checkpoint", result.stdout)
        self.assertIn("--ctc_temperature", result.stdout)
        self.assertIn("--ctc_blank_bias", result.stdout)
        self.assertIn(
            "--holistic_parts {auto,hands,hands_body,hands_face,all}",
            result.stdout,
        )

    def test_residual_scale_is_applied_to_every_four_part_stream(self):
        from src.student_model.architecture.four_part_stgcn import (
            FourPartMultiStreamSTGCN,
        )

        encoder = FourPartMultiStreamSTGCN(
            num_class=5,
            in_channels=3,
            hand_channel_cfg=[2] * 10,
            auxiliary_channel_cfg=[2] * 10,
        )
        count = evaluate_cslt.set_holistic77_residual_scale(encoder, 0.25)
        self.assertEqual(count, 3)
        self.assertEqual(encoder.joint_net.residual_scale, 0.25)

    def test_holistic_part_mode_is_applied_to_every_four_part_stream(self):
        from src.student_model.architecture.four_part_stgcn import (
            FourPartMultiStreamSTGCN,
        )

        encoder = FourPartMultiStreamSTGCN(
            num_class=5,
            in_channels=3,
            hand_channel_cfg=[2] * 10,
            auxiliary_channel_cfg=[2] * 10,
        )
        count = evaluate_cslt.set_holistic77_part_mode(
            encoder,
            "hands_face",
        )

        self.assertEqual(count, 3)
        for stream_name in ("joint_net", "bone_net", "motion_net"):
            stream = getattr(encoder, stream_name)
            self.assertEqual(stream.body_scale, 0.0)
            self.assertEqual(stream.face_scale, 1.0)

    def test_auto_holistic_parts_uses_run_metadata(self):
        self.assertEqual(
            evaluate_cslt.resolve_holistic_parts_mode(
                requested_mode="auto",
                skeleton_layout="holistic77",
                run_metadata={"holistic_parts": "hands_body"},
            ),
            "hands_body",
        )
        self.assertEqual(
            evaluate_cslt.resolve_holistic_parts_mode(
                requested_mode="auto",
                skeleton_layout="holistic77",
                run_metadata=None,
            ),
            "all",
        )

    def test_hand42_rejects_non_default_holistic_parts(self):
        with self.assertRaisesRegex(ValueError, "holistic77"):
            evaluate_cslt.resolve_holistic_parts_mode(
                requested_mode="hands_face",
                skeleton_layout="hand42",
            )

    def test_ctc_calibration_applies_temperature_and_blank_bias(self):
        logits = torch.tensor([[[2.0, 1.0, 0.0]]])
        calibrated = evaluate_cslt.calibrate_ctc_logits(
            logits, blank_id=2, temperature=2.0, blank_bias=1.0
        )
        torch.testing.assert_close(
            calibrated, torch.tensor([[[1.0, 0.5, 1.0]]])
        )

    def test_skeleton_config_auto_uses_run_metadata(self):
        config = evaluate_cslt.resolve_skeleton_config(
            requested_layout="auto",
            requested_dir=None,
            requested_hand42_dir=None,
            run_metadata={
                "skeleton_layout": "holistic77",
                "skeleton_dir": "processed/csl_daily/skeletons77",
                "hand42_skeleton_dir": "processed/csl_daily/skeletons",
            },
        )
        self.assertEqual(config["layout"], "holistic77")
        self.assertEqual(config["expected_num_points"], 77)

    def test_prepare_evaluation_input_does_not_require_teacher_data(self):
        batch = {
            "joints": torch.zeros(2, 3, 4, 42, 1),
            "bones": torch.zeros(2, 3, 4, 42, 1),
            "motion": torch.zeros(2, 3, 4, 42, 1),
            "input_lengths": torch.tensor([4, 3]),
            "gloss_ids": torch.tensor([[4, 5], [6, 0]]),
            "gloss_lengths": torch.tensor([2, 1]),
        }
        prepared = evaluate_cslt.prepare_evaluation_input(
            batch, torch.device("cpu")
        )
        self.assertEqual(prepared[0].shape, (2, 3, 4, 21, 2))
        self.assertTrue(torch.equal(prepared[3], batch["input_lengths"]))

    def test_evaluate_model_returns_metrics_and_restores_mode(self):
        class OneTokenModel(nn.Module):
            def forward(self, joints, bones, motion):
                logits = torch.full((joints.size(0), 1, 2005), -10.0)
                logits[:, 0, 4] = 10.0
                return {"ctc_logits": logits}

        batch = {
            "joints": torch.zeros(1, 3, 4, 42, 1),
            "bones": torch.zeros(1, 3, 4, 42, 1),
            "motion": torch.zeros(1, 3, 4, 42, 1),
            "input_lengths": torch.tensor([4]),
            "gloss_ids": torch.tensor([[4]]),
            "gloss_lengths": torch.tensor([1]),
        }
        model = OneTokenModel().train()
        metrics = evaluate_cslt.evaluate_model(
            model=model,
            dataloader=[batch],
            device=torch.device("cpu"),
            id_to_gloss={4: "HELLO"},
            show_progress=False,
        )
        self.assertEqual(metrics["wer"], 0.0)
        self.assertTrue(model.training)

    def test_frame_logit_ensemble_combines_weighted_log_probabilities(self):
        class FixedLogitModel(nn.Module):
            def __init__(self, logits):
                super().__init__()
                self.register_buffer(
                    "fixed_logits", torch.tensor(logits, dtype=torch.float32)
                )

            def forward(self, joints, bones, motion):
                return {
                    "ctc_logits": self.fixed_logits.expand(
                        joints.size(0), -1, -1
                    )
                }

        first = FixedLogitModel([[[2.0, 0.0, -1.0]]])
        second = FixedLogitModel([[[0.0, 2.0, -1.0]]])
        ensemble = evaluate_cslt.FrameLogitEnsemble(
            [first, second], weights=[0.75, 0.25]
        )
        inputs = torch.zeros(2, 3, 4, 42, 1)
        output = ensemble(inputs, inputs, inputs)["ctc_logits"]
        expected = (
            0.75 * torch.log_softmax(first.fixed_logits, dim=-1)
            + 0.25 * torch.log_softmax(second.fixed_logits, dim=-1)
        ).expand(2, -1, -1)
        self.assertTrue(torch.allclose(output, expected))


if __name__ == "__main__":
    unittest.main()
