import unittest
import subprocess
import sys
import tempfile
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
                evaluate_cslt.resolve_checkpoint_path(work_dir),
                dev_wer_path,
            )
            dev_wer_path.unlink()
            self.assertEqual(
                evaluate_cslt.resolve_checkpoint_path(work_dir),
                total_loss_path,
            )

    def test_explicit_checkpoint_name_overrides_default_preference(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            work_dir = Path(temp_dir)
            (work_dir / "best_model_by_dev_wer.pt").touch()

            self.assertEqual(
                evaluate_cslt.resolve_checkpoint_path(
                    work_dir,
                    checkpoint_name="epoch_3.pt",
                ),
                work_dir / "epoch_3.pt",
            )

    def test_cli_can_select_dev_wer_checkpoint(self):
        project_root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "src/student_model/evaluate_cslt.py", "--help"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--checkpoint_name", result.stdout)
        self.assertIn("--decoder", result.stdout)
        self.assertIn("--beam_width", result.stdout)
        self.assertIn("--lm_weight", result.stdout)
        self.assertIn("--skeleton_layout", result.stdout)
        self.assertIn("--skeleton_dir", result.stdout)
        self.assertIn("--hand42_skeleton_dir", result.stdout)
        self.assertIn("--ensemble_checkpoint", result.stdout)
        self.assertIn("--ensemble_weight", result.stdout)
        self.assertIn("--c2st_checkpoint", result.stdout)
        self.assertIn("--ctc_temperature", result.stdout)
        self.assertIn("--ctc_blank_bias", result.stdout)
        self.assertIn("--residual_scale", result.stdout)
        self.assertIn("c2st", result.stdout)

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
        self.assertEqual(encoder.bone_net.residual_scale, 0.25)
        self.assertEqual(encoder.motion_net.residual_scale, 0.25)

    def test_mphf_lite_config_is_detected_from_checkpoint_shape(self):
        config = evaluate_cslt.resolve_mphf_lite_config(
            checkpoint_state={
                "mphf_lite.input_projection.weight": torch.zeros(96, 768),
                "mphf_lite.residual_gate": torch.zeros(()),
            },
            run_metadata={"mphf_lite_part_dropout": 0.15},
        )

        self.assertTrue(config["enabled"])
        self.assertEqual(config["bottleneck_dim"], 96)
        self.assertEqual(config["part_dropout"], 0.15)

    def test_old_checkpoint_keeps_mphf_lite_disabled(self):
        config = evaluate_cslt.resolve_mphf_lite_config(
            checkpoint_state={"ctc_head.linear.weight": torch.zeros(2, 3)},
            run_metadata={},
        )

        self.assertFalse(config["enabled"])

    def test_ctc_calibration_applies_temperature_and_blank_bias(self):
        logits = torch.tensor([[[2.0, 1.0, 0.0]]])

        calibrated = evaluate_cslt.calibrate_ctc_logits(
            logits,
            blank_id=2,
            temperature=2.0,
            blank_bias=1.0,
        )

        torch.testing.assert_close(
            calibrated,
            torch.tensor([[[1.0, 0.5, 1.0]]]),
        )

    def test_ctc_calibration_rejects_non_positive_temperature(self):
        with self.assertRaisesRegex(ValueError, "temperature"):
            evaluate_cslt.calibrate_ctc_logits(
                torch.zeros(1, 1, 3),
                blank_id=2,
                temperature=0.0,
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
        self.assertEqual(
            config["skeleton_dir"],
            "processed/csl_daily/skeletons77",
        )
        self.assertEqual(config["expected_num_points"], 77)
        self.assertEqual(
            config["hand42_skeleton_dir"],
            "processed/csl_daily/skeletons",
        )

    def test_prepare_evaluation_input_does_not_require_teacher_data(self):
        self.assertTrue(
            hasattr(evaluate_cslt, "prepare_evaluation_input"),
            "evaluation must use an input helper independent of training-only teacher data",
        )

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

        self.assertEqual(len(prepared), 6)
        self.assertEqual(prepared[0].shape, (2, 3, 4, 21, 2))
        self.assertTrue(torch.equal(prepared[3], batch["input_lengths"]))
        self.assertTrue(torch.equal(prepared[4], batch["gloss_ids"]))
        self.assertTrue(torch.equal(prepared[5], batch["gloss_lengths"]))

    def test_prepare_evaluation_input_preserves_holistic77_graph(self):
        batch = {
            "joints": torch.zeros(1, 3, 4, 77, 1),
            "bones": torch.zeros(1, 3, 4, 77, 1),
            "motion": torch.zeros(1, 3, 4, 77, 1),
            "input_lengths": torch.tensor([4]),
            "gloss_ids": torch.tensor([[4]]),
            "gloss_lengths": torch.tensor([1]),
        }

        prepared = evaluate_cslt.prepare_evaluation_input(
            batch,
            torch.device("cpu"),
            skeleton_layout="holistic77",
        )

        self.assertEqual(tuple(prepared[0].shape), (1, 3, 4, 77, 1))
        self.assertIs(prepared[0], batch["joints"])

    def test_evaluate_model_returns_metrics_without_loading_a_checkpoint(self):
        self.assertTrue(
            hasattr(evaluate_cslt, "evaluate_model"),
            "training-time validation needs a reusable in-memory evaluator",
        )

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
            fp16=False,
            show_progress=False,
        )

        self.assertEqual(metrics["wer"], 0.0)
        self.assertEqual(metrics["num_sentences"], 1)
        self.assertTrue(model.training, "evaluation must restore the prior train/eval mode")

    def test_evaluate_model_can_use_full_c2st_conditional_decoder(self):
        class FeatureModel(nn.Module):
            def forward(self, joints, bones, motion):
                batch_size = joints.size(0)
                return {
                    "ctc_logits": torch.zeros(batch_size, 1, 9),
                    "encoder_feat": torch.zeros(batch_size, 1, 6),
                    "adapted_feat": torch.zeros(batch_size, 1, 8),
                }

        class FixedC2ST(nn.Module):
            def decode(
                self,
                *,
                local_features,
                global_features,
                visual_lengths,
                **kwargs,
            ):
                self.seen_lengths = visual_lengths.detach().cpu()
                return [[4] for _ in range(local_features.size(0))]

        batch = {
            "joints": torch.zeros(1, 3, 4, 42, 1),
            "bones": torch.zeros(1, 3, 4, 42, 1),
            "motion": torch.zeros(1, 3, 4, 42, 1),
            "input_lengths": torch.tensor([4]),
            "gloss_ids": torch.tensor([[4]]),
            "gloss_lengths": torch.tensor([1]),
        }
        model = FeatureModel().train()
        transducer = FixedC2ST().train()

        metrics = evaluate_cslt.evaluate_model(
            model=model,
            dataloader=[batch],
            device=torch.device("cpu"),
            id_to_gloss={4: "HELLO"},
            show_progress=False,
            decoder="c2st",
            decoder_options={"beam_width": 2, "token_top_k": 2},
            c2st_transducer=transducer,
        )

        self.assertEqual(metrics["wer"], 0.0)
        torch.testing.assert_close(
            transducer.seen_lengths,
            torch.tensor([1]),
        )
        self.assertTrue(model.training)
        self.assertTrue(transducer.training)

    def test_evaluate_model_dual_reports_ctc_and_c2st_from_one_forward(self):
        class FeatureModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.forward_calls = 0

            def forward(self, joints, bones, motion):
                self.forward_calls += 1
                batch_size = joints.size(0)
                logits = torch.full((batch_size, 1, 2005), -10.0)
                logits[:, 0, 4] = 10.0
                return {
                    "ctc_logits": logits,
                    "encoder_feat": torch.zeros(batch_size, 1, 6),
                    "adapted_feat": torch.zeros(batch_size, 1, 8),
                }

        class BlankC2ST(nn.Module):
            def decode(self, *, local_features, **_kwargs):
                return [[] for _ in range(local_features.size(0))]

        batch = {
            "joints": torch.zeros(1, 3, 4, 42, 1),
            "bones": torch.zeros(1, 3, 4, 42, 1),
            "motion": torch.zeros(1, 3, 4, 42, 1),
            "input_lengths": torch.tensor([4]),
            "gloss_ids": torch.tensor([[4]]),
            "gloss_lengths": torch.tensor([1]),
        }
        model = FeatureModel().train()

        metrics = evaluate_cslt.evaluate_model(
            model=model,
            dataloader=[batch],
            device=torch.device("cpu"),
            id_to_gloss={4: "HELLO"},
            show_progress=False,
            decoder="dual",
            decoder_options={"beam_width": 2, "token_top_k": 2},
            c2st_transducer=BlankC2ST(),
        )

        self.assertEqual(metrics["ctc"]["wer"], 0.0)
        self.assertEqual(metrics["c2st"]["wer"], 100.0)
        self.assertEqual(metrics["ctc"]["num_sentences"], 1)
        self.assertEqual(metrics["c2st"]["num_sentences"], 1)
        self.assertEqual(model.forward_calls, 1)

    def test_build_full_c2st_from_run_metadata_and_state(self):
        from src.student_model.architecture.c2st import (
            C2STContextualTransducer,
        )

        source = C2STContextualTransducer(
            local_visual_dim=768,
            global_visual_dim=1024,
            num_classes=2005,
            blank_id=2004,
            d_model=12,
            language_num_layers=1,
            dropout=0.0,
            calibration_beam_width=0,
            gloss_token_min_id=4,
        )
        metadata = {
            "c2st_type": "full",
            "c2st_d_model": 12,
            "c2st_language_num_layers": 1,
            "c2st_dropout": 0.0,
            "c2st_consistency_weight": 1.0,
            "c2st_sequence_calibration_weight": 1.0,
            "c2st_calibration_beam_width": 0,
            "c2st_calibration_token_top_k": 2,
            "c2st_max_target_length": 16,
            "c2st_gloss_token_min_id": 4,
        }

        loaded = evaluate_cslt.build_c2st_transducer(
            run_metadata=metadata,
            state_dict=source.state_dict(),
            device=torch.device("cpu"),
        )

        self.assertFalse(loaded.training)
        for key, value in source.state_dict().items():
            torch.testing.assert_close(value, loaded.state_dict()[key])

    def test_frame_logit_ensemble_combines_weighted_log_probabilities(self):
        class FixedLogitModel(nn.Module):
            def __init__(self, logits):
                super().__init__()
                self.register_buffer(
                    "fixed_logits",
                    torch.tensor(logits, dtype=torch.float32),
                )

            def forward(self, joints, bones, motion):
                batch_size = joints.size(0)
                return {
                    "ctc_logits": self.fixed_logits.expand(
                        batch_size, -1, -1
                    )
                }

        first = FixedLogitModel([[[2.0, 0.0, -1.0]]])
        second = FixedLogitModel([[[0.0, 2.0, -1.0]]])
        ensemble = evaluate_cslt.FrameLogitEnsemble(
            [first, second],
            weights=[0.75, 0.25],
        )
        inputs = torch.zeros(2, 3, 4, 42, 1)

        output = ensemble(inputs, inputs, inputs)["ctc_logits"]
        expected = (
            0.75 * torch.log_softmax(first.fixed_logits, dim=-1)
            + 0.25 * torch.log_softmax(second.fixed_logits, dim=-1)
        ).expand(2, -1, -1)

        self.assertTrue(torch.allclose(output, expected))

    def test_frame_logit_ensemble_rejects_weight_count_mismatch(self):
        with self.assertRaisesRegex(ValueError, "one weight per model"):
            evaluate_cslt.FrameLogitEnsemble(
                [nn.Identity(), nn.Identity()],
                weights=[1.0],
            )


if __name__ == "__main__":
    unittest.main()
