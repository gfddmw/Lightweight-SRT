import unittest

import torch
import torch.nn as nn

from src.student_model.architecture import logit_loss
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.logit_loss import MultiTaskLoss


class MultiBranchFeatureOutputTest(unittest.TestCase):
    def test_cslt_model_exposes_named_branch_sequences(self):
        class DummyBranchEncoder(nn.Module):
            def forward_stream_features(self, joints, bones, motion):
                return {
                    "joint": joints,
                    "bone": bones,
                    "motion": motion,
                }

        model = CSLTModel(
            encoder=DummyBranchEncoder(),
            in_channels=6,
            out_channels=8,
            num_classes=5,
        )
        joint = torch.randn(2, 4, 2)
        bone = torch.randn(2, 4, 2)
        motion = torch.randn(2, 4, 2)

        outputs = model(joint, bone, motion)

        self.assertEqual(
            set(outputs["branch_features"]),
            {"joint", "bone", "motion"},
        )
        self.assertIs(outputs["branch_features"]["joint"], joint)
        self.assertIs(outputs["branch_features"]["bone"], bone)
        self.assertIs(outputs["branch_features"]["motion"], motion)
        self.assertEqual(outputs["encoder_feat"].shape, (2, 4, 6))
        torch.testing.assert_close(
            outputs["encoder_feat"],
            torch.cat([joint, bone, motion], dim=-1),
        )


class MultiBranchFeatureKDLossTest(unittest.TestCase):
    @staticmethod
    def _branches(requires_grad=True):
        return {
            name: torch.randn(2, 5, 2, requires_grad=requires_grad)
            for name in ("joint", "bone", "motion")
        }

    def test_three_projectors_receive_independent_gradients(self):
        objective = logit_loss.MultiBranchFeatureKDLoss(
            branch_dim=2,
            teacher_dim=4,
            projector_hidden_dim=3,
        )
        branches = self._branches()

        result = objective(
            branches,
            torch.randn(2, 3, 4),
            torch.tensor([5, 4]),
            torch.tensor([3, 2]),
        )

        self.assertEqual(
            set(result),
            {"total", "joint", "bone", "motion"},
        )
        torch.testing.assert_close(
            result["total"],
            torch.stack(
                [result["joint"], result["bone"], result["motion"]]
            ).mean(),
        )
        result["total"].backward()
        for name, features in branches.items():
            self.assertIsNotNone(features.grad, name)
            self.assertGreater(features.grad.abs().sum().item(), 0.0, name)
            projector = objective.projectors[name]
            self.assertIsNotNone(projector.output.weight.grad, name)
            self.assertGreater(
                projector.output.weight.grad.abs().sum().item(),
                0.0,
                name,
            )

    def test_rejects_missing_or_extra_branch_names(self):
        objective = logit_loss.MultiBranchFeatureKDLoss(
            branch_dim=2,
            teacher_dim=4,
            projector_hidden_dim=3,
        )
        teacher = torch.randn(2, 3, 4)
        student_lengths = torch.tensor([5, 4])
        teacher_lengths = torch.tensor([3, 2])

        missing = self._branches(requires_grad=False)
        del missing["motion"]
        with self.assertRaisesRegex(ValueError, "branch names"):
            objective(
                missing,
                teacher,
                student_lengths,
                teacher_lengths,
            )

        extra = self._branches(requires_grad=False)
        extra["face"] = torch.randn(2, 5, 2)
        with self.assertRaisesRegex(ValueError, "branch names"):
            objective(
                extra,
                teacher,
                student_lengths,
                teacher_lengths,
            )

    def test_multitask_loss_reports_each_branch_component(self):
        objective = MultiTaskLoss(
            ctc_weight=1.0,
            kd_weight=0.0,
            feature_kd_weight=0.005,
            feature_kd_loss="multi_branch_cosine",
            feature_kd_student_dim=2,
            feature_kd_teacher_dim=4,
            feature_kd_projector_hidden_dim=3,
            ctc_blank=4,
        )

        losses = objective(
            student_logits=torch.randn(2, 5, 5, requires_grad=True),
            teacher_logits=None,
            student_features=self._branches(),
            teacher_features=torch.randn(2, 3, 4),
            gloss_ids=torch.tensor([[1], [2]]),
            student_lengths=torch.tensor([5, 4]),
            teacher_lengths=torch.tensor([3, 2]),
            gloss_lengths=torch.tensor([1, 1]),
        )

        self.assertIn("feature_kd", losses)
        for name in ("joint", "bone", "motion"):
            self.assertIn(f"branch_feature_kd_{name}", losses)
        torch.testing.assert_close(
            losses["total"],
            losses["ctc"] + 0.005 * losses["feature_kd"],
        )


class MultiBranchMDAFeatureKDLossTest(unittest.TestCase):
    def test_uses_one_linear_relu_projector_per_branch(self):
        objective = logit_loss.MultiBranchMDAFeatureKDLoss(
            branch_dim=2,
            teacher_dim=4,
        )

        self.assertEqual(
            set(objective.projectors),
            {"joint", "bone", "motion"},
        )
        for projector in objective.projectors.values():
            self.assertEqual(
                sum(isinstance(module, nn.Linear) for module in projector.modules()),
                1,
            )
            self.assertEqual(
                sum(isinstance(module, nn.ReLU) for module in projector.modules()),
                1,
            )

    def test_averages_projected_branches_before_direction_alignment(self):
        objective = logit_loss.MultiBranchMDAFeatureKDLoss(
            branch_dim=1,
            teacher_dim=2,
        )
        projector_weights = {
            "joint": torch.tensor([[1.0], [0.0]]),
            "bone": torch.tensor([[0.0], [1.0]]),
            "motion": torch.tensor([[1.0], [1.0]]),
        }
        with torch.no_grad():
            for name, weight in projector_weights.items():
                objective.projectors[name][0].weight.copy_(weight)

        branches = {
            name: torch.ones(1, 1, 1, requires_grad=True)
            for name in ("joint", "bone", "motion")
        }
        teacher = torch.tensor([[[1.0, 2.0]]])
        lengths = torch.tensor([1])
        result = objective(branches, teacher, lengths, lengths)

        projected = [
            objective.projectors[name](branches[name])
            for name in objective.branch_names
        ]
        expected = objective.objective(
            torch.stack(projected, dim=0).mean(dim=0),
            teacher,
            lengths,
            lengths,
        )
        torch.testing.assert_close(result["total"], expected)
        self.assertGreater(
            torch.stack([result[name] for name in objective.branch_names])
            .mean()
            .item(),
            result["total"].item(),
        )

        result["total"].backward()
        for name in objective.branch_names:
            self.assertGreater(branches[name].grad.abs().sum().item(), 0.0)
            self.assertGreater(
                objective.projectors[name][0].weight.grad.abs().sum().item(),
                0.0,
            )

    def test_multitask_loss_accepts_multi_branch_mda(self):
        objective = MultiTaskLoss(
            ctc_weight=1.0,
            kd_weight=0.0,
            feature_kd_weight=0.005,
            feature_kd_loss="multi_branch_mda",
            feature_kd_student_dim=2,
            feature_kd_teacher_dim=4,
            ctc_blank=4,
        )
        branches = {
            name: torch.randn(2, 5, 2, requires_grad=True)
            for name in ("joint", "bone", "motion")
        }

        losses = objective(
            student_logits=torch.randn(2, 5, 5, requires_grad=True),
            teacher_logits=None,
            student_features=branches,
            teacher_features=torch.randn(2, 3, 4),
            gloss_ids=torch.tensor([[1], [2]]),
            student_lengths=torch.tensor([5, 4]),
            teacher_lengths=torch.tensor([3, 2]),
            gloss_lengths=torch.tensor([1, 1]),
        )

        self.assertIn("feature_kd", losses)
        for name in ("joint", "bone", "motion"):
            self.assertIn(f"branch_feature_kd_{name}", losses)


class MultiBranchQualityWeightedMDAFeatureKDLossTest(unittest.TestCase):
    def test_detached_quality_weights_downweight_the_worst_branch(self):
        objective = logit_loss.MultiBranchQualityWeightedMDAFeatureKDLoss(
            branch_dim=1,
            teacher_dim=2,
            temperature=0.5,
        )
        projector_weights = {
            "joint": torch.tensor([[1.0], [0.0]]),
            "bone": torch.tensor([[1.0], [1.0]]),
            "motion": torch.tensor([[0.0], [1.0]]),
        }
        with torch.no_grad():
            for name, weight in projector_weights.items():
                objective.projectors[name][0].weight.copy_(weight)

        branches = {
            name: torch.ones(1, 1, 1, requires_grad=True)
            for name in objective.branch_names
        }
        teacher = torch.tensor([[[1.0, 0.0]]])
        lengths = torch.tensor([1])

        result = objective(branches, teacher, lengths, lengths)
        weights = torch.stack(
            [result[f"weight_{name}"] for name in objective.branch_names]
        )

        torch.testing.assert_close(weights.sum(), torch.tensor(1.0))
        self.assertGreater(
            result["weight_joint"].item(),
            result["weight_bone"].item(),
        )
        self.assertGreater(
            result["weight_bone"].item(),
            result["weight_motion"].item(),
        )
        self.assertFalse(weights.requires_grad)

        projected = {
            name: objective.projectors[name](branches[name])
            for name in objective.branch_names
        }
        expected_fused = sum(
            result[f"weight_{name}"] * projected[name]
            for name in objective.branch_names
        )
        expected = objective.objective(
            expected_fused,
            teacher,
            lengths,
            lengths,
        )
        torch.testing.assert_close(result["total"], expected)

        result["total"].backward()
        for name in objective.branch_names:
            self.assertGreater(branches[name].grad.abs().sum().item(), 0.0)

    def test_multitask_loss_reports_quality_weights(self):
        objective = MultiTaskLoss(
            ctc_weight=1.0,
            kd_weight=0.0,
            feature_kd_weight=0.05,
            feature_kd_loss="multi_branch_quality_mda",
            feature_kd_student_dim=2,
            feature_kd_teacher_dim=4,
            feature_kd_branch_temperature=0.2,
            ctc_blank=4,
        )
        branches = {
            name: torch.randn(2, 5, 2, requires_grad=True)
            for name in ("joint", "bone", "motion")
        }

        losses = objective(
            student_logits=torch.randn(2, 5, 5, requires_grad=True),
            teacher_logits=None,
            student_features=branches,
            teacher_features=torch.randn(2, 3, 4),
            gloss_ids=torch.tensor([[1], [2]]),
            student_lengths=torch.tensor([5, 4]),
            teacher_lengths=torch.tensor([3, 2]),
            gloss_lengths=torch.tensor([1, 1]),
        )

        for name in ("joint", "bone", "motion"):
            self.assertIn(f"branch_feature_kd_{name}", losses)
            self.assertIn(f"branch_feature_kd_weight_{name}", losses)
        torch.testing.assert_close(
            sum(
                losses[f"branch_feature_kd_weight_{name}"]
                for name in ("joint", "bone", "motion")
            ),
            torch.tensor(1.0),
        )


if __name__ == "__main__":
    unittest.main()
