import unittest

import torch
import torch.nn as nn

from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.mphf_lite import (
    MPHF_LITE_NODE_NAMES,
    MPHFLiteFusion,
    build_hypersign_meta_incidence,
    normalize_hypergraph_incidence,
)


class FixedMetaHypergraphTest(unittest.TestCase):
    def test_incidence_matches_the_four_hypersign_meta_edges(self):
        incidence = build_hypersign_meta_incidence()

        self.assertEqual(
            MPHF_LITE_NODE_NAMES,
            ("whole", "body", "face", "left_hand", "right_hand"),
        )
        torch.testing.assert_close(
            incidence,
            torch.tensor(
                [
                    [1, 0, 0, 1],
                    [1, 0, 1, 0],
                    [1, 1, 0, 0],
                    [0, 1, 1, 1],
                    [0, 1, 1, 1],
                ],
                dtype=torch.float32,
            ),
        )

    def test_normalized_hypergraph_propagation_is_finite_and_symmetric(self):
        propagation = normalize_hypergraph_incidence(
            build_hypersign_meta_incidence()
        )

        self.assertEqual(tuple(propagation.shape), (5, 5))
        self.assertTrue(torch.isfinite(propagation).all())
        torch.testing.assert_close(propagation, propagation.transpose(0, 1))


class MPHFLiteFusionTest(unittest.TestCase):
    @staticmethod
    def _features(batch=2, time=4, channels=12):
        return (
            torch.randn(batch, time, channels),
            {
                name: torch.randn(batch, time, channels)
                for name in ("body", "face", "left_hand", "right_hand")
            },
        )

    def test_zero_gate_preserves_the_d3_anchor_exactly(self):
        module = MPHFLiteFusion(
            feature_dim=12,
            bottleneck_dim=4,
            part_dropout=0.0,
        ).eval()
        whole, parts = self._features()

        with torch.no_grad():
            fused = module(whole, parts)

        torch.testing.assert_close(fused, whole, rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            module.residual_gate.detach(), torch.zeros(())
        )

    def test_open_gate_preserves_shape_and_backpropagates_to_every_part(self):
        module = MPHFLiteFusion(
            feature_dim=12,
            bottleneck_dim=4,
            part_dropout=0.0,
        )
        with torch.no_grad():
            module.residual_gate.fill_(0.5)
        whole, parts = self._features()
        whole.requires_grad_()
        for feature in parts.values():
            feature.requires_grad_()

        fused = module(whole, parts)
        fused.square().mean().backward()

        self.assertEqual(tuple(fused.shape), tuple(whole.shape))
        self.assertIsNotNone(whole.grad)
        for name, feature in parts.items():
            self.assertIsNotNone(feature.grad, name)
            self.assertGreater(feature.grad.abs().sum().item(), 0.0, name)

    def test_dropout_never_removes_both_hands(self):
        module = MPHFLiteFusion(
            feature_dim=12,
            bottleneck_dim=4,
            part_dropout=1.0,
        ).train()

        keep = module.sample_node_keep_mask(
            batch_size=256,
            device=torch.device("cpu"),
        )

        self.assertEqual(tuple(keep.shape), (256, 5))
        self.assertTrue(keep[:, 0].all())
        left_index = MPHF_LITE_NODE_NAMES.index("left_hand")
        right_index = MPHF_LITE_NODE_NAMES.index("right_hand")
        self.assertTrue((keep[:, left_index] | keep[:, right_index]).all())

    def test_768_to_96_fusion_adds_less_than_point_two_million_parameters(self):
        module = MPHFLiteFusion(
            feature_dim=768,
            bottleneck_dim=96,
            part_dropout=0.1,
        )

        parameter_count = sum(parameter.numel() for parameter in module.parameters())

        self.assertGreater(parameter_count, 0)
        self.assertLess(parameter_count, 200_000)


class MPHFLiteCSLTIntegrationTest(unittest.TestCase):
    class _PartEncoder(nn.Module):
        def forward_stream_and_part_features(self, joints, bones, motion):
            streams = {
                "joint": joints,
                "bone": bones,
                "motion": motion,
            }
            whole = torch.cat([joints, bones, motion], dim=-1)
            parts = {
                name: whole + float(index + 1)
                for index, name in enumerate(
                    ("body", "left_hand", "right_hand", "face")
                )
            }
            return streams, parts

    def test_cslt_model_routes_d3_anchor_through_optional_mphf_lite(self):
        model = CSLTModel(
            encoder=self._PartEncoder(),
            in_channels=6,
            out_channels=8,
            num_classes=7,
            mphf_lite_enabled=True,
            mphf_lite_bottleneck_dim=3,
            mphf_lite_part_dropout=0.0,
        ).eval()
        inputs = torch.randn(2, 8, 2)

        with torch.no_grad():
            outputs = model(inputs, inputs, inputs)

        self.assertIn("d3_anchor_feat", outputs)
        torch.testing.assert_close(
            outputs["encoder_feat"],
            outputs["d3_anchor_feat"],
            rtol=0.0,
            atol=0.0,
        )
        self.assertEqual(tuple(outputs["ctc_logits"].shape), (2, 8, 7))


if __name__ == "__main__":
    unittest.main()
