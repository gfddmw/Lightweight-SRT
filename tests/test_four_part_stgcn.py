import unittest

import torch

from src.student_model.architecture.four_part_stgcn import (
    FourPartMultiStreamSTGCN,
    split_holistic77_parts,
)
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.architecture.utils.graph import Graph


class FourPartGraphTest(unittest.TestCase):
    def test_part_graphs_have_expected_node_counts(self):
        expected = {
            "mediapipe_hand": 21,
            "upper_body9": 9,
            "face26": 26,
        }
        for layout, num_nodes in expected.items():
            with self.subTest(layout=layout):
                graph = Graph(layout=layout, strategy="spatial")
                self.assertEqual(graph.num_node, num_nodes)
                self.assertEqual(graph.A.shape, (3, num_nodes, num_nodes))

    def test_holistic77_splits_into_four_fixed_parts(self):
        tensor = torch.zeros(2, 3, 8, 77, 1)

        parts = split_holistic77_parts(tensor)

        self.assertEqual(tuple(parts["body"].shape), (2, 3, 8, 9, 1))
        self.assertEqual(tuple(parts["left_hand"].shape), (2, 3, 8, 21, 1))
        self.assertEqual(tuple(parts["right_hand"].shape), (2, 3, 8, 21, 1))
        self.assertEqual(tuple(parts["face"].shape), (2, 3, 8, 26, 1))


class FourPartEncoderTest(unittest.TestCase):
    def test_production_model_stays_within_mobile_parameter_budget(self):
        hand42 = CSLTModel(
            encoder=MultiStreamSTGCN(
                num_class=10,
                in_channels=3,
                graph_args={"layout": "openpose", "strategy": "spatial"},
            ),
            in_channels=768,
            out_channels=1024,
            num_classes=2005,
        )
        holistic77 = CSLTModel(
            encoder=FourPartMultiStreamSTGCN(
                num_class=10,
                in_channels=3,
            ),
            in_channels=768,
            out_channels=1024,
            num_classes=2005,
        )
        hand42_parameters = sum(p.numel() for p in hand42.parameters())
        holistic77_parameters = sum(p.numel() for p in holistic77.parameters())

        self.assertLessEqual(
            holistic77_parameters,
            int(hand42_parameters * 1.35),
        )

    def test_three_stream_encoder_preserves_named_feature_api(self):
        tiny_channels = [4] * 10
        encoder = FourPartMultiStreamSTGCN(
            num_class=5,
            in_channels=3,
            edge_importance_weighting=True,
            hand_channel_cfg=tiny_channels,
            auxiliary_channel_cfg=tiny_channels,
        ).eval()
        inputs = torch.randn(1, 3, 8, 77, 1)

        with torch.no_grad():
            branches = encoder.forward_stream_features(inputs, inputs, inputs)
            concatenated = encoder(
                joints=inputs,
                bones=inputs,
                motion=inputs,
                return_sequence=True,
            )

        self.assertEqual(set(branches), {"joint", "bone", "motion"})
        self.assertEqual(tuple(branches["joint"].shape), (1, 2, 4))
        self.assertEqual(tuple(concatenated.shape), (1, 2, 12))
        self.assertEqual(encoder.output_channels, 12)
        self.assertEqual(encoder.joint_net.residual_gates.numel(), 2)
        torch.testing.assert_close(
            encoder.joint_net.residual_gates.detach(),
            torch.zeros(2),
        )
        self.assertTrue(
            hasattr(encoder.joint_net, "hand_net"),
            "left and right hands must reuse one WLASL-compatible backbone",
        )

    def test_encoder_exposes_modality_fused_part_features_without_reencoding(self):
        tiny_channels = [4] * 10
        encoder = FourPartMultiStreamSTGCN(
            num_class=5,
            in_channels=3,
            hand_channel_cfg=tiny_channels,
            auxiliary_channel_cfg=tiny_channels,
        ).eval()
        inputs = torch.randn(1, 3, 8, 77, 1)

        with torch.no_grad():
            streams, parts = encoder.forward_stream_and_part_features(
                inputs,
                inputs,
                inputs,
            )

        self.assertEqual(set(streams), {"joint", "bone", "motion"})
        self.assertEqual(
            set(parts),
            {"body", "left_hand", "right_hand", "face"},
        )
        for feature in parts.values():
            self.assertEqual(tuple(feature.shape), (1, 2, 12))

    def test_cslt_model_propagates_holistic_part_features_for_training_heads(self):
        encoder = FourPartMultiStreamSTGCN(
            num_class=5,
            in_channels=3,
            hand_channel_cfg=[4] * 10,
            auxiliary_channel_cfg=[4] * 10,
        )
        model = CSLTModel(
            encoder=encoder,
            in_channels=12,
            out_channels=8,
            num_classes=7,
        ).eval()
        inputs = torch.randn(1, 3, 8, 77, 1)

        with torch.no_grad():
            outputs = model(inputs, inputs, inputs)

        self.assertIn("part_features", outputs)
        self.assertEqual(
            set(outputs["part_features"]),
            {"body", "left_hand", "right_hand", "face"},
        )
        self.assertEqual(tuple(outputs["part_features"]["face"].shape), (1, 2, 12))

    def test_zero_residual_gates_are_an_exact_equal_hand_anchor(self):
        stream = FourPartMultiStreamSTGCN(
            num_class=5,
            in_channels=3,
            hand_channel_cfg=[4] * 10,
            auxiliary_channel_cfg=[4] * 10,
        ).joint_net.eval()
        inputs = torch.randn(1, 3, 8, 77, 1)

        with torch.no_grad():
            parts = stream.forward_part_features(inputs, return_sequence=True)
            output = stream(inputs, return_sequence=True)

        expected = 0.5 * (parts["left_hand"] + parts["right_hand"])
        torch.testing.assert_close(output, expected, rtol=0.0, atol=0.0)

    def test_residual_scale_multiplies_only_body_face_correction(self):
        stream = FourPartMultiStreamSTGCN(
            num_class=5,
            in_channels=3,
            hand_channel_cfg=[4] * 10,
            auxiliary_channel_cfg=[4] * 10,
        ).joint_net.eval()
        inputs = torch.randn(1, 3, 8, 77, 1)
        with torch.no_grad():
            stream.residual_gates.copy_(torch.tensor([0.4, -0.3]))
            stream.residual_scale = 0.25
            parts = stream.forward_part_features(inputs, return_sequence=True)
            output = stream(inputs, return_sequence=True)

        hand_anchor = 0.5 * (parts["left_hand"] + parts["right_hand"])
        gates = torch.tanh(stream.residual_gates)
        expected = hand_anchor + 0.25 * (
            gates[0] * parts["body"] + gates[1] * parts["face"]
        )
        torch.testing.assert_close(output, expected)

    def test_body_and_face_scales_control_independent_corrections(self):
        stream = FourPartMultiStreamSTGCN(
            num_class=5,
            in_channels=3,
            hand_channel_cfg=[4] * 10,
            auxiliary_channel_cfg=[4] * 10,
        ).joint_net.eval()
        inputs = torch.randn(1, 3, 8, 77, 1)
        with torch.no_grad():
            stream.residual_gates.copy_(torch.tensor([0.4, -0.3]))
            parts = stream.forward_part_features(inputs, return_sequence=True)
            hand_anchor = 0.5 * (
                parts["left_hand"] + parts["right_hand"]
            )
            gates = torch.tanh(stream.residual_gates)

            stream.body_scale = 0.0
            stream.face_scale = 1.0
            face_only = stream.fuse_part_features(parts)
            stream.body_scale = 1.0
            stream.face_scale = 0.0
            body_only = stream.fuse_part_features(parts)

        torch.testing.assert_close(
            face_only,
            hand_anchor + gates[1] * parts["face"],
        )
        torch.testing.assert_close(
            body_only,
            hand_anchor + gates[0] * parts["body"],
        )

    def test_encoder_rejects_hand42_input(self):
        tiny_channels = [2] * 10
        encoder = FourPartMultiStreamSTGCN(
            num_class=5,
            in_channels=3,
            hand_channel_cfg=tiny_channels,
            auxiliary_channel_cfg=tiny_channels,
        )
        hand42 = torch.zeros(1, 3, 8, 42, 1)

        with self.assertRaisesRegex(ValueError, "77"):
            encoder.forward_stream_features(hand42, hand42, hand42)


if __name__ == "__main__":
    unittest.main()
