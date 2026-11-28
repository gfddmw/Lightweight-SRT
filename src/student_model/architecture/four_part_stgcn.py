"""Four-part mobile ST-GCN encoder for the 77-point CSLT layout."""

import torch
import torch.nn as nn

from src.student_model.architecture.st_gcn import Model as STGCN


HOLISTIC77_PART_SLICES = {
    "body": slice(0, 9),
    "left_hand": slice(9, 30),
    "right_hand": slice(30, 51),
    "face": slice(51, 77),
}
DEFAULT_AUXILIARY_CHANNELS = (
    8, 8, 8, 8, 16, 16, 16, 32, 64, 256,
)


def split_holistic77_parts(tensor):
    """Split `[B,C,T,77,1]` into four independent graph tensors."""
    if tensor.ndim != 5:
        raise ValueError(f"holistic77 input must be rank 5, got {tensor.shape}")
    if tensor.shape[-2] != 77:
        raise ValueError(
            f"holistic77 input must contain 77 points, got {tensor.shape[-2]}"
        )
    if tensor.shape[-1] != 1:
        raise ValueError(
            "holistic77 input expects one person axis; parts are split by nodes"
        )
    return {
        name: tensor[..., part_slice, :]
        for name, part_slice in HOLISTIC77_PART_SLICES.items()
    }


class FourPartStreamSTGCN(nn.Module):
    """One modality with body, two hand instances, and face graph features."""

    def __init__(
        self,
        num_class,
        in_channels,
        edge_importance_weighting=True,
        hand_channel_cfg=None,
        auxiliary_channel_cfg=DEFAULT_AUXILIARY_CHANNELS,
        **kwargs,
    ):
        super().__init__()
        hand_kwargs = dict(kwargs)
        if hand_channel_cfg is not None:
            hand_kwargs["channel_cfg"] = list(hand_channel_cfg)
        auxiliary_kwargs = dict(kwargs)
        auxiliary_kwargs["channel_cfg"] = list(auxiliary_channel_cfg)

        self.hand_net = STGCN(
            in_channels=in_channels,
            num_class=num_class,
            graph_args={"layout": "mediapipe_hand", "strategy": "spatial"},
            edge_importance_weighting=edge_importance_weighting,
            **hand_kwargs,
        )
        self.body_net = STGCN(
            in_channels=in_channels,
            num_class=num_class,
            graph_args={"layout": "upper_body9", "strategy": "spatial"},
            edge_importance_weighting=edge_importance_weighting,
            **auxiliary_kwargs,
        )
        self.face_net = STGCN(
            in_channels=in_channels,
            num_class=num_class,
            graph_args={"layout": "face26", "strategy": "spatial"},
            edge_importance_weighting=edge_importance_weighting,
            **auxiliary_kwargs,
        )
        hand_output = int(self.hand_net.channel_cfg[-1])
        body_output = int(self.body_net.channel_cfg[-1])
        face_output = int(self.face_net.channel_cfg[-1])
        if len({hand_output, body_output, face_output}) != 1:
            raise ValueError(
                "hand and auxiliary ST-GCN branches must share output width"
            )
        self.output_channels = hand_output
        # Keep the transferred D3 path as an exact identity at initialization.
        # The gates learn first; once non-zero, gradients also enter the new
        # body and face branches.
        self.residual_gates = nn.Parameter(torch.zeros(2))
        self.residual_scale = 1.0
        self.body_scale = 1.0
        self.face_scale = 1.0

    def forward_part_features(self, tensor, return_sequence=True):
        parts = split_holistic77_parts(tensor)
        batch_size = tensor.shape[0]
        hand_batch = torch.cat(
            [parts["left_hand"], parts["right_hand"]],
            dim=0,
        )
        hand_features = self.hand_net(
            hand_batch,
            return_sequence=return_sequence,
        )
        left_hand, right_hand = hand_features.split(batch_size, dim=0)
        body_feat = (
            self.body_net(parts["body"], return_sequence=return_sequence)
            if float(self.body_scale) != 0.0
            else left_hand.new_zeros(left_hand.shape)
        )
        face_feat = (
            self.face_net(parts["face"], return_sequence=return_sequence)
            if float(self.face_scale) != 0.0
            else left_hand.new_zeros(left_hand.shape)
        )
        return {
            "body": body_feat,
            "left_hand": left_hand,
            "right_hand": right_hand,
            "face": face_feat,
        }

    def fuse_part_features(self, features):
        """Fuse precomputed parts while preserving the transferred D3 anchor."""
        ordered = (
            features["body"],
            features["left_hand"],
            features["right_hand"],
            features["face"],
        )
        reference_shape = ordered[0].shape
        if any(feature.shape != reference_shape for feature in ordered[1:]):
            raise RuntimeError(
                "four part encoders produced incompatible feature shapes: "
                f"{[tuple(feature.shape) for feature in ordered]}"
            )
        hand_anchor = 0.5 * (
            features["left_hand"] + features["right_hand"]
        )
        residual_gates = torch.tanh(self.residual_gates)
        return (
            hand_anchor
            + float(self.residual_scale) * (
                float(self.body_scale) * residual_gates[0] * features["body"]
                + float(self.face_scale) * residual_gates[1] * features["face"]
            )
        )

    def forward(self, tensor, return_sequence=True):
        features = self.forward_part_features(
            tensor,
            return_sequence=return_sequence,
        )
        return self.fuse_part_features(features)


class FourPartMultiStreamSTGCN(nn.Module):
    """Joint/bone/motion encoder with four-part fusion inside each stream."""

    def __init__(
        self,
        num_class,
        in_channels,
        edge_importance_weighting=True,
        hand_channel_cfg=None,
        auxiliary_channel_cfg=DEFAULT_AUXILIARY_CHANNELS,
        **kwargs,
    ):
        super().__init__()
        stream_kwargs = {
            "num_class": num_class,
            "in_channels": in_channels,
            "edge_importance_weighting": edge_importance_weighting,
            "hand_channel_cfg": hand_channel_cfg,
            "auxiliary_channel_cfg": auxiliary_channel_cfg,
            **kwargs,
        }
        self.joint_net = FourPartStreamSTGCN(**stream_kwargs)
        self.bone_net = FourPartStreamSTGCN(**stream_kwargs)
        self.motion_net = FourPartStreamSTGCN(**stream_kwargs)
        stream_widths = {
            self.joint_net.output_channels,
            self.bone_net.output_channels,
            self.motion_net.output_channels,
        }
        if len(stream_widths) != 1:
            raise ValueError("joint, bone, and motion stream widths must match")
        self.stream_output_channels = stream_widths.pop()
        self.output_channels = self.stream_output_channels * 3
        self.num_class = num_class

    def forward_stream_features(self, joints, bones, motion):
        stream_features, _ = self.forward_stream_and_part_features(
            joints,
            bones,
            motion,
        )
        return stream_features

    def forward_stream_and_part_features(self, joints, bones, motion):
        """Return fused streams and part views from one encoder pass."""
        stream_inputs = {
            "joint": (self.joint_net, joints),
            "bone": (self.bone_net, bones),
            "motion": (self.motion_net, motion),
        }
        parts_by_stream = {
            name: stream.forward_part_features(data, return_sequence=True)
            for name, (stream, data) in stream_inputs.items()
        }
        stream_features = {
            name: stream_inputs[name][0].fuse_part_features(parts)
            for name, parts in parts_by_stream.items()
        }
        part_features = {
            part_name: torch.cat(
                [
                    parts_by_stream["joint"][part_name],
                    parts_by_stream["bone"][part_name],
                    parts_by_stream["motion"][part_name],
                ],
                dim=-1,
            )
            for part_name in HOLISTIC77_PART_SLICES
        }
        return stream_features, part_features

    def forward(
        self,
        joints=None,
        bones=None,
        motion=None,
        data=None,
        return_sequence=False,
    ):
        if data is not None:
            return self.joint_net(data, return_sequence=return_sequence)
        if return_sequence:
            branches = self.forward_stream_features(joints, bones, motion)
            return torch.cat(
                [branches["joint"], branches["bone"], branches["motion"]],
                dim=-1,
            )
        out_joint = self.joint_net(joints, return_sequence=False)
        out_bone = self.bone_net(bones, return_sequence=False)
        out_motion = self.motion_net(motion, return_sequence=False)
        stacked = torch.stack([out_joint, out_bone, out_motion], dim=0)
        return stacked.mean(dim=0), (out_joint, out_bone, out_motion)
