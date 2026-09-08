"""Spatial augmentation for aligned CSLT skeleton streams."""

import math

import torch


class SkeletonSpatialAugment:
    """Apply one random affine transform to joint, bone, and motion streams.

    Temporal indices are never changed, so cached teacher sequences remain
    aligned with the student input. Joint coordinates rotate and scale around
    the sample centroid; bone and motion vectors receive only the linear part.
    """

    _STREAM_KEYS = ("joints", "bones", "motion")

    def __init__(
        self,
        probability=1.0,
        rotation_degrees=5.0,
        scale_min=0.9,
        scale_max=1.1,
        translation=0.02,
    ):
        probability = float(probability)
        rotation_degrees = float(rotation_degrees)
        scale_min = float(scale_min)
        scale_max = float(scale_max)
        translation = float(translation)
        if not 0.0 <= probability <= 1.0:
            raise ValueError("probability must be in [0, 1]")
        if rotation_degrees < 0.0:
            raise ValueError("rotation_degrees must be non-negative")
        if scale_min <= 0.0 or scale_max < scale_min:
            raise ValueError("scale range must satisfy 0 < scale_min <= scale_max")
        if translation < 0.0:
            raise ValueError("translation must be non-negative")

        self.probability = probability
        self.rotation_degrees = rotation_degrees
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.translation = translation

    @staticmethod
    def _uniform(low, high, reference):
        if low == high:
            return reference.new_tensor(low)
        return torch.empty((), dtype=reference.dtype, device=reference.device).uniform_(low, high)

    def __call__(self, sample):
        augmented = dict(sample)
        for key in self._STREAM_KEYS:
            value = sample[key]
            if not torch.is_tensor(value) or value.ndim != 3:
                raise ValueError(f"{key} must be a [C, T, V] tensor")
            augmented[key] = value.clone()

        joints = augmented["joints"]
        if not torch.is_floating_point(joints):
            raise ValueError("skeleton streams must use a floating-point dtype")
        if joints.size(0) not in (2, 3):
            raise ValueError("skeleton streams must contain two or three coordinate channels")
        if any(augmented[key].shape != joints.shape for key in self._STREAM_KEYS):
            raise ValueError("joint, bone, and motion streams must have identical shapes")
        if self.probability == 0.0 or torch.rand((), device=joints.device) >= self.probability:
            return augmented

        angle = self._uniform(
            -self.rotation_degrees,
            self.rotation_degrees,
            joints,
        ) * (math.pi / 180.0)
        scale = self._uniform(self.scale_min, self.scale_max, joints)
        cosine = torch.cos(angle)
        sine = torch.sin(angle)
        linear = torch.eye(joints.size(0), dtype=joints.dtype, device=joints.device)
        linear[0, 0] = cosine
        linear[0, 1] = -sine
        linear[1, 0] = sine
        linear[1, 1] = cosine
        linear = linear * scale

        valid_joints = joints.abs().sum(dim=0, keepdim=True) > 0
        valid_count = valid_joints.sum().clamp(min=1).to(joints.dtype)
        centroid = (joints * valid_joints).sum(dim=(1, 2), keepdim=True) / valid_count
        centered = joints - centroid
        transformed_joints = torch.einsum("ij,jtv->itv", linear, centered) + centroid
        if self.translation > 0.0:
            offset = joints.new_zeros((joints.size(0), 1, 1))
            offset[:2, 0, 0].uniform_(-self.translation, self.translation)
            transformed_joints = transformed_joints + offset
        augmented["joints"] = torch.where(
            valid_joints.expand_as(joints),
            transformed_joints,
            torch.zeros_like(joints),
        )

        for key in ("bones", "motion"):
            augmented[key] = torch.einsum("ij,jtv->itv", linear, augmented[key])
        return augmented
