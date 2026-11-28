"""Training augmentation for unpadded CSLT skeleton streams."""

import math

import torch
import torch.nn.functional as F

from src.common.skeleton_layouts import parent_array_for_layout


class SkeletonSpatialAugment:
    """Apply one random affine transform to joint, bone, and motion streams.

    Temporal indices are never changed, so cached teacher sequences remain
    aligned with the student input. Joint coordinates rotate and scale around
    the sample centroid; bone and motion vectors receive only the linear part.
    """

    _STREAM_KEYS = ("joints", "bones", "motion")
    changes_time = False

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
        if not all(math.isfinite(value) for value in (
            probability, rotation_degrees, scale_min, scale_max, translation
        )):
            raise ValueError("spatial augmentation parameters must be finite")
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


class ComposeSkeletonTransforms:
    """Apply sample transforms in order, preserving their timing contract."""

    def __init__(self, transforms):
        self.transforms = tuple(transforms)

    @property
    def changes_time(self):
        return any(getattr(transform, "changes_time", False) for transform in self.transforms)

    def __call__(self, sample):
        for transform in self.transforms:
            sample = transform(sample)
        return sample


class SkeletonTemporalAugment:
    """Resample a whole clip and rebuild its bone and motion streams.

    Linear interpolation preserves clip endpoints (align_corners=True). A
    missing all-zero landmark stays missing wherever either interpolation
    endpoint is missing. Bones and motion follow the extraction definitions,
    including differences to zero at missing landmarks. CTC uses the model's
    temporal stride of four: ceil(T / 4) must include adjacent-repeat blanks.
    Already infeasible original clips raise by default. The explicit preserve
    policy retains their original streams and marks them for dataset auditing.
    """

    def __init__(self, probability=1.0, length_min=0.8, length_max=1.2,
                 layout="hand42", infeasible_policy="error",
                 allow_conditional_frame_teacher=False):
        self.probability = float(probability)
        self.length_min = float(length_min)
        self.length_max = float(length_max)
        if not all(math.isfinite(value) for value in (
            self.probability, self.length_min, self.length_max
        )):
            raise ValueError("temporal augmentation parameters must be finite")
        if not 0 <= self.probability <= 1:
            raise ValueError("probability must be in [0, 1]")
        if not 0 < self.length_min <= self.length_max:
            raise ValueError("length range must satisfy 0 < length_min <= length_max")
        if infeasible_policy not in ("error", "preserve"):
            raise ValueError("infeasible_policy must be 'error' or 'preserve'")
        self.infeasible_policy = infeasible_policy
        self.allow_conditional_frame_teacher = bool(allow_conditional_frame_teacher)
        self.layout = layout
        self.parents = tuple(int(parent) for parent in parent_array_for_layout(layout))

    @property
    def changes_time(self):
        return self.probability > 0

    def __call__(self, sample):
        if self.changes_time and not self.allow_conditional_frame_teacher:
            for key in ("teacher_feat", "teacher_feats", "teacher_logits", "hand_teacher_logits"):
                cache = sample.get(key)
                if cache is not None and len(cache) > 0:
                    raise ValueError(f"temporal augmentation cannot align cached teacher data: {key}")
        joints = sample["joints"]
        for key in ("joints", "bones", "motion"):
            stream = sample[key]
            if not torch.is_tensor(stream) or stream.ndim != 3:
                raise ValueError(f"{key} must be a [C, T, V] tensor")
            if stream.shape != joints.shape or not torch.is_floating_point(stream):
                raise ValueError("skeleton streams must have identical shapes and floating-point dtypes")
        if joints.size(0) not in (2, 3) or joints.size(2) != len(self.parents) or joints.size(1) < 1:
            raise ValueError(f"expected nonempty [2 or 3, T, {len(self.parents)}] joints for {self.layout}")
        augmented = dict(sample)
        for key in ("joints", "bones", "motion"):
            augmented[key] = sample[key].clone()
        length = joints.size(1)
        augmented["input_length"] = length
        augmented["temporal_unscaled"] = True
        if not self.changes_time:
            return augmented

        labels = torch.as_tensor(sample["gloss_ids"])
        if labels.ndim != 1:
            raise ValueError("gloss_ids must be an unpadded one-dimensional sequence")
        required = labels.numel() + int((labels[1:] == labels[:-1]).sum().item())
        minimum_length = max(1, 4 * (required - 1) + 1)
        if length < minimum_length:
            if self.infeasible_policy == "preserve":
                augmented["temporal_ctc_infeasible"] = True
                return augmented
            raise ValueError(f"CTC-infeasible original clip: {length} frames require at least {minimum_length}")
        if torch.rand((), device=joints.device) >= self.probability:
            return augmented

        factor = float(SkeletonSpatialAugment._uniform(self.length_min, self.length_max, joints).item())
        # Keep both clip endpoints even for unusually small user-specified ranges.
        new_length = max(minimum_length, min(length, 2), round(length * factor))
        if new_length != length:
            resampled = F.interpolate(joints.permute(0, 2, 1), size=new_length,
                                      mode="linear", align_corners=True).permute(0, 2, 1)
            valid = joints.abs().sum(dim=0) > 0
            # Rational indices prevent roundoff at exact source frames from
            # accidentally including a missing adjacent frame in the mask.
            numerator = torch.arange(new_length, device=joints.device) * (length - 1)
            denominator = new_length - 1
            left = numerator // denominator
            right = (numerator + denominator - 1) // denominator
            valid = valid[left] & valid[right]
            augmented["joints"] = torch.where(valid.unsqueeze(0), resampled, torch.zeros_like(resampled))
            augmented["temporal_unscaled"] = False
        joints = augmented["joints"]
        bones, motion = rebuild_bones_and_motion(joints, self.parents)
        augmented.update(bones=bones, motion=motion, input_length=new_length)
        return augmented


def rebuild_bones_and_motion(joints, parents):
    """Rebuild bone and motion streams from [C, T, V] joints."""
    bones = torch.zeros_like(joints)
    for child, parent in enumerate(parents):
        if parent >= 0:
            bones[:, :, child] = joints[:, :, child] - joints[:, :, parent]
    motion = torch.zeros_like(joints)
    if joints.size(1) > 1:
        motion[:, 1:] = joints[:, 1:] - joints[:, :-1]
    return bones, motion


def _validate_and_clone_streams(sample, expected_points):
    joints = sample["joints"]
    for key in ("joints", "bones", "motion"):
        stream = sample[key]
        if not torch.is_tensor(stream) or stream.ndim != 3:
            raise ValueError(f"{key} must be a [C, T, V] tensor")
        if stream.shape != joints.shape or not torch.is_floating_point(stream):
            raise ValueError("skeleton streams must have identical shapes and floating-point dtypes")
    if joints.size(0) not in (2, 3) or joints.size(2) != expected_points or joints.size(1) < 1:
        raise ValueError(f"expected nonempty [2 or 3, T, {expected_points}] joints")
    augmented = dict(sample)
    for key in ("joints", "bones", "motion"):
        augmented[key] = sample[key].clone()
    augmented["input_length"] = int(joints.size(1))
    return augmented


class SkeletonTimeMask:
    """SpecAugment-style temporal zero-masking on joints with rebuilt bone/motion.

    Preserves sequence length so temporal indices remain aligned with cached
    frame-level teacher logits when used.
    """

    changes_time = False

    def __init__(self, probability=0.5, max_masks=2, max_mask_ratio=0.1, layout="hand42"):
        probability = float(probability)
        max_mask_ratio = float(max_mask_ratio)
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("probability must be finite and in [0, 1]")
        if isinstance(max_masks, bool) or not isinstance(max_masks, int) or max_masks < 1:
            raise ValueError("max_masks must be a positive integer")
        if not math.isfinite(max_mask_ratio) or not 0.0 < max_mask_ratio <= 0.5:
            raise ValueError("max_mask_ratio must be finite and in (0, 0.5]")
        self.probability = probability
        self.max_masks = max_masks
        self.max_mask_ratio = max_mask_ratio
        self.layout = layout
        self.parents = tuple(int(parent) for parent in parent_array_for_layout(layout))

    def __call__(self, sample):
        augmented = _validate_and_clone_streams(sample, len(self.parents))
        joints = augmented["joints"]
        length = joints.size(1)
        if (
            self.probability == 0.0
            or length < 2
            or torch.rand((), device=joints.device) >= self.probability
        ):
            return augmented

        max_width = int(length * self.max_mask_ratio)
        if max_width < 1:
            return augmented

        num_masks = int(torch.randint(1, self.max_masks + 1, (), device=joints.device).item())
        for _ in range(num_masks):
            width = int(torch.randint(1, max_width + 1, (), device=joints.device).item())
            start = int(torch.randint(0, length - width + 1, (), device=joints.device).item())
            joints[:, start : start + width, :] = 0.0

        bones, motion = rebuild_bones_and_motion(joints, self.parents)
        augmented.update(joints=joints, bones=bones, motion=motion, input_length=length)
        return augmented


class SkeletonJointDrop:
    """Randomly drop 1-3 fingers or 5% frames of one hand to simulate detector misses.

    Operates on joints and rebuilds bone and motion streams without altering clip length.
    """

    changes_time = False

    _FINGER_OFFSETS = (
        (1, 2, 3, 4),      # thumb
        (5, 6, 7, 8),      # index
        (9, 10, 11, 12),   # middle
        (13, 14, 15, 16),  # ring
        (17, 18, 19, 20),  # pinky
    )

    def __init__(
        self,
        probability=0.3,
        min_fingers=1,
        max_fingers=3,
        hand_frame_drop_ratio=0.05,
        layout="hand42",
    ):
        probability = float(probability)
        hand_frame_drop_ratio = float(hand_frame_drop_ratio)
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("probability must be finite and in [0, 1]")
        if (
            isinstance(min_fingers, bool)
            or isinstance(max_fingers, bool)
            or not isinstance(min_fingers, int)
            or not isinstance(max_fingers, int)
            or min_fingers < 1
            or max_fingers < min_fingers
            or max_fingers > 10
        ):
            raise ValueError("finger drop range must satisfy 1 <= min_fingers <= max_fingers <= 10")
        if not math.isfinite(hand_frame_drop_ratio) or not 0.0 < hand_frame_drop_ratio <= 0.5:
            raise ValueError("hand_frame_drop_ratio must be finite and in (0, 0.5]")
        self.probability = probability
        self.min_fingers = min_fingers
        self.max_fingers = max_fingers
        self.hand_frame_drop_ratio = hand_frame_drop_ratio
        self.layout = layout
        self.parents = tuple(int(parent) for parent in parent_array_for_layout(layout))
        if layout == "hand42":
            hand_offsets = (0, 21)
        elif layout == "holistic77":
            hand_offsets = (9, 30)
        else:
            raise ValueError(f"Unsupported skeleton layout for joint drop: {layout}")
        self.hand_groups = tuple(tuple(range(offset, offset + 21)) for offset in hand_offsets)
        self.finger_groups = tuple(
            tuple(offset + idx for idx in finger)
            for offset in hand_offsets
            for finger in self._FINGER_OFFSETS
        )

    def __call__(self, sample):
        augmented = _validate_and_clone_streams(sample, len(self.parents))
        joints = augmented["joints"]
        length = joints.size(1)
        if self.probability == 0.0 or torch.rand((), device=joints.device) >= self.probability:
            return augmented

        if torch.rand((), device=joints.device) < 0.5:
            # Drop 1..3 fingers across the clip
            count = int(
                torch.randint(
                    self.min_fingers, self.max_fingers + 1, (), device=joints.device
                ).item()
            )
            chosen = torch.randperm(len(self.finger_groups), device=joints.device)[:count].tolist()
            indices = [idx for group_id in chosen for idx in self.finger_groups[group_id]]
            joints[:, :, indices] = 0.0
        else:
            # Drop one hand for a contiguous burst (~hand_frame_drop_ratio of frames)
            hand_id = int(torch.randint(0, len(self.hand_groups), (), device=joints.device).item())
            indices = list(self.hand_groups[hand_id])
            drop_frames = max(1, int(round(length * self.hand_frame_drop_ratio)))
            if length >= 2:
                drop_frames = min(drop_frames, length - 1)
            else:
                drop_frames = 1
            start = int(torch.randint(0, length - drop_frames + 1, (), device=joints.device).item())
            joints[:, start : start + drop_frames, indices] = 0.0

        bones, motion = rebuild_bones_and_motion(joints, self.parents)
        augmented.update(joints=joints, bones=bones, motion=motion, input_length=length)
        return augmented
