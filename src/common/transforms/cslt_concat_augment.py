"""KD-safe cross-sentence smooth skeleton concatenation augmentation."""

from __future__ import annotations

import math
from numbers import Integral
import random
from typing import Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from src.common.skeleton_layouts import parent_array_for_layout
from src.common.transforms.cslt_augment import rebuild_bones_and_motion

SkeletonArray = Union[torch.Tensor, np.ndarray]


def _to_gloss_list(glosses: Sequence[int] | torch.Tensor) -> list[int]:
    if isinstance(glosses, torch.Tensor):
        return [int(x) for x in glosses.detach().cpu().tolist()]
    return [int(x) for x in glosses]


def concat_skeleton_pair_smooth(
    joints_a: SkeletonArray,
    gloss_a: Sequence[int] | torch.Tensor,
    joints_b: SkeletonArray,
    gloss_b: Sequence[int] | torch.Tensor,
    *,
    bridge_frames: int = 4,
) -> Tuple[SkeletonArray, list[int]]:
    """Concatenate two ``[T, V, C]`` skeleton clips with a linear transition bridge.

    Inserts ``bridge_frames`` linearly interpolated frames between ``joints_a[-1]``
    and ``joints_b[0]`` with weights ``alpha = (1..bridge_frames) / (bridge_frames + 1)``
    strictly in ``(0, 1)``, and concatenates their gloss ID lists.
    """
    if isinstance(bridge_frames, bool) or not isinstance(bridge_frames, Integral) or bridge_frames < 0:
        raise ValueError("bridge_frames must be a non-negative integer")
    bridge_frames = int(bridge_frames)

    is_numpy = isinstance(joints_a, np.ndarray) and isinstance(joints_b, np.ndarray)
    a = torch.as_tensor(joints_a)
    b = torch.as_tensor(joints_b, dtype=a.dtype, device=a.device)

    if a.ndim != 3 or b.ndim != 3:
        raise ValueError(f"Expected 3D [T, V, C] skeleton arrays, got {tuple(a.shape)} and {tuple(b.shape)}")
    if a.shape[0] < 1 or b.shape[0] < 1:
        raise ValueError("Skeleton clips must have at least one frame")
    if a.shape[1:] != b.shape[1:]:
        raise ValueError(f"Skeleton spatial/channel dimensions must match: {tuple(a.shape)} vs {tuple(b.shape)}")
    if not torch.is_floating_point(a):
        a = a.float()
        b = b.float()

    if bridge_frames > 0:
        alphas = (
            torch.arange(1, bridge_frames + 1, dtype=a.dtype, device=a.device)
            / float(bridge_frames + 1)
        ).view(-1, 1, 1)
        bridge = (1.0 - alphas) * a[-1:].expand(bridge_frames, -1, -1) + alphas * b[:1].expand(
            bridge_frames, -1, -1
        )
        merged = torch.cat([a, bridge, b], dim=0)
    else:
        merged = torch.cat([a, b], dim=0)

    merged_gloss = _to_gloss_list(gloss_a) + _to_gloss_list(gloss_b)
    if is_numpy:
        return merged.detach().cpu().numpy(), merged_gloss
    return merged, merged_gloss


class ConcatAugmentDataset(Dataset):
    """Wrap a train ``CSLTDataset`` to synthesize bridged cross-sentence long clips.

    Concatenated samples have exact recomputed ``bones`` and ``motion`` streams,
    concatenated ``gloss_ids``, ``kd_valid=False``, and ``temporal_unscaled=False``
    so offline frame-level and sequence-level teacher KD caches are cleanly masked
    out while GT CTC, Conv CTC, VA, LocalGloss, and Bi-AED supervise all samples.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        probability: float = 0.20,
        bridge_frames: int = 4,
        max_total_frames: int = 320,
        max_total_glosses: int = 32,
        skeleton_layout: str = "holistic77",
    ):
        probability = float(probability)
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("probability must be finite and in [0, 1]")
        if isinstance(bridge_frames, bool) or not isinstance(bridge_frames, Integral) or bridge_frames < 0:
            raise ValueError("bridge_frames must be a non-negative integer")
        if isinstance(max_total_frames, bool) or not isinstance(max_total_frames, Integral) or max_total_frames < 1:
            raise ValueError("max_total_frames must be a positive integer")
        if isinstance(max_total_glosses, bool) or not isinstance(max_total_glosses, Integral) or max_total_glosses < 1:
            raise ValueError("max_total_glosses must be a positive integer")
        if getattr(base_dataset, "subset", "train") != "train":
            raise ValueError("ConcatAugmentDataset is only allowed on the train subset")

        self.base_dataset = base_dataset
        self.probability = probability
        self.bridge_frames = int(bridge_frames)
        self.max_total_frames = int(max_total_frames)
        self.max_total_glosses = int(max_total_glosses)
        self.skeleton_layout = str(skeleton_layout)
        self.parents = tuple(int(p) for p in parent_array_for_layout(self.skeleton_layout))

    def __len__(self) -> int:
        return len(self.base_dataset)

    @staticmethod
    def _ctc_feasible(num_frames: int, gloss_ids: list[int]) -> bool:
        out_steps = (num_frames - 1) // 4 + 1
        repeats = sum(1 for a, b in zip(gloss_ids, gloss_ids[1:]) if a == b)
        return (len(gloss_ids) + repeats) <= out_steps

    def __getitem__(self, idx: int) -> dict:
        item_a = dict(self.base_dataset[idx])
        item_a["kd_valid"] = True

        n = len(self.base_dataset)
        if self.probability <= 0.0 or n < 2 or random.random() >= self.probability:
            return item_a

        joints_a = item_a["joints"]  # [C, T_a, V]
        t_a = int(joints_a.shape[1])
        gloss_a = _to_gloss_list(item_a["gloss_ids"])
        if t_a + self.bridge_frames >= self.max_total_frames or len(gloss_a) >= self.max_total_glosses:
            return item_a

        partner = None
        for _ in range(8):
            j = random.randrange(n - 1)
            if j >= idx:
                j += 1
            cand = self.base_dataset[j]
            t_b = int(cand["joints"].shape[1])
            gloss_b = _to_gloss_list(cand["gloss_ids"])
            total_t = t_a + t_b + self.bridge_frames
            merged_g = gloss_a + gloss_b
            if (
                total_t <= self.max_total_frames
                and len(merged_g) <= self.max_total_glosses
                and self._ctc_feasible(total_t, merged_g)
            ):
                partner = cand
                break

        if partner is None:
            return item_a

        # Convert [C, T, V] -> [T, V, C] for smooth bridging, then back to [C, T_new, V]
        joints_a_tvc = joints_a.permute(1, 2, 0)
        joints_b_tvc = partner["joints"].permute(1, 2, 0)
        merged_tvc, merged_gloss = concat_skeleton_pair_smooth(
            joints_a_tvc,
            gloss_a,
            joints_b_tvc,
            partner["gloss_ids"],
            bridge_frames=self.bridge_frames,
        )
        merged_joints = merged_tvc.permute(2, 0, 1).contiguous()
        merged_bones, merged_motion = rebuild_bones_and_motion(merged_joints, self.parents)

        merged = dict(item_a)
        merged["vid"] = f"{item_a.get('vid', idx)}+concat+{partner.get('vid', 'p')}"
        merged["joints"] = merged_joints
        merged["bones"] = merged_bones
        merged["motion"] = merged_motion
        merged["input_length"] = int(merged_joints.shape[1])
        merged["gloss_ids"] = torch.tensor(merged_gloss, dtype=torch.long)
        merged["kd_valid"] = False
        merged["temporal_unscaled"] = False

        # Clear frame-level teacher arrays so padded lengths never waste memory or spuriously match
        if "teacher_feat" in merged and torch.is_tensor(merged["teacher_feat"]):
            merged["teacher_feat"] = merged["teacher_feat"].new_zeros((0, merged["teacher_feat"].shape[-1]))
        if "teacher_logits" in merged and torch.is_tensor(merged["teacher_logits"]):
            merged["teacher_logits"] = merged["teacher_logits"].new_zeros((0, merged["teacher_logits"].shape[-1]))
        if "hand_teacher_logits" in merged and torch.is_tensor(merged["hand_teacher_logits"]):
            merged["hand_teacher_logits"] = merged["hand_teacher_logits"].new_zeros(
                (0, merged["hand_teacher_logits"].shape[-1])
            )
        merged["teacher_length"] = 0
        merged["hand_teacher_length"] = 0
        return merged
