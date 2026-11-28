"""Training-only CTC supervision for the three downsampled ST-GCN streams."""

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F


class BranchAuxiliaryCTC(nn.Module):
    """Own auxiliary heads outside the deployable student state dictionary.

    Inputs are joint/bone/motion features [B,T_feature,C] after ST-GCN's two
    stride-2 stages. ``input_lengths`` remains in raw skeleton frames; valid
    feature and output lengths are ceil(input_lengths/4). Heads preserve the
    feature timeline. Losses use PyTorch's CTC mean reduction (per-target-length
    normalization, then batch mean); ``mean`` is
    the equally weighted mean across the three streams. Impossible transcripts
    raise by default. The explicit ``zero_with_diagnostics`` policy uses zero
    loss for impossible samples, keeps them in the batch mean denominator, and
    reports their indices for the trainer to record alongside sample IDs.
    """

    branches = ("joint", "bone", "motion")

    def __init__(self, in_channels=256, num_classes=2005, blank=2004,
                 infeasible_policy="error"):
        super().__init__()
        if in_channels <= 0 or num_classes <= 1:
            raise ValueError("in_channels must be positive and num_classes must exceed one")
        if not 0 <= blank < num_classes:
            raise ValueError("blank must be within num_classes")
        if infeasible_policy not in {"error", "zero_with_diagnostics"}:
            raise ValueError("infeasible_policy must be error or zero_with_diagnostics")
        self.infeasible_policy = infeasible_policy
        self.last_diagnostics = {"infeasible_indices": [], "infeasible_count": 0}
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.blank = int(blank)
        self.heads = nn.ModuleDict({
            name: nn.Conv1d(self.in_channels, self.num_classes, kernel_size=5, stride=1, padding=2)
            for name in self.branches
        })
        self.ctc_loss = nn.CTCLoss(
            blank=self.blank, zero_infinity=infeasible_policy == "zero_with_diagnostics",
        )

    def forward(self, branch_features, input_lengths, gloss_ids, gloss_lengths):
        self.last_diagnostics = {"infeasible_indices": [], "infeasible_count": 0}
        if not isinstance(branch_features, Mapping):
            raise ValueError("branch_features must contain joint, bone, motion tensors")
        for name in self.branches:
            if name not in branch_features:
                raise ValueError(f"branch_features is missing {name}")
        first = branch_features["joint"]
        if first.ndim != 3 or first.shape[-1] != self.in_channels:
            raise ValueError("branch feature shape must be [B,T,in_channels]")
        batch, time, _ = first.shape
        if batch == 0 or time == 0:
            raise ValueError("branch feature shape must have non-empty batch and time")
        for name in self.branches:
            value = branch_features[name]
            if value.shape != first.shape or value.device != first.device:
                raise ValueError("all branch feature shapes and devices must match")
        for name, lengths in (("input_lengths", input_lengths), ("gloss_lengths", gloss_lengths)):
            if not isinstance(lengths, torch.Tensor) or lengths.shape != (batch,):
                raise ValueError(f"{name} must be a [B] tensor")
            if lengths.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"{name} must contain integer lengths")
        if gloss_ids.ndim != 2 or gloss_ids.shape[0] != batch:
            raise ValueError("gloss_ids shape must be [B,U]")
        if gloss_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("gloss_ids must contain integer IDs")

        # One small CPU transfer per length/target tensor avoids per-token GPU
        # synchronization while checking repeats and ignoring target padding.
        input_cpu = input_lengths.detach().cpu().long()
        target_cpu = gloss_lengths.detach().cpu().long()
        targets_cpu = gloss_ids.detach().cpu().long()
        output_lengths = (input_cpu + 3) // 4
        if ((input_cpu <= 0) | (output_lengths > time)).any():
            raise ValueError("input_lengths must be positive with ceil(input_lengths/4) <= feature time")
        if ((target_cpu < 0) | (target_cpu > gloss_ids.shape[1])).any():
            raise ValueError("gloss_lengths are outside the padded target tensor")
        for index in range(batch):
            target = targets_cpu[index, :int(target_cpu[index])]
            if ((target < 0) | (target >= self.num_classes) | (target == self.blank)).any():
                raise ValueError("CTC targets must be valid non-blank IDs")
            minimum = target.numel() + int((target[1:] == target[:-1]).sum())
            if output_lengths[index] < minimum:
                self.last_diagnostics["infeasible_indices"].append(index)
                self.last_diagnostics["infeasible_count"] += 1
                if self.infeasible_policy == "error":
                    raise ValueError(
                        f"impossible CTC path for sample {index}: needs {minimum} frames "
                        f"including repeats, got {int(output_lengths[index])}"
                    )

        valid = torch.arange(time, device=first.device)[None, :] < output_lengths.to(first.device)[:, None]
        losses = {}
        for name in self.branches:
            # Mask before convolution: the final valid output's receptive field
            # can otherwise include arbitrary values from padded input frames.
            with torch.autocast(device_type=first.device.type, enabled=False):
                # Encoder features can remain FP16 after its autocast scope
                # ends. Cast differentiably before these FP32 training heads.
                features = branch_features[name].float().masked_fill(~valid[..., None], 0)
                logits = self.heads[name](features.transpose(1, 2)).permute(2, 0, 1)
                losses[name] = self.ctc_loss(
                    F.log_softmax(logits.float(), dim=-1),
                    gloss_ids,
                    output_lengths,
                    target_cpu,
                )
        losses["mean"] = torch.stack([losses[name] for name in self.branches]).mean()
        return losses
