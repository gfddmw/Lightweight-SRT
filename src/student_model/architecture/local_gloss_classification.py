"""Training-only word classification on detached CTC pseudo-segments."""

import logging
import math
from collections.abc import Mapping
from numbers import Integral, Real
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


LOGGER = logging.getLogger(__name__)


def build_smoothed_inverse_freq_weights(
    token_counts: Mapping[int, int],
    *,
    num_classes: int = 2005,
    blank_id: int = 2004,
    power: float = 0.35,
    min_w: float = 0.5,
    max_w: float = 3.0,
) -> torch.Tensor:
    """Build clipped smoothed inverse-frequency class weights from train counts.

    Computes median positive count ``n_med`` over valid non-blank tokens with
    ``count > 0``, and assigns ``clamp((n_med / count) ** power, min_w, max_w)``.
    The CTC ``blank_id`` and unseen zero-count classes receive weight ``0.0``.
    """
    for name, value in (("num_classes", num_classes), ("blank_id", blank_id)):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"{name} must be an integer")
    num_classes = int(num_classes)
    blank_id = int(blank_id)
    if num_classes <= 1:
        raise ValueError("num_classes must exceed one")
    if not 0 <= blank_id < num_classes:
        raise ValueError("blank_id must be within num_classes")
    if not isinstance(power, Real) or isinstance(power, bool) or not math.isfinite(power) or power < 0:
        raise ValueError("power must be finite and non-negative")
    if not isinstance(min_w, Real) or isinstance(min_w, bool) or not math.isfinite(min_w) or min_w <= 0:
        raise ValueError("min_w must be finite and positive")
    if not isinstance(max_w, Real) or isinstance(max_w, bool) or not math.isfinite(max_w) or max_w < min_w:
        raise ValueError("max_w must be finite and >= min_w")
    if not isinstance(token_counts, Mapping):
        raise ValueError("token_counts must be a mapping")

    valid_counts: dict[int, int] = {}
    positive_counts: list[int] = []
    for raw_token, raw_count in token_counts.items():
        if isinstance(raw_token, bool) or not isinstance(raw_token, Integral):
            raise ValueError("token_counts keys must be integers")
        if isinstance(raw_count, bool) or not isinstance(raw_count, Integral):
            raise ValueError("token_counts values must be integers")
        token = int(raw_token)
        count = int(raw_count)
        if count < 0:
            raise ValueError("token_counts values must be non-negative")
        if 0 <= token < num_classes and token != blank_id and count > 0:
            valid_counts[token] = count
            positive_counts.append(count)

    if not positive_counts:
        raise ValueError("token_counts must contain at least one positive non-blank count")

    sorted_counts = sorted(positive_counts)
    mid = len(sorted_counts) // 2
    if len(sorted_counts) % 2 == 1:
        n_med = float(sorted_counts[mid])
    else:
        n_med = 0.5 * float(sorted_counts[mid - 1] + sorted_counts[mid])

    power_f = float(power)
    min_wf = float(min_w)
    max_wf = float(max_w)
    weights = torch.zeros(num_classes, dtype=torch.float32)
    for token, count in valid_counts.items():
        raw_w = (n_med / float(count)) ** power_f
        weights[token] = min(max(raw_w, min_wf), max_wf)
    weights[blank_id] = 0.0
    return weights


class LocalGlossClassification(nn.Module):
    """Classify mean encoder features for each accepted GT word occurrence.

    Boundaries are GT-constrained CTC pseudo-boundaries, not human annotations.
    In particular, a single assigned non-blank frame is a valid segment with
    the default ``min_frames=1``. Repeated glosses remain distinct occurrences.
    The classifier belongs to the training criterion, outside the student.

    ``input_lengths`` counts raw skeleton frames. Both feature and alignment
    timelines must contain ceil(input_lengths/4) frames; neither is stretched.
    Only valid frames and target prefixes are checked for finite values/IDs.
    Metadata may be on CPU or the feature device. Confidence gates words but
    does not weight their CE, which is normalized over *all* GT occurrences.
    ``confidence_sum`` and ``segment_frames`` describe accepted words only.
    """

    def __init__(self, in_channels=768, num_classes=2005, blank=2004,
                 min_confidence=0.3, min_frames=1,
                 class_weights: Optional[torch.Tensor] = None):
        super().__init__()
        for name, value in (("in_channels", in_channels), ("num_classes", num_classes),
                            ("blank", blank), ("min_frames", min_frames)):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be an integer")
        if in_channels <= 0 or num_classes <= 1:
            raise ValueError("in_channels must be positive and num_classes must exceed one")
        if not 0 <= blank < num_classes:
            raise ValueError("blank must be within num_classes")
        if min_frames <= 0:
            raise ValueError("min_frames must be positive")
        if (not isinstance(min_confidence, Real) or not math.isfinite(min_confidence)
                or not 0 <= min_confidence <= 1):
            raise ValueError("min_confidence must be finite and in [0,1]")
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.blank = int(blank)
        self.min_confidence = float(min_confidence)
        self.min_frames = int(min_frames)
        self.classifier = nn.Sequential(nn.LayerNorm(self.in_channels),
                                        nn.Linear(self.in_channels, self.num_classes))
        if class_weights is not None:
            if (not isinstance(class_weights, torch.Tensor)
                    or class_weights.ndim != 1
                    or class_weights.shape[0] != self.num_classes):
                raise ValueError(f"class_weights must be a 1D tensor of length {self.num_classes}")
            if not class_weights.is_floating_point():
                raise ValueError("class_weights must be a floating-point tensor")
            cw = class_weights.detach().clone().float()
            if not torch.isfinite(cw).all() or (cw < 0).any():
                raise ValueError("class_weights must be finite and non-negative")
            self.register_buffer("class_weights", cw)
        else:
            self.register_buffer("class_weights", None)
        self.last_diagnostics = {}

    def forward(self, encoder_features, alignment_logits, input_lengths,
                gloss_ids, gloss_lengths):
        diagnostics = dict(total_tokens=0, accepted_tokens=0, low_confidence_tokens=0,
                           short_segments=0, invalid_alignment_samples=0,
                           confidence_sum=0.0, segment_frames=0)
        self.last_diagnostics = diagnostics
        for name, value, channels in (("encoder_features", encoder_features, self.in_channels),
                                      ("alignment_logits", alignment_logits, self.num_classes)):
            if not isinstance(value, torch.Tensor) or value.ndim != 3 or value.shape[-1] != channels:
                raise ValueError(f"{name} must be [B,T,{channels}]")
            if not value.is_floating_point():
                raise ValueError(f"{name} must be floating point")
        batch, feature_time, _ = encoder_features.shape
        if batch == 0 or feature_time == 0 or alignment_logits.shape[1] == 0:
            raise ValueError("feature and logit batch/time must be non-empty")
        if alignment_logits.shape[0] != batch:
            raise ValueError("feature and alignment batch sizes must match")
        device = encoder_features.device
        if (alignment_logits.device != device
                or any(p.device != device for p in self.parameters())
                or (self.class_weights is not None and self.class_weights.device != device)):
            raise ValueError("features, alignment logits and classifier must share a device")
        for name, value in (("input_lengths", input_lengths), ("gloss_lengths", gloss_lengths)):
            if not isinstance(value, torch.Tensor) or value.shape != (batch,):
                raise ValueError(f"{name} must be [B]")
            if value.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"{name} must contain integer lengths")
        if not isinstance(gloss_ids, torch.Tensor) or gloss_ids.ndim != 2 or gloss_ids.shape[0] != batch:
            raise ValueError("gloss_ids must be [B,U]")
        if gloss_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("gloss_ids must contain integer IDs")
        for value in (input_lengths, gloss_lengths, gloss_ids):
            if value.device.type != "cpu" and value.device != device:
                raise ValueError("metadata device must be CPU or the feature device")

        raw_lengths = input_lengths.detach().cpu().long()
        target_lengths = gloss_lengths.detach().cpu().long()
        # Validate raw bounds before addition so oversized int64 cannot wrap.
        max_raw_length = 4 * min(feature_time, alignment_logits.shape[1])
        if ((raw_lengths <= 0) | (raw_lengths > max_raw_length)).any():
            raise ValueError("input_lengths must be positive with ceil(input_lengths/4) fitting both timelines")
        valid_lengths = (raw_lengths + 3) // 4
        if ((target_lengths < 0) | (target_lengths > gloss_ids.shape[1])).any():
            raise ValueError("gloss_lengths are outside the padded target tensor")
        targets = gloss_ids.detach().to(device=device, dtype=torch.long)
        for b in range(batch):
            time, words = int(valid_lengths[b]), int(target_lengths[b])
            target = targets[b, :words]
            if ((target < 0) | (target >= self.num_classes) | (target == self.blank)).any():
                raise ValueError("GT glosses must be valid non-blank IDs")
            if (not torch.isfinite(encoder_features[b, :time]).all()
                    or not torch.isfinite(alignment_logits[b, :time]).all()):
                raise ValueError("valid encoder features and alignment logits must be finite")
        diagnostics["total_tokens"] = int(target_lengths.sum())

        # Empty slices retain every gradient edge without reading padded NaNs,
        # overflowing large feature sums, or applying a head to fake segments.
        total = encoder_features[:0].sum().float()
        for parameter in self.parameters():
            total = total + parameter[:0].sum().float()
        pooled_features, accepted_targets = [], []
        from .logit_loss import ctc_viterbi_states

        for b in range(batch):
            time, words = int(valid_lengths[b]), int(target_lengths[b])
            if words == 0:
                continue
            target = targets[b, :words]
            with torch.no_grad():
                log_probs = alignment_logits[b, :time].detach().float().log_softmax(-1)
                path = ctc_viterbi_states(log_probs, target, self.blank)
            if path is None:
                diagnostics["invalid_alignment_samples"] += 1
                continue
            for u in range(words):
                indices = (path == 2 * u + 1).nonzero().flatten().to(device)
                frames = indices.numel()
                if frames < self.min_frames:
                    diagnostics["short_segments"] += 1
                    continue
                with torch.no_grad():
                    confidence = float(log_probs[indices, target[u]].exp().mean())
                if confidence < self.min_confidence:
                    diagnostics["low_confidence_tokens"] += 1
                    continue
                # FP32 pooling avoids overflow with FP16 encoder activations.
                pooled_features.append(encoder_features[b, indices].float().mean(0))
                accepted_targets.append(target[u])
                diagnostics["accepted_tokens"] += 1
                diagnostics["confidence_sum"] += confidence
                diagnostics["segment_frames"] += frames
        if pooled_features:
            with torch.autocast(device_type=device.type, enabled=False):
                pooled = torch.stack(pooled_features)
                # Preserve FP32 head math even if a caller casts the criterion.
                norm, linear = self.classifier
                normalized = F.layer_norm(pooled, (self.in_channels,), norm.weight.float(),
                                          norm.bias.float(), norm.eps)
                logits = F.linear(normalized, linear.weight.float(), linear.bias.float())
                weight = self.class_weights.float() if self.class_weights is not None else None
                total = total + F.cross_entropy(logits, torch.stack(accepted_targets),
                                                weight=weight, reduction="sum")
        if diagnostics["invalid_alignment_samples"]:
            LOGGER.warning("No legal CTC path for %d sample(s); skipped local auxiliary loss only",
                           diagnostics["invalid_alignment_samples"])
        return total / max(diagnostics["total_tokens"], 1)
