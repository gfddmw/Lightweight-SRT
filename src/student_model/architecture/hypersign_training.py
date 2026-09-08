"""Training-only losses adapted from HyperSign's collaborative supervision."""

from collections.abc import Mapping

import torch
import torch.nn.functional as F


HYPERSIGN_PART_NAMES = ("body", "left_hand", "right_hand", "face")


def compute_uncertainty_aware_collaborative_distillation(
    logits_by_head,
    valid_lengths,
    confidence_temperature=1.0,
    distillation_temperature=2.0,
):
    """Distil an entropy-weighted, detached consensus into every visual head.

    All logits use shape ``[batch, time, classes]``. Entropy determines a
    per-frame confidence distribution across heads. The resulting consensus is
    detached, making every fused/part head a student of the shared teacher.
    """
    if not isinstance(logits_by_head, Mapping) or not logits_by_head:
        raise ValueError("logits_by_head must be a non-empty mapping")
    if confidence_temperature <= 0:
        raise ValueError("confidence_temperature must be positive")
    if distillation_temperature <= 0:
        raise ValueError("distillation_temperature must be positive")

    names = tuple(logits_by_head)
    logits = [logits_by_head[name].float() for name in names]
    reference_shape = logits[0].shape
    if len(reference_shape) != 3:
        raise ValueError("head logits must have shape [batch, time, classes]")
    if any(value.shape != reference_shape for value in logits[1:]):
        raise ValueError("all collaborative heads must have the same shape")

    batch_size, time_steps, _ = reference_shape
    lengths = torch.as_tensor(valid_lengths, device=logits[0].device)
    if lengths.shape != (batch_size,):
        raise ValueError("valid_lengths must contain one value per batch item")
    if torch.any(lengths < 0) or torch.any(lengths > time_steps):
        raise ValueError("valid_lengths values must be in [0, time]")
    mask = (
        torch.arange(time_steps, device=logits[0].device)[None, :]
        < lengths[:, None]
    )
    valid_count = mask.sum().clamp_min(1)

    with torch.no_grad():
        probabilities = torch.stack(
            [F.softmax(value, dim=-1) for value in logits],
            dim=0,
        )
        entropies = -(
            probabilities
            * probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny).log()
        ).sum(dim=-1)
        confidence = F.softmax(
            -entropies / float(confidence_temperature),
            dim=0,
        )
        stacked_logits = torch.stack(logits, dim=0)
        consensus_logits = (
            confidence.unsqueeze(-1) * stacked_logits
        ).sum(dim=0)
        teacher_probabilities = F.softmax(
            consensus_logits / float(distillation_temperature),
            dim=-1,
        )

    per_head_losses = []
    for value in logits:
        token_kl = F.kl_div(
            F.log_softmax(value / float(distillation_temperature), dim=-1),
            teacher_probabilities,
            reduction="none",
        ).sum(dim=-1)
        per_head_losses.append((token_kl * mask).sum() / valid_count)
    loss = torch.stack(per_head_losses).mean()

    confidence_mask = mask.unsqueeze(0)
    confidence_denominator = confidence_mask.sum().clamp_min(1)
    mean_confidence = (
        (confidence * confidence_mask).sum(dim=(1, 2))
        / confidence_denominator
    )
    return {
        "loss": loss,
        "mean_confidence_weights": {
            name: mean_confidence[index]
            for index, name in enumerate(names)
        },
    }
