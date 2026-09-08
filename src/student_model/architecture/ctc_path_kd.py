"""Ground-truth-conditioned CTC path posterior distillation.

Unlike frame-logit KD, this module first runs the exact CTC forward-backward
algorithm for the teacher and student.  It then aligns posterior occupancy of
the target-expanded CTC states, which transfers where the teacher places
blanks and gloss boundaries without assuming equal frame rates.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class CTCForwardBackwardResult:
    """Outputs of one target-conditioned CTC forward-backward pass."""

    log_likelihood: torch.Tensor
    state_log_posterior: torch.Tensor
    state_posterior: torch.Tensor
    expanded_targets: torch.Tensor


def _validate_single_sequence(log_probs, targets, blank_id):
    if log_probs.ndim != 2:
        raise ValueError("log_probs must have shape [T, C]")
    if targets.ndim != 1:
        raise ValueError("targets must have shape [U]")
    if log_probs.size(0) <= 0 or log_probs.size(1) <= 1:
        raise ValueError("log_probs must contain time steps and classes")
    if not 0 <= int(blank_id) < log_probs.size(1):
        raise ValueError("blank_id is outside the log-probability classes")
    if targets.numel() and (
        torch.any(targets < 0)
        or torch.any(targets >= log_probs.size(1))
        or torch.any(targets == int(blank_id))
    ):
        raise ValueError("targets must be valid non-blank class ids")


def expand_ctc_targets(targets, blank_id):
    """Insert blanks around a one-dimensional target sequence."""
    if targets.ndim != 1:
        raise ValueError("targets must have shape [U]")
    expanded = torch.full(
        (targets.numel() * 2 + 1,),
        int(blank_id),
        dtype=torch.long,
        device=targets.device,
    )
    if targets.numel():
        expanded[1::2] = targets.to(dtype=torch.long)
    return expanded


def _minimum_ctc_time_steps(targets):
    """Return the shortest timeline that can emit ``targets`` under CTC."""
    target_length = int(targets.numel())
    if target_length <= 1:
        return target_length
    adjacent_repeats = int(
        torch.count_nonzero(targets[1:] == targets[:-1]).item()
    )
    return target_length + adjacent_repeats


def _stack_logsumexp(terms, reference):
    if not terms:
        return reference.new_tensor(float("-inf"))
    stacked = torch.stack(terms)
    # Avoid both the undefined gradient of logsumexp([-inf, ...]) and a
    # per-state GPU-to-CPU synchronization.  The clamped inactive branch has
    # zero derivative and torch.where restores the exact -inf sentinel.
    maximum = stacked.max()
    reachable = torch.isfinite(maximum)
    safe_maximum = torch.where(
        reachable,
        maximum,
        torch.zeros_like(maximum),
    )
    exponential_sum = torch.exp(stacked - safe_maximum).sum()
    safe_value = safe_maximum + torch.log(
        exponential_sum.clamp_min(torch.finfo(stacked.dtype).tiny)
    )
    return torch.where(
        reachable,
        safe_value,
        torch.full_like(safe_value, float("-inf")),
    )


def _vector_logsumexp(stacked, dim):
    """Stable log-sum-exp that keeps unreachable vector states at ``-inf``."""
    maximum = stacked.max(dim=dim).values
    reachable = torch.isfinite(maximum)
    safe_maximum = torch.where(
        reachable,
        maximum,
        torch.zeros_like(maximum),
    )
    exponential_sum = torch.exp(
        stacked - safe_maximum.unsqueeze(dim)
    ).sum(dim=dim)
    safe_value = safe_maximum + torch.log(
        exponential_sum.clamp_min(torch.finfo(stacked.dtype).tiny)
    )
    return torch.where(
        reachable,
        safe_value,
        torch.full_like(safe_value, float("-inf")),
    )


def ctc_forward_backward(log_probs, targets, blank_id=0):
    """Run exact log-domain CTC forward-backward for one labelled sequence.

    Args:
        log_probs: Normalized log probabilities with shape ``[T, C]``.
        targets: Ground-truth non-blank class ids with shape ``[U]``.
        blank_id: CTC blank class.

    Returns:
        :class:`CTCForwardBackwardResult`.  State posterior has shape
        ``[T, 2 * U + 1]`` and sums to one at each time step.
    """
    targets = targets.to(device=log_probs.device, dtype=torch.long)
    _validate_single_sequence(log_probs, targets, blank_id)
    expanded = expand_ctc_targets(targets, blank_id)
    time_steps = log_probs.size(0)
    num_states = expanded.numel()
    negative_inf = log_probs.new_tensor(float("-inf"))
    emissions = log_probs.index_select(1, expanded)

    if num_states == 1:
        first_alpha = emissions[0, :1]
    else:
        first_alpha = torch.cat(
            [
                emissions[0, :2],
                negative_inf.expand(num_states - 2),
            ]
        )
    alpha_rows = [first_alpha]
    skip_into_state = torch.zeros(
        num_states,
        dtype=torch.bool,
        device=log_probs.device,
    )
    if num_states > 2:
        skip_into_state[2:] = (
            (expanded[2:] != int(blank_id))
            & (expanded[2:] != expanded[:-2])
        )

    for time_index in range(1, time_steps):
        previous = alpha_rows[-1]
        advance_one = torch.cat(
            [negative_inf.expand(1), previous[:-1]]
        )
        advance_two = torch.cat(
            [negative_inf.expand(min(2, num_states)), previous[:-2]]
        )
        advance_two = torch.where(
            skip_into_state,
            advance_two,
            negative_inf,
        )
        transitions = torch.stack(
            [previous, advance_one, advance_two],
            dim=0,
        )
        alpha_rows.append(
            _vector_logsumexp(transitions, dim=0)
            + emissions[time_index]
        )
    alpha = torch.stack(alpha_rows)

    if num_states == 1:
        log_likelihood = alpha[-1, 0]
    else:
        log_likelihood = torch.logsumexp(alpha[-1, -2:], dim=0)
    if not torch.isfinite(log_likelihood):
        raise ValueError(
            "the target has no valid CTC alignment for the supplied time length"
        )

    if num_states == 1:
        final_beta = log_probs.new_zeros(1)
    else:
        final_beta = torch.cat(
            [
                negative_inf.expand(num_states - 2),
                log_probs.new_zeros(2),
            ]
        )
    beta_rows_reversed = [final_beta]
    skip_from_state = torch.zeros(
        num_states,
        dtype=torch.bool,
        device=log_probs.device,
    )
    if num_states > 2:
        skip_from_state[:-2] = (
            (expanded[2:] != int(blank_id))
            & (expanded[2:] != expanded[:-2])
        )

    for time_index in range(time_steps - 2, -1, -1):
        following = beta_rows_reversed[-1]
        next_emissions = emissions[time_index + 1]
        stay = next_emissions + following
        advance_one = torch.cat(
            [
                next_emissions[1:] + following[1:],
                negative_inf.expand(1),
            ]
        )
        advance_two = torch.cat(
            [
                next_emissions[2:] + following[2:],
                negative_inf.expand(min(2, num_states)),
            ]
        )
        advance_two = torch.where(
            skip_from_state,
            advance_two,
            negative_inf,
        )
        beta_rows_reversed.append(
            _vector_logsumexp(
                torch.stack([stay, advance_one, advance_two], dim=0),
                dim=0,
            )
        )
    beta = torch.stack(list(reversed(beta_rows_reversed)))

    state_log_posterior = alpha + beta - log_likelihood
    state_posterior = torch.exp(state_log_posterior)
    # A final normalization absorbs harmless round-off from long log recurrences.
    state_posterior = state_posterior / state_posterior.sum(
        dim=-1,
        keepdim=True,
    ).clamp_min(torch.finfo(state_posterior.dtype).tiny)
    state_log_posterior = torch.where(
        state_posterior > 0,
        state_posterior.log(),
        torch.full_like(state_posterior, float("-inf")),
    )
    return CTCForwardBackwardResult(
        log_likelihood=log_likelihood,
        state_log_posterior=state_log_posterior,
        state_posterior=state_posterior,
        expanded_targets=expanded,
    )


class CTCPathPosteriorKDLoss(nn.Module):
    """KL distillation between teacher and student CTC path posteriors."""

    def __init__(
        self,
        teacher_to_student_map,
        teacher_blank_id=0,
        student_blank_id=2004,
        temperature=1.0,
        epsilon=1e-7,
    ):
        super().__init__()
        class_map = torch.as_tensor(teacher_to_student_map, dtype=torch.long)
        if class_map.ndim != 1 or class_map.numel() <= 1:
            raise ValueError(
                "teacher_to_student_map must be a non-empty 1D class map"
            )
        if torch.any(class_map < 0):
            raise ValueError("teacher_to_student_map cannot contain negative ids")
        if class_map.unique().numel() != class_map.numel():
            raise ValueError("teacher_to_student_map must be one-to-one")
        if not 0 <= int(teacher_blank_id) < class_map.numel():
            raise ValueError("teacher_blank_id is outside the class map")
        if class_map[int(teacher_blank_id)].item() != int(student_blank_id):
            raise ValueError(
                "teacher blank must map to the configured student blank"
            )
        if float(temperature) <= 0:
            raise ValueError("temperature must be positive")
        if not 0 < float(epsilon) < 1:
            raise ValueError("epsilon must be between zero and one")

        inverse_size = int(class_map.max().item()) + 1
        student_to_teacher = torch.full(
            (inverse_size,),
            -1,
            dtype=torch.long,
        )
        student_to_teacher[class_map] = torch.arange(class_map.numel())
        self.teacher_blank_id = int(teacher_blank_id)
        self.student_blank_id = int(student_blank_id)
        self.temperature = float(temperature)
        self.epsilon = float(epsilon)
        self.register_buffer(
            "teacher_to_student_map",
            class_map,
            persistent=False,
        )
        self.register_buffer(
            "student_to_teacher_map",
            student_to_teacher,
            persistent=False,
        )
        self.last_diagnostics = {}

    def _map_targets_to_teacher(self, student_targets):
        if student_targets.numel() == 0:
            return student_targets.to(dtype=torch.long)
        if (
            torch.any(student_targets < 0)
            or torch.any(student_targets >= self.student_to_teacher_map.numel())
        ):
            raise ValueError(
                "a ground-truth target is absent from the teacher vocabulary"
            )
        teacher_targets = self.student_to_teacher_map[
            student_targets.to(dtype=torch.long)
        ]
        if torch.any(teacher_targets < 0):
            raise ValueError(
                "a ground-truth target is absent from the teacher vocabulary"
            )
        if torch.any(teacher_targets == self.teacher_blank_id):
            raise ValueError("ground-truth targets cannot contain CTC blank")
        return teacher_targets

    @staticmethod
    def _align_state_posterior(posterior, output_length):
        if posterior.size(0) == int(output_length):
            return posterior
        aligned = F.interpolate(
            posterior.transpose(0, 1).unsqueeze(0),
            size=int(output_length),
            mode="linear",
            align_corners=False,
        )
        return aligned.squeeze(0).transpose(0, 1)

    def forward(
        self,
        student_logits,
        teacher_logits,
        gloss_ids,
        student_lengths,
        teacher_lengths,
        gloss_lengths,
    ):
        if student_logits.ndim != 3 or teacher_logits.ndim != 3:
            raise ValueError("student_logits and teacher_logits must be [B,T,C]")
        if student_logits.size(0) != teacher_logits.size(0):
            raise ValueError("teacher and student batch sizes must match")
        if teacher_logits.size(-1) != self.teacher_to_student_map.numel():
            raise ValueError("teacher logits do not match the vocabulary map")
        if student_logits.size(-1) <= self.student_blank_id:
            raise ValueError("student blank is outside student logits")
        batch_size = student_logits.size(0)
        for name, value in {
            "student_lengths": student_lengths,
            "teacher_lengths": teacher_lengths,
            "gloss_lengths": gloss_lengths,
        }.items():
            if value.ndim != 1 or value.numel() != batch_size:
                raise ValueError(f"{name} must contain one value per sample")
        if gloss_ids.ndim != 2 or gloss_ids.size(0) != batch_size:
            raise ValueError("gloss_ids must have shape [B, G]")

        sample_losses = []
        teacher_entropies = []
        skipped_samples = 0
        skipped_teacher_alignment = 0
        skipped_student_alignment = 0
        for sample_index in range(batch_size):
            student_length = int(student_lengths[sample_index].item())
            teacher_length = int(teacher_lengths[sample_index].item())
            target_length = int(gloss_lengths[sample_index].item())
            if not 0 < student_length <= student_logits.size(1):
                raise ValueError("student length is outside the padded timeline")
            if not 0 < teacher_length <= teacher_logits.size(1):
                raise ValueError("teacher length is outside the padded timeline")
            if not 0 <= target_length <= gloss_ids.size(1):
                raise ValueError("gloss length is outside the padded targets")

            student_targets = gloss_ids[
                sample_index,
                :target_length,
            ].to(device=student_logits.device, dtype=torch.long)
            teacher_targets = self._map_targets_to_teacher(
                student_targets.to(self.student_to_teacher_map.device)
            ).to(teacher_logits.device)
            minimum_time_steps = _minimum_ctc_time_steps(student_targets)
            teacher_alignment_invalid = teacher_length < minimum_time_steps
            student_alignment_invalid = student_length < minimum_time_steps
            if teacher_alignment_invalid or student_alignment_invalid:
                skipped_samples += 1
                skipped_teacher_alignment += int(teacher_alignment_invalid)
                skipped_student_alignment += int(student_alignment_invalid)
                continue
            student_log_probs = F.log_softmax(
                student_logits[
                    sample_index,
                    :student_length,
                ].float()
                / self.temperature,
                dim=-1,
            )
            with torch.no_grad():
                teacher_log_probs = F.log_softmax(
                    teacher_logits[
                        sample_index,
                        :teacher_length,
                    ].detach().float()
                    / self.temperature,
                    dim=-1,
                )
                teacher_result = ctc_forward_backward(
                    teacher_log_probs,
                    teacher_targets,
                    blank_id=self.teacher_blank_id,
                )
                teacher_posterior = self._align_state_posterior(
                    teacher_result.state_posterior,
                    student_length,
                )
                teacher_posterior = teacher_posterior.clamp_min(self.epsilon)
                teacher_posterior = teacher_posterior / (
                    teacher_posterior.sum(dim=-1, keepdim=True)
                )

            student_result = ctc_forward_backward(
                student_log_probs,
                student_targets,
                blank_id=self.student_blank_id,
            )
            student_posterior = student_result.state_posterior.clamp_min(
                self.epsilon
            )
            student_posterior = student_posterior / student_posterior.sum(
                dim=-1,
                keepdim=True,
            )
            per_time_kl = (
                teacher_posterior
                * (teacher_posterior.log() - student_posterior.log())
            ).sum(dim=-1)
            sample_losses.append(per_time_kl.mean())
            teacher_entropies.append(
                -(
                    teacher_posterior * teacher_posterior.log()
                ).sum(dim=-1).mean()
            )

        if not sample_losses:
            zero_loss = student_logits.sum() * 0
            self.last_diagnostics = {
                "valid_samples": 0,
                "skipped_samples": skipped_samples,
                "skipped_teacher_alignment": skipped_teacher_alignment,
                "skipped_student_alignment": skipped_student_alignment,
                "teacher_path_entropy": zero_loss.detach(),
            }
            return zero_loss
        loss = torch.stack(sample_losses).mean() * (self.temperature ** 2)
        self.last_diagnostics = {
            "valid_samples": len(sample_losses),
            "skipped_samples": skipped_samples,
            "skipped_teacher_alignment": skipped_teacher_alignment,
            "skipped_student_alignment": skipped_student_alignment,
            "teacher_path_entropy": torch.stack(teacher_entropies)
            .mean()
            .detach(),
        }
        return loss
