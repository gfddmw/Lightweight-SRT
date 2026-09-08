"""Training-only multi-level distillation from cached CorrNet+ outputs."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ctc_path_kd import CTCPathPosteriorKDLoss


class CorrNetMultiLevelKDLoss(nn.Module):
    """Distill full posteriors and temporal CTC cues from CorrNet+.

    The teacher is temporally interpolated per sample using only valid cached
    frames.  All teacher probabilities are detached.  The returned component
    dictionary makes it possible to audit that every requested signal is
    active during training.
    """

    component_names = ("frame", "path", "blank", "peak", "boundary")

    def __init__(
        self,
        teacher_to_student_map,
        *,
        teacher_blank_id=0,
        student_blank_id=2004,
        temperature=2.0,
        frame_weight=0.25,
        path_weight=1.0,
        blank_weight=0.25,
        peak_weight=0.2,
        boundary_weight=0.1,
        min_teacher_confidence=0.0,
        min_target_similarity=0.0,
        confidence_weighted=False,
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
        for name, value in {
            "min_teacher_confidence": min_teacher_confidence,
            "min_target_similarity": min_target_similarity,
        }.items():
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")

        weights = {
            "frame": frame_weight,
            "path": path_weight,
            "blank": blank_weight,
            "peak": peak_weight,
            "boundary": boundary_weight,
        }
        self.weights = {name: float(value) for name, value in weights.items()}
        if any(value < 0 for value in self.weights.values()):
            raise ValueError("CorrNet multi-level KD weights must be non-negative")
        if not any(value > 0 for value in self.weights.values()):
            raise ValueError("at least one CorrNet multi-level KD weight is required")

        self.teacher_blank_id = int(teacher_blank_id)
        self.student_blank_id = int(student_blank_id)
        self.student_num_classes = int(class_map.max().item()) + 1
        self.temperature = float(temperature)
        self.epsilon = float(epsilon)
        self.min_teacher_confidence = float(min_teacher_confidence)
        self.min_target_similarity = float(min_target_similarity)
        self.confidence_weighted = bool(confidence_weighted)
        self.register_buffer(
            "teacher_to_student_map",
            class_map,
            persistent=False,
        )
        self.path_loss = CTCPathPosteriorKDLoss(
            teacher_to_student_map=class_map,
            teacher_blank_id=teacher_blank_id,
            student_blank_id=student_blank_id,
            temperature=temperature,
            epsilon=epsilon,
        )
        self.last_diagnostics = {}

    @staticmethod
    def _normalized_edit_similarity(reference, hypothesis):
        reference = [int(token) for token in reference]
        hypothesis = [int(token) for token in hypothesis]
        previous = list(range(len(hypothesis) + 1))
        for reference_index, reference_token in enumerate(reference, start=1):
            current = [reference_index]
            for hypothesis_index, hypothesis_token in enumerate(
                hypothesis,
                start=1,
            ):
                current.append(
                    min(
                        current[-1] + 1,
                        previous[hypothesis_index] + 1,
                        previous[hypothesis_index - 1]
                        + int(reference_token != hypothesis_token),
                    )
                )
            previous = current
        distance = previous[-1]
        denominator = max(len(reference), len(hypothesis), 1)
        return max(0.0, min(1.0, 1.0 - distance / denominator))

    def _teacher_gate(self, teacher_logits, target_ids):
        probabilities = F.softmax(teacher_logits.detach().float(), dim=-1)
        max_probabilities, teacher_ids = probabilities.max(dim=-1)
        confidence = float(max_probabilities.mean().item())

        decoded_student_ids = []
        previous_teacher_id = None
        class_map = self.teacher_to_student_map.to(teacher_ids.device)
        for teacher_id_tensor in teacher_ids:
            teacher_id = int(teacher_id_tensor.item())
            if (
                teacher_id != self.teacher_blank_id
                and teacher_id != previous_teacher_id
            ):
                decoded_student_ids.append(int(class_map[teacher_id].item()))
            previous_teacher_id = teacher_id
        similarity = self._normalized_edit_similarity(
            target_ids.detach().cpu().tolist(),
            decoded_student_ids,
        )
        if confidence < self.min_teacher_confidence:
            return False, confidence, similarity, "low_confidence", 0.0
        if similarity < self.min_target_similarity:
            return False, confidence, similarity, "target_similarity", 0.0
        sample_weight = confidence * similarity if self.confidence_weighted else 1.0
        return True, confidence, similarity, "accepted", sample_weight

    @staticmethod
    def _weighted_mean(values, weights, zero):
        if not values:
            return zero
        weight_tensor = values[0].new_tensor(weights)
        return torch.sum(torch.stack(values) * weight_tensor) / weight_tensor.sum()

    def _aligned_teacher_logits(self, logits, output_length):
        if logits.size(0) == int(output_length):
            return logits
        return F.interpolate(
            logits.transpose(0, 1).unsqueeze(0),
            size=int(output_length),
            mode="linear",
            align_corners=False,
        ).squeeze(0).transpose(0, 1)

    def _map_teacher_probabilities(self, teacher_logits, student_num_classes):
        teacher_probabilities = F.softmax(
            teacher_logits.detach().float() / self.temperature,
            dim=-1,
        )
        mapped = teacher_probabilities.new_zeros(
            teacher_probabilities.size(0),
            int(student_num_classes),
        )
        mapped.index_copy_(
            -1,
            self.teacher_to_student_map.to(teacher_probabilities.device),
            teacher_probabilities,
        )
        return mapped

    def _categorical_kl(self, teacher_probs, student_probs):
        teacher = teacher_probs.clamp_min(self.epsilon)
        student = student_probs.clamp_min(self.epsilon)
        return (teacher * (teacher.log() - student.log())).sum(dim=-1)

    def _blank_kl(self, teacher_probs, student_probs):
        teacher_blank = teacher_probs[..., self.student_blank_id].clamp(
            self.epsilon,
            1.0 - self.epsilon,
        )
        student_blank = student_probs[..., self.student_blank_id].clamp(
            self.epsilon,
            1.0 - self.epsilon,
        )
        return (
            teacher_blank * (teacher_blank.log() - student_blank.log())
            + (1.0 - teacher_blank)
            * (
                (1.0 - teacher_blank).log()
                - (1.0 - student_blank).log()
            )
        ).mean()

    def _peak_kl(self, teacher_probs, student_probs, target_ids):
        student_ids = torch.unique(target_ids.to(teacher_probs.device).long())
        student_ids = student_ids[student_ids != self.student_blank_id]
        student_ids = student_ids[
            (student_ids >= 0) & (student_ids < student_probs.size(-1))
        ]
        if student_ids.numel() == 0:
            return student_probs.sum() * 0.0
        teacher_gloss = teacher_probs.index_select(-1, student_ids)
        student_gloss = student_probs.index_select(-1, student_ids)

        class_mass = teacher_gloss.sum(dim=0)
        active_mass = class_mass.sum()
        if active_mass <= self.epsilon:
            return student_probs.sum() * 0.0
        class_weights = class_mass / active_mass
        teacher_time = teacher_gloss / class_mass.clamp_min(
            self.epsilon
        ).unsqueeze(0)
        student_time = student_gloss / student_gloss.sum(dim=0).clamp_min(
            self.epsilon
        ).unsqueeze(0)
        per_class_kl = (
            teacher_time.clamp_min(self.epsilon)
            * (
                teacher_time.clamp_min(self.epsilon).log()
                - student_time.clamp_min(self.epsilon).log()
            )
        ).sum(dim=0)
        return torch.sum(class_weights * per_class_kl)

    @staticmethod
    def _boundary_strength(probabilities):
        if probabilities.size(0) < 2:
            return probabilities.new_zeros(0)
        return 0.5 * torch.abs(
            probabilities[1:] - probabilities[:-1]
        ).sum(dim=-1)

    def _validate_forward_inputs(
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
        if student_logits.size(-1) < self.student_num_classes:
            raise ValueError("student logits do not contain all mapped classes")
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

    def forward(
        self,
        student_logits,
        teacher_logits,
        gloss_ids,
        student_lengths,
        teacher_lengths,
        gloss_lengths,
    ):
        self._validate_forward_inputs(
            student_logits,
            teacher_logits,
            gloss_ids,
            student_lengths,
            teacher_lengths,
            gloss_lengths,
        )
        component_samples = {
            name: [] for name in ("frame", "blank", "peak", "boundary")
        }
        accepted_indices = []
        sample_weights = []
        teacher_confidences = []
        target_similarities = []
        rejected_low_confidence = 0
        rejected_target_similarity = 0
        for sample_index in range(student_logits.size(0)):
            student_length = int(student_lengths[sample_index].item())
            teacher_length = int(teacher_lengths[sample_index].item())
            if not 0 < student_length <= student_logits.size(1):
                raise ValueError("student length is outside the padded timeline")
            if not 0 < teacher_length <= teacher_logits.size(1):
                raise ValueError("teacher length is outside the padded timeline")
            target_length = int(gloss_lengths[sample_index].item())
            if not 0 <= target_length <= gloss_ids.size(1):
                raise ValueError("gloss length is outside the padded targets")

            accepted, confidence, similarity, reason, sample_weight = (
                self._teacher_gate(
                    teacher_logits[sample_index, :teacher_length],
                    gloss_ids[sample_index, :target_length],
                )
            )
            teacher_confidences.append(confidence)
            target_similarities.append(similarity)
            if not accepted:
                rejected_low_confidence += int(reason == "low_confidence")
                rejected_target_similarity += int(reason == "target_similarity")
                continue
            accepted_indices.append(sample_index)
            sample_weights.append(sample_weight)

            aligned_teacher = self._aligned_teacher_logits(
                teacher_logits[sample_index, :teacher_length],
                student_length,
            )
            teacher_probs = self._map_teacher_probabilities(
                aligned_teacher,
                student_logits.size(-1),
            )
            student_probs = F.softmax(
                student_logits[sample_index, :student_length].float()
                / self.temperature,
                dim=-1,
            )
            component_samples["frame"].append(
                self._categorical_kl(teacher_probs, student_probs).mean()
                * (self.temperature ** 2)
            )
            component_samples["blank"].append(
                self._blank_kl(teacher_probs, student_probs)
                * (self.temperature ** 2)
            )
            component_samples["peak"].append(
                self._peak_kl(
                    teacher_probs,
                    student_probs,
                    gloss_ids[
                        sample_index,
                        :int(gloss_lengths[sample_index].item()),
                    ],
                )
                * (self.temperature ** 2)
            )
            teacher_boundary = self._boundary_strength(teacher_probs)
            student_boundary = self._boundary_strength(student_probs)
            if teacher_boundary.numel():
                boundary_loss = F.smooth_l1_loss(
                    student_boundary,
                    teacher_boundary,
                )
            else:
                boundary_loss = student_probs.sum() * 0.0
            component_samples["boundary"].append(boundary_loss)

        zero = student_logits.sum() * 0.0
        components = {
            name: self._weighted_mean(values, sample_weights, zero)
            for name, values in component_samples.items()
        }
        path_losses = []
        path_teacher_entropies = []
        path_skipped_samples = 0
        path_skipped_teacher_alignment = 0
        path_skipped_student_alignment = 0
        for sample_index in accepted_indices:
            path_losses.append(
                self.path_loss(
                    student_logits[sample_index:sample_index + 1],
                    teacher_logits[sample_index:sample_index + 1],
                    gloss_ids[sample_index:sample_index + 1],
                    student_lengths[sample_index:sample_index + 1],
                    teacher_lengths[sample_index:sample_index + 1],
                    gloss_lengths[sample_index:sample_index + 1],
                )
            )
            path_diagnostics = self.path_loss.last_diagnostics
            path_skipped_samples += int(path_diagnostics["skipped_samples"])
            path_skipped_teacher_alignment += int(
                path_diagnostics["skipped_teacher_alignment"]
            )
            path_skipped_student_alignment += int(
                path_diagnostics["skipped_student_alignment"]
            )
            if path_diagnostics["valid_samples"]:
                path_teacher_entropies.append(
                    path_diagnostics["teacher_path_entropy"]
                )
        components["path"] = self._weighted_mean(
            path_losses,
            sample_weights,
            zero,
        )
        total = sum(
            self.weights[name] * components[name]
            for name in self.component_names
        )
        self.last_diagnostics = {
            "valid_samples": len(accepted_indices),
            "accepted_samples": len(accepted_indices),
            "rejected_samples": student_logits.size(0) - len(accepted_indices),
            "rejected_low_confidence": rejected_low_confidence,
            "rejected_target_similarity": rejected_target_similarity,
            "mean_teacher_confidence": (
                sum(teacher_confidences) / len(teacher_confidences)
                if teacher_confidences else 0.0
            ),
            "mean_target_similarity": (
                sum(target_similarities) / len(target_similarities)
                if target_similarities else 0.0
            ),
            "path": {
                "valid_samples": len(path_losses) - path_skipped_samples,
                "skipped_samples": path_skipped_samples,
                "skipped_teacher_alignment": path_skipped_teacher_alignment,
                "skipped_student_alignment": path_skipped_student_alignment,
                "teacher_path_entropy": (
                    torch.stack(path_teacher_entropies).mean()
                    if path_teacher_entropies else zero.detach()
                ),
            },
        }
        return {"total": total, **components}
