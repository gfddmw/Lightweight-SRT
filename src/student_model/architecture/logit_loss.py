#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Retained CSL-Daily objectives: ground-truth CTC and native-frame KD."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SequenceKDLoss(nn.Module):
    """Align a student-native teacher posterior to the student timeline."""

    def __init__(
        self,
        teacher_to_student_map,
        temperature=2.0,
        student_num_classes=2005,
        teacher_blank=2004,
        exclude_blank=False,
    ):
        super().__init__()
        class_map = torch.as_tensor(teacher_to_student_map, dtype=torch.long)
        if class_map.ndim != 1 or class_map.numel() == 0:
            raise ValueError("teacher_to_student_map must be a non-empty 1D tensor")
        if class_map.min().item() < 0:
            raise ValueError("teacher_to_student_map cannot contain negative ids")
        if class_map.unique().numel() != class_map.numel():
            raise ValueError("teacher_to_student_map must be one-to-one")
        if int(class_map.max().item()) >= int(student_num_classes):
            raise ValueError("teacher_to_student_map exceeds student_num_classes")
        if not 0 <= int(teacher_blank) < class_map.numel():
            raise ValueError("teacher_blank is outside the teacher vocabulary")
        if float(temperature) <= 0:
            raise ValueError("temperature must be positive")

        self.temperature = float(temperature)
        self.student_num_classes = int(student_num_classes)
        self.teacher_blank = int(teacher_blank)
        self.exclude_blank = bool(exclude_blank)
        self.register_buffer("teacher_to_student_map", class_map, persistent=False)

    def _align_temporal(
        self,
        student_logits,
        teacher_logits,
        student_lengths,
        teacher_lengths,
    ):
        batch_size, student_time, _ = student_logits.shape
        teacher_time = teacher_logits.size(1)
        aligned = teacher_logits.new_zeros(
            batch_size,
            student_time,
            teacher_logits.size(2),
        )
        for index in range(batch_size):
            student_length = min(int(student_lengths[index]), student_time)
            teacher_length = min(int(teacher_lengths[index]), teacher_time)
            if student_length <= 0 or teacher_length <= 0:
                continue
            valid = teacher_logits[index, :teacher_length].transpose(0, 1)[None]
            if teacher_length != student_length:
                valid = F.interpolate(
                    valid,
                    size=student_length,
                    mode="linear",
                    align_corners=False,
                )
            aligned[index, :student_length] = valid[0].transpose(0, 1)
        return aligned

    def forward(
        self,
        student_logits,
        teacher_logits,
        student_lengths,
        teacher_lengths,
    ):
        if student_logits.ndim != 3 or teacher_logits.ndim != 3:
            raise ValueError("student_logits and teacher_logits must be [B,T,C]")
        if teacher_logits.size(-1) != self.teacher_to_student_map.numel():
            raise ValueError("teacher logits do not match the native class map")
        if student_logits.size(-1) != self.student_num_classes:
            raise ValueError("student logits do not match student_num_classes")

        teacher_aligned = self._align_temporal(
            student_logits,
            teacher_logits,
            student_lengths,
            teacher_lengths,
        )
        valid = (
            torch.arange(student_logits.size(1), device=student_logits.device)[None]
            < student_lengths[:, None]
        ) & (teacher_lengths[:, None] > 0)

        teacher_ids = torch.arange(
            self.teacher_to_student_map.numel(),
            device=student_logits.device,
        )
        if self.exclude_blank:
            teacher_ids = teacher_ids[teacher_ids != self.teacher_blank]
        student_ids = self.teacher_to_student_map.index_select(0, teacher_ids)
        student_selected = student_logits.index_select(-1, student_ids)
        teacher_selected = teacher_aligned.index_select(-1, teacher_ids)

        temperature = self.temperature
        student_log_probs = F.log_softmax(student_selected / temperature, dim=-1)
        teacher_probs = F.softmax(teacher_selected / temperature, dim=-1).detach()
        per_frame = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction="none",
        ).sum(dim=-1)
        return (
            (per_frame * valid).sum()
            / valid.sum().clamp(min=1)
            * (temperature ** 2)
        )


class CTCWindowKDLoss(SequenceKDLoss):
    """Match informative teacher CTC frames to nearby student frames.

    CTC emissions are not tied to one unique frame.  This objective keeps the
    native vocabulary contract but lets every teacher frame select the lowest
    KL match in a bounded student-time window.  Frames dominated by the CTC
    blank can be down-weighted without removing blank from the distribution.
    """

    def __init__(
        self,
        teacher_to_student_map,
        temperature=2.0,
        student_num_classes=2005,
        teacher_blank=2004,
        exclude_blank=False,
        window_radius=2,
        blank_frame_weight=0.1,
    ):
        super().__init__(
            teacher_to_student_map=teacher_to_student_map,
            temperature=temperature,
            student_num_classes=student_num_classes,
            teacher_blank=teacher_blank,
            exclude_blank=exclude_blank,
        )
        window_radius = int(window_radius)
        blank_frame_weight = float(blank_frame_weight)
        if window_radius < 0:
            raise ValueError("window_radius must be non-negative")
        if not 0.0 <= blank_frame_weight <= 1.0:
            raise ValueError("blank_frame_weight must be in [0, 1]")
        self.window_radius = window_radius
        self.blank_frame_weight = blank_frame_weight

    def forward(
        self,
        student_logits,
        teacher_logits,
        student_lengths,
        teacher_lengths,
    ):
        if student_logits.ndim != 3 or teacher_logits.ndim != 3:
            raise ValueError("student_logits and teacher_logits must be [B,T,C]")
        if teacher_logits.size(-1) != self.teacher_to_student_map.numel():
            raise ValueError("teacher logits do not match the native class map")
        if student_logits.size(-1) != self.student_num_classes:
            raise ValueError("student logits do not match student_num_classes")

        teacher_aligned = self._align_temporal(
            student_logits,
            teacher_logits,
            student_lengths,
            teacher_lengths,
        )
        teacher_ids = torch.arange(
            self.teacher_to_student_map.numel(),
            device=student_logits.device,
        )
        if self.exclude_blank:
            teacher_ids = teacher_ids[teacher_ids != self.teacher_blank]
        student_ids = self.teacher_to_student_map.index_select(0, teacher_ids)

        temperature = self.temperature
        student_selected = student_logits.index_select(-1, student_ids)
        teacher_selected = teacher_aligned.index_select(-1, teacher_ids)
        student_log_probs = F.log_softmax(
            student_selected / temperature,
            dim=-1,
        )
        teacher_probs = F.softmax(
            teacher_selected / temperature,
            dim=-1,
        ).detach()
        teacher_full_probs = F.softmax(
            teacher_aligned / temperature,
            dim=-1,
        ).detach()

        time = student_logits.size(1)
        positions = torch.arange(time, device=student_logits.device)[None]
        clamped_student_lengths = student_lengths.clamp(min=0, max=time)
        teacher_valid = (
            positions < clamped_student_lengths[:, None]
        ) & (teacher_lengths[:, None] > 0)

        candidates = []
        for shift in range(-self.window_radius, self.window_radius + 1):
            shifted_student = torch.roll(
                student_log_probs,
                shifts=-shift,
                dims=1,
            )
            student_positions = positions + shift
            shift_valid = teacher_valid & (student_positions >= 0) & (
                student_positions < clamped_student_lengths[:, None]
            )
            per_frame = F.kl_div(
                shifted_student,
                teacher_probs,
                reduction="none",
            ).sum(dim=-1)
            candidates.append(per_frame.masked_fill(~shift_valid, float("inf")))

        best_per_frame = torch.stack(candidates, dim=-1).min(dim=-1).values
        blank_probability = teacher_full_probs[..., self.teacher_blank]
        frame_weights = self.blank_frame_weight + (
            1.0 - self.blank_frame_weight
        ) * (1.0 - blank_probability)
        valid_weights = frame_weights * teacher_valid
        return (
            (best_per_frame.masked_fill(~teacher_valid, 0.0) * valid_weights).sum()
            / valid_weights.sum().clamp(min=torch.finfo(valid_weights.dtype).eps)
            * (temperature ** 2)
        )


@torch.no_grad()
def ctc_viterbi_states(log_probs, targets, blank):
    """Return CPU CTC state positions for the best legal GT-constrained path.

    Odd states represent occurrences, not vocabulary IDs. Repeated words must
    cross a blank state. Impossible alignments return None; no time stretching.
    Only the compact [T, 2*U+1] emissions are transferred to CPU for the DP.
    """
    if log_probs.ndim != 2 or targets.ndim != 1:
        raise ValueError("CTC alignment requires [T,C] probabilities and [U] targets")
    targets = targets.to(device=log_probs.device, dtype=torch.long)
    if not 0 <= blank < log_probs.shape[1]:
        raise ValueError("invalid CTC blank")
    if ((targets < 0) | (targets >= log_probs.shape[1]) | (targets == blank)).any():
        raise ValueError("CTC targets must be valid non-blank IDs")
    time = log_probs.shape[0]
    words = targets.numel()
    minimum = words + int((targets[1:] == targets[:-1]).sum())
    if time < minimum or time == 0:
        return None
    symbols = targets.new_full((2 * words + 1,), blank)
    symbols[1::2] = targets
    emissions = log_probs.index_select(1, symbols).float().cpu().numpy()
    if np.isnan(emissions).any() or np.isposinf(emissions).any():
        raise ValueError("non-finite CTC alignment emissions")
    symbols = symbols.cpu().numpy()
    states = len(symbols)
    skip = np.zeros(states, dtype=bool)
    skip[2:] = (symbols[2:] != blank) & (symbols[2:] != symbols[:-2])
    score = np.full(states, -np.inf, dtype=np.float64)
    score[:min(2, states)] = emissions[0, :min(2, states)]
    back = np.zeros((time, states), dtype=np.int8)
    for t in range(1, time):
        candidates = np.full((3, states), -np.inf)
        candidates[0] = score
        candidates[1, 1:] = score[:-1]
        candidates[2, 2:] = score[:-2]
        candidates[2, ~skip] = -np.inf
        back[t] = candidates.argmax(axis=0)
        score = candidates.max(axis=0) + emissions[t]
    end = states - 1 if states == 1 or score[-1] >= score[-2] else states - 2
    if not np.isfinite(score[end]):
        return None
    path = np.empty(time, dtype=np.int64)
    for t in range(time - 1, -1, -1):
        path[t] = end
        end -= int(back[t, end])
    return torch.from_numpy(path)


class CTCGlossKDLoss(SequenceKDLoss):
    """GT-ordered, occurrence-level posterior KD with detached alignments.

    Align each model independently to the same training transcript, pool each
    word occurrence's posteriors, then compare the non-blank distributions.
    Raw teacher target confidence gates and scales each term. Normalize over
    all GT occurrences so low coverage cannot amplify weak teacher evidence.
    """

    def __init__(self, *args, min_confidence=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        if not np.isfinite(min_confidence) or not 0 <= min_confidence <= 1:
            raise ValueError("min_confidence must be finite and in [0,1]")
        self.min_confidence = float(min_confidence)
        inverse = torch.full((self.student_num_classes,), -1, dtype=torch.long)
        inverse[self.teacher_to_student_map] = torch.arange(self.teacher_to_student_map.numel())
        self.register_buffer("student_to_teacher_map", inverse, persistent=False)
        self.last_diagnostics = {}

    def forward(self, student_logits, teacher_logits, student_lengths,
                teacher_lengths, gloss_ids, gloss_lengths):
        if student_logits.ndim != 3 or teacher_logits.ndim != 3:
            raise ValueError("student_logits and teacher_logits must be [B,T,C]")
        if student_logits.size(-1) != self.student_num_classes or (
            teacher_logits.size(-1) != self.teacher_to_student_map.numel()
        ):
            raise ValueError("logits do not match the class map")
        batch = student_logits.size(0)
        if teacher_logits.size(0) != batch or gloss_ids.ndim != 2 or gloss_ids.size(0) != batch:
            raise ValueError("batch and target shapes do not match")
        diagnostics = dict(total_tokens=0, accepted_tokens=0,
                           low_confidence_tokens=0, invalid_alignment_samples=0,
                           accepted_confidence_sum=0.0)
        total = student_logits.sum() * 0.0
        teacher_logits = teacher_logits.detach()
        teacher_ids = torch.arange(teacher_logits.size(-1), device=student_logits.device)
        teacher_ids = teacher_ids[teacher_ids != self.teacher_blank]
        student_ids = self.teacher_to_student_map[teacher_ids]
        student_blank = int(self.teacher_to_student_map[self.teacher_blank])
        for b in range(batch):
            sl, tl, gl = int(student_lengths[b]), int(teacher_lengths[b]), int(gloss_lengths[b])
            if not 0 <= sl <= student_logits.size(1) or not 0 <= tl <= teacher_logits.size(1):
                raise ValueError("logit lengths are outside padded tensors")
            if not 0 <= gl <= gloss_ids.size(1):
                raise ValueError("gloss length is outside target tensor")
            diagnostics['total_tokens'] += gl
            if gl == 0:
                continue
            target = gloss_ids[b, :gl].to(student_logits.device)
            if ((target < 0) | (target >= self.student_num_classes)).any():
                raise ValueError("invalid student gloss IDs")
            teacher_target = self.student_to_teacher_map[target]
            if (teacher_target < 0).any():
                raise ValueError("gloss is absent from teacher class map")
            s = student_logits[b, :sl].float()
            t = teacher_logits[b, :tl].float()
            raw_teacher = t.log_softmax(-1)
            spath = ctc_viterbi_states(s.detach().log_softmax(-1), target, student_blank)
            tpath = ctc_viterbi_states(raw_teacher, teacher_target, self.teacher_blank)
            if spath is None or tpath is None:
                diagnostics['invalid_alignment_samples'] += 1
                continue
            slog = (s / self.temperature).log_softmax(-1).index_select(-1, student_ids)
            tlog = (t / self.temperature).log_softmax(-1).index_select(-1, teacher_ids)
            for u in range(gl):
                si = (spath == 2 * u + 1).nonzero().flatten().to(s.device)
                ti = (tpath == 2 * u + 1).nonzero().flatten().to(t.device)
                confidence = raw_teacher[ti, teacher_target[u]].exp().mean()
                value = float(confidence)
                if value < self.min_confidence:
                    diagnostics['low_confidence_tokens'] += 1
                    continue
                # logsumexp pooling followed by normalization is the mean
                # posterior conditioned on non-blank (the mean factor cancels).
                student_word = slog[si].logsumexp(dim=0).log_softmax(dim=-1)
                teacher_word = tlog[ti].logsumexp(dim=0).softmax(dim=-1)
                total = total + confidence * F.kl_div(student_word, teacher_word, reduction='sum')
                diagnostics['accepted_tokens'] += 1
                diagnostics['accepted_confidence_sum'] += value
        self.last_diagnostics = diagnostics
        return total * self.temperature ** 2 / max(diagnostics['total_tokens'], 1)


class MultiTaskLoss(nn.Module):
    """The supported CSL-Daily loss: CTC plus optional native-frame KD."""

    def __init__(
        self,
        ctc_weight=1.0,
        kd_weight=0.0,
        hand_kd_weight=0.0,
        ce_weight=0.0,
        kd_temperature=2.0,
        ctc_blank=2004,
        teacher_to_student_map=None,
        student_num_classes=2005,
        teacher_blank=2004,
        kd_exclude_blank=False,
        kd_type="native_frame",
        kd_window_radius=2,
        kd_blank_frame_weight=0.1,
        kd_gloss_min_confidence=0.1,
        kd_preserve_weight=0.1,
        aux_ctc_weight=0.0,
        aux_ctc_in_channels=256,
        aux_ctc_infeasible_policy="error",
        ctc_normalization="legacy",
        local_gloss_weight=0.0,
        local_gloss_min_confidence=0.3,
        local_gloss_min_frames=1,
        local_gloss_in_channels=768,
        local_gloss_class_weights=None,
        conv_ctc_weight=0.0,
        va_weight=0.0,
        va_temperature=8.0,
        feat_kd_weight=0.0,
        student_feat_dim=512,
        teacher_feat_dim=512,
        hybrid_window_kd_weight=0.0,
        hybrid_window_radius=1,
        hybrid_blank_weight=0.05,
        aux_aed_weight=0.0,
        aux_aed_d_model=512,
        aux_aed_layers=2,
        aux_aed_nhead=8,
        aux_aed_dropout=0.2,
        aux_aed_label_smoothing=0.1,
        aux_aed_r2l_weight=0.3,
    ):
        super().__init__()
        if not np.isfinite(conv_ctc_weight) or conv_ctc_weight < 0:
            raise ValueError('conv_ctc_weight must be finite and non-negative')
        if not np.isfinite(va_weight) or va_weight < 0:
            raise ValueError('va_weight must be finite and non-negative')
        if not np.isfinite(va_temperature) or va_temperature <= 0:
            raise ValueError('va_temperature must be finite and positive')
        self.conv_ctc_weight = float(conv_ctc_weight)
        self.va_weight = float(va_weight)
        self.va_temperature = float(va_temperature)
        if not np.isfinite(feat_kd_weight) or feat_kd_weight < 0:
            raise ValueError('feat_kd_weight must be finite and non-negative')
        if not np.isfinite(hybrid_window_kd_weight) or hybrid_window_kd_weight < 0:
            raise ValueError('hybrid_window_kd_weight must be finite and non-negative')
        self.feat_kd_weight = float(feat_kd_weight)
        self.hybrid_window_kd_weight = float(hybrid_window_kd_weight)
        self.feat_kd_proj = None
        if self.feat_kd_weight > 0:
            self.feat_kd_proj = nn.Linear(int(student_feat_dim), int(teacher_feat_dim))
        self.hybrid_window_kd = None
        if self.hybrid_window_kd_weight > 0:
            tmap = teacher_to_student_map if teacher_to_student_map is not None else torch.arange(student_num_classes)
            self.hybrid_window_kd = CTCWindowKDLoss(
                teacher_to_student_map=tmap,
                temperature=kd_temperature,
                student_num_classes=student_num_classes,
                teacher_blank=teacher_blank,
                exclude_blank=kd_exclude_blank,
                window_radius=hybrid_window_radius,
                blank_frame_weight=hybrid_blank_weight,
            )
        if not np.isfinite(local_gloss_weight) or local_gloss_weight < 0:
            raise ValueError('local_gloss_weight must be finite and non-negative')
        if not np.isfinite(local_gloss_min_confidence) or not 0 <= local_gloss_min_confidence <= 1:
            raise ValueError('local_gloss_min_confidence must be finite and in [0,1]')
        if (isinstance(local_gloss_min_frames, bool)
                or not isinstance(local_gloss_min_frames, (int, np.integer))
                or local_gloss_min_frames < 1):
            raise ValueError('local_gloss_min_frames must be a positive integer')
        if (isinstance(local_gloss_in_channels, bool)
                or not isinstance(local_gloss_in_channels, (int, np.integer))
                or local_gloss_in_channels < 1):
            raise ValueError('local_gloss_in_channels must be a positive integer')
        if local_gloss_weight > 0 and aux_ctc_weight > 0:
            raise ValueError('local gloss classification cannot be combined with auxiliary CTC')
        self.local_gloss_weight = float(local_gloss_weight)
        self.local_gloss = None
        self.last_local_gloss_diagnostics = {}
        if self.local_gloss_weight > 0:
            from .local_gloss_classification import LocalGlossClassification
            self.local_gloss = LocalGlossClassification(
                in_channels=local_gloss_in_channels, num_classes=student_num_classes,
                blank=ctc_blank, min_confidence=local_gloss_min_confidence,
                min_frames=local_gloss_min_frames,
                class_weights=local_gloss_class_weights,
            )
        if not np.isfinite(aux_aed_weight) or aux_aed_weight < 0:
            raise ValueError('aux_aed_weight must be finite and non-negative')
        self.aux_aed_weight = float(aux_aed_weight)
        self.aux_aed = None
        self.last_aux_aed_diagnostics = {}
        if self.aux_aed_weight > 0:
            from .aux_gloss_decoder import BiDirectionalGlossAttentionDecoder
            self.aux_aed = BiDirectionalGlossAttentionDecoder(
                d_model=int(aux_aed_d_model),
                vocab_size=int(student_num_classes),
                nhead=int(aux_aed_nhead),
                num_layers=int(aux_aed_layers),
                dim_feedforward=2 * int(aux_aed_d_model),
                dropout=float(aux_aed_dropout),
                label_smoothing=float(aux_aed_label_smoothing),
                r2l_weight=float(aux_aed_r2l_weight),
                blank_id=int(ctc_blank),
            )
        if not np.isfinite(aux_ctc_weight) or aux_ctc_weight < 0:
            raise ValueError("aux_ctc_weight must be finite and non-negative")
        self.aux_ctc_weight = float(aux_ctc_weight)
        self.auxiliary_ctc = None
        if self.aux_ctc_weight > 0:
            from .auxiliary_ctc import BranchAuxiliaryCTC
            self.auxiliary_ctc = BranchAuxiliaryCTC(
                in_channels=aux_ctc_in_channels,
                num_classes=student_num_classes,
                blank=ctc_blank,
                infeasible_policy=aux_ctc_infeasible_policy,
            )
        if kd_type not in {"native_frame", "ctc_window", "ctc_gloss", "ctc_selective", "ctc_sequence"}:
            raise ValueError("unsupported kd_type")
        if ctc_normalization not in {"legacy", "token"}:
            raise ValueError("unsupported CTC normalization")
        if kd_type == 'ctc_sequence':
            if ctc_normalization != 'token':
                raise ValueError("sequence KD requires token CTC normalization")
            if not np.isfinite(kd_weight) or kd_weight <= 0:
                raise ValueError("sequence KD requires finite positive KD weight")
            if hand_kd_weight > 0 or aux_ctc_weight > 0 or ce_weight > 0:
                raise ValueError("sequence KD does not support hand KD, auxiliary CTC or CE")
        self.ctc_normalization = ctc_normalization
        if not np.isfinite(kd_preserve_weight) or kd_preserve_weight < 0:
            raise ValueError('kd_preserve_weight must be finite and non-negative')
        if kd_type == 'ctc_selective' and (kd_weight <= 0 or hand_kd_weight > 0):
            raise ValueError('selective KD requires positive fused KD and no hand KD')
        self.kd_preserve_weight = float(kd_preserve_weight)
        self.kd_type = kd_type
        self.last_kd_diagnostics = {}
        if min(
            float(ctc_weight),
            float(kd_weight),
            float(hand_kd_weight),
            float(ce_weight),
        ) < 0:
            raise ValueError("loss weights must be non-negative")
        if kd_type != 'ctc_sequence' and (kd_weight > 0 or hand_kd_weight > 0) and teacher_to_student_map is None:
            raise ValueError("native-frame KD requires a teacher class map")

        self.ctc_weight = float(ctc_weight)
        self.kd_weight = float(kd_weight)
        self.hand_kd_weight = float(hand_kd_weight)
        self.ce_weight = float(ce_weight)
        self.ctc_loss = nn.CTCLoss(blank=int(ctc_blank), zero_infinity=True,
                                  reduction='sum' if ctc_normalization == 'token' else 'mean')
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=0)
        self.kd_loss = None
        if kd_type == 'ctc_sequence':
            from .sequence_ctc_kd import NBestCTCKDLoss
            self.kd_loss = NBestCTCKDLoss(blank=ctc_blank, num_classes=student_num_classes)
        elif teacher_to_student_map is not None:
            from .selective_gloss_kd import SelectiveGlossKDLoss
            kd_loss_class = {"native_frame": SequenceKDLoss, "ctc_window": CTCWindowKDLoss,
                             "ctc_gloss": CTCGlossKDLoss,
                             "ctc_selective": SelectiveGlossKDLoss}[kd_type]
            kd_kwargs = {}
            if kd_type in {"ctc_gloss", "ctc_selective"}:
                kd_kwargs = {"min_confidence": kd_gloss_min_confidence}
            if kd_type == "ctc_window":
                kd_kwargs = {
                    "window_radius": kd_window_radius,
                    "blank_frame_weight": kd_blank_frame_weight,
                }
            self.kd_loss = kd_loss_class(
                teacher_to_student_map=teacher_to_student_map,
                temperature=kd_temperature,
                student_num_classes=student_num_classes,
                teacher_blank=teacher_blank,
                exclude_blank=kd_exclude_blank,
                **kd_kwargs,
            )

    def forward(
        self,
        student_logits,
        teacher_logits,
        gloss_ids,
        student_lengths,
        teacher_lengths,
        gloss_lengths,
        translation_logits=None,
        text_ids=None,
        hand_teacher_logits=None,
        hand_teacher_lengths=None,
        reference_logits=None,
        reference_lengths=None,
        branch_features=None,
        input_lengths=None,
        sequence_candidates=None,
        encoder_features=None,
        conv_logits=None,
        student_seq_feat=None,
        teacher_feats=None,
        teacher_feat_lengths=None,
        temporal_unscaled=None,
        kd_valid_mask=None,
    ):
        log_probs = F.log_softmax(student_logits, dim=-1).transpose(0, 1)
        ctc_value = self.ctc_loss(
            log_probs,
            gloss_ids,
            student_lengths,
            gloss_lengths,
        )
        if self.ctc_normalization == 'token':
            ctc_value = ctc_value / gloss_lengths.sum().clamp(min=1)
        losses = {"ctc": ctc_value}
        total = self.ctc_weight * ctc_value
        if self.conv_ctc_weight > 0:
            if conv_logits is None:
                raise ValueError("conv_logits is required when conv_ctc_weight > 0")
            conv_log_probs = F.log_softmax(conv_logits, dim=-1).transpose(0, 1)
            conv_ctc_value = self.ctc_loss(
                conv_log_probs,
                gloss_ids,
                student_lengths,
                gloss_lengths,
            )
            if self.ctc_normalization == 'token':
                conv_ctc_value = conv_ctc_value / gloss_lengths.sum().clamp(min=1)
            losses["conv_ctc"] = conv_ctc_value
            total = total + self.conv_ctc_weight * conv_ctc_value
        if self.va_weight > 0:
            if conv_logits is None:
                raise ValueError("conv_logits is required when va_weight > 0")
            if conv_logits.shape != student_logits.shape:
                raise ValueError(
                    f"conv_logits shape {tuple(conv_logits.shape)} must match "
                    f"student_logits shape {tuple(student_logits.shape)}"
                )
            tau = self.va_temperature
            va_log_probs = F.log_softmax(conv_logits / tau, dim=-1)
            va_target_probs = F.softmax(student_logits.detach() / tau, dim=-1)
            va_per_frame = F.kl_div(
                va_log_probs,
                va_target_probs,
                reduction="none",
            ).sum(dim=-1)
            valid = (
                torch.arange(student_logits.size(1), device=student_logits.device)[None]
                < student_lengths[:, None]
            )
            va_value = (
                (va_per_frame * valid).sum()
                / valid.sum().clamp(min=1)
                * (tau ** 2)
            )
            losses["va"] = va_value
            total = total + self.va_weight * va_value
        self.last_local_gloss_diagnostics = {}
        if self.local_gloss_weight > 0:
            if encoder_features is None or input_lengths is None:
                raise ValueError('encoder_features and input_lengths are required for local gloss classification')
            local_value = self.local_gloss(
                encoder_features, student_logits, input_lengths, gloss_ids, gloss_lengths,
            )
            losses['local_gloss'] = local_value
            total = total + self.local_gloss_weight * local_value
            self.last_local_gloss_diagnostics = dict(self.local_gloss.last_diagnostics)
        if self.aux_ctc_weight > 0:
            if branch_features is None or input_lengths is None:
                raise ValueError("branch_features and input_lengths are required for auxiliary CTC")
            auxiliary = self.auxiliary_ctc(
                branch_features, input_lengths, gloss_ids, gloss_lengths,
            )
            losses["aux_ctc"] = auxiliary["mean"]
            for name in self.auxiliary_ctc.branches:
                losses[f"aux_ctc_{name}"] = auxiliary[name]
            total = total + self.aux_ctc_weight * auxiliary["mean"]
        self.last_aux_aed_diagnostics = {}
        if self.aux_aed_weight > 0 and self.aux_aed is not None:
            if student_seq_feat is None:
                raise ValueError("student_seq_feat is required when aux_aed_weight > 0")
            aux_aed_value = self.aux_aed.compute_loss(
                student_seq_feat,
                student_lengths,
                gloss_ids,
                gloss_lengths,
            )
            losses["aux_aed"] = aux_aed_value
            total = total + self.aux_aed_weight * aux_aed_value
            self.last_aux_aed_diagnostics = dict(self.aux_aed.last_diagnostics)

        kd_mask = None
        valid_kd_idx = None
        if kd_valid_mask is not None:
            if (
                not isinstance(kd_valid_mask, torch.Tensor)
                or kd_valid_mask.ndim != 1
                or kd_valid_mask.shape[0] != student_logits.size(0)
            ):
                raise ValueError("kd_valid_mask must be a 1D [B] tensor")
            kd_mask = kd_valid_mask.to(device=student_logits.device, dtype=torch.bool)
            valid_kd_idx = kd_mask.nonzero(as_tuple=False).flatten()

        self.last_kd_diagnostics = {}
        alignment_kwargs = (
            {"gloss_ids": gloss_ids, "gloss_lengths": gloss_lengths}
            if self.kd_type == "ctc_gloss" else {}
        )

        if self.kd_type == 'ctc_sequence':
            if sequence_candidates is None:
                raise ValueError('sequence candidates are required for sequence KD')
            if (teacher_logits is not None and self.hybrid_window_kd_weight <= 0) or hand_teacher_logits is not None:
                raise ValueError('sequence KD cannot use raw frame teacher logits')
            if valid_kd_idx is not None:
                if valid_kd_idx.numel() == 0:
                    kd_value = student_logits[:0].sum().float()
                    self.last_kd_diagnostics['sequence'] = {
                        'total_samples': 0,
                        'total_candidates': 0,
                        'accepted_candidates': 0,
                        'filtered_candidates': 0,
                        'gt_tokens': 0,
                        'candidate_entropy': 0.0,
                        'candidate_entropy_sum': 0.0,
                    }
                else:
                    sub_gloss_lengths = gloss_lengths.index_select(0, valid_kd_idx)
                    if int(sub_gloss_lengths.sum().item()) <= 0:
                        kd_value = student_logits[:0].sum().float()
                        self.last_kd_diagnostics['sequence'] = {
                            'total_samples': 0,
                            'total_candidates': 0,
                            'accepted_candidates': 0,
                            'filtered_candidates': 0,
                            'gt_tokens': 0,
                            'candidate_entropy': 0.0,
                            'candidate_entropy_sum': 0.0,
                        }
                    else:
                        sub_candidates = [sequence_candidates[int(i)] for i in valid_kd_idx.tolist()]
                        kd_value = self.kd_loss(
                            student_logits.index_select(0, valid_kd_idx),
                            student_lengths.index_select(0, valid_kd_idx),
                            sub_candidates,
                            sub_gloss_lengths,
                        )
                        self.last_kd_diagnostics['sequence'] = dict(self.kd_loss.last_diagnostics)
            else:
                kd_value = self.kd_loss(student_logits, student_lengths, sequence_candidates, gloss_lengths)
                self.last_kd_diagnostics['sequence'] = dict(self.kd_loss.last_diagnostics)
            losses['kd'] = kd_value
            total = total + self.kd_weight * kd_value
        elif self.kd_type == 'ctc_selective':
            if teacher_logits is None or reference_logits is None:
                raise ValueError('selective KD requires teacher and reference logits')
            if valid_kd_idx is not None:
                if valid_kd_idx.numel() == 0:
                    zero_sel = student_logits[:0].sum().float()
                    selected = {'kd': zero_sel, 'preserve_kd': zero_sel}
                    losses.update(selected)
                    total = total + self.kd_weight * zero_sel + self.kd_preserve_weight * zero_sel
                else:
                    selected = self.kd_loss(
                        student_logits.index_select(0, valid_kd_idx),
                        teacher_logits.index_select(0, valid_kd_idx),
                        student_lengths.index_select(0, valid_kd_idx),
                        teacher_lengths.index_select(0, valid_kd_idx),
                        gloss_ids.index_select(0, valid_kd_idx),
                        gloss_lengths.index_select(0, valid_kd_idx),
                        reference_logits.index_select(0, valid_kd_idx),
                        reference_lengths.index_select(0, valid_kd_idx),
                    )
                    losses.update(selected)
                    total = total + self.kd_weight * selected['kd'] + self.kd_preserve_weight * selected['preserve_kd']
                    self.last_kd_diagnostics['fused'] = dict(self.kd_loss.last_diagnostics)
            else:
                selected = self.kd_loss(student_logits, teacher_logits, student_lengths,
                    teacher_lengths, gloss_ids, gloss_lengths, reference_logits, reference_lengths)
                losses.update(selected)
                total = total + self.kd_weight * selected['kd'] + self.kd_preserve_weight * selected['preserve_kd']
                self.last_kd_diagnostics['fused'] = dict(self.kd_loss.last_diagnostics)
        elif self.kd_weight > 0:
            if teacher_logits is None or self.kd_loss is None:
                raise ValueError("teacher logits are required when KD is enabled")
            if valid_kd_idx is not None:
                if valid_kd_idx.numel() == 0:
                    kd_value = student_logits[:0].sum().float()
                else:
                    sub_align_kwargs = (
                        {
                            "gloss_ids": gloss_ids.index_select(0, valid_kd_idx),
                            "gloss_lengths": gloss_lengths.index_select(0, valid_kd_idx),
                        }
                        if self.kd_type == "ctc_gloss"
                        else {}
                    )
                    kd_value = self.kd_loss(
                        student_logits.index_select(0, valid_kd_idx),
                        teacher_logits.index_select(0, valid_kd_idx),
                        student_lengths.index_select(0, valid_kd_idx),
                        teacher_lengths.index_select(0, valid_kd_idx),
                        **sub_align_kwargs,
                    )
                    if self.kd_type == "ctc_gloss":
                        self.last_kd_diagnostics['fused'] = dict(self.kd_loss.last_diagnostics)
            else:
                kd_value = self.kd_loss(
                    student_logits,
                    teacher_logits,
                    student_lengths,
                    teacher_lengths,
                    **alignment_kwargs,
                )
                if self.kd_type == "ctc_gloss":
                    self.last_kd_diagnostics['fused'] = dict(self.kd_loss.last_diagnostics)
            losses["kd"] = kd_value
            total = total + self.kd_weight * kd_value

        if self.hand_kd_weight > 0:
            if (
                hand_teacher_logits is None
                or hand_teacher_lengths is None
                or self.kd_loss is None
            ):
                raise ValueError(
                    "hand teacher logits and lengths are required when hand KD is enabled"
                )
            if valid_kd_idx is not None:
                if valid_kd_idx.numel() == 0:
                    hand_kd_value = student_logits[:0].sum().float()
                else:
                    sub_align_kwargs = (
                        {
                            "gloss_ids": gloss_ids.index_select(0, valid_kd_idx),
                            "gloss_lengths": gloss_lengths.index_select(0, valid_kd_idx),
                        }
                        if self.kd_type == "ctc_gloss"
                        else {}
                    )
                    hand_kd_value = self.kd_loss(
                        student_logits.index_select(0, valid_kd_idx),
                        hand_teacher_logits.index_select(0, valid_kd_idx),
                        student_lengths.index_select(0, valid_kd_idx),
                        hand_teacher_lengths.index_select(0, valid_kd_idx),
                        **sub_align_kwargs,
                    )
                    if self.kd_type == "ctc_gloss":
                        self.last_kd_diagnostics['hand'] = dict(self.kd_loss.last_diagnostics)
            else:
                hand_kd_value = self.kd_loss(
                    student_logits,
                    hand_teacher_logits,
                    student_lengths,
                    hand_teacher_lengths,
                    **alignment_kwargs,
                )
                if self.kd_type == "ctc_gloss":
                    self.last_kd_diagnostics['hand'] = dict(self.kd_loss.last_diagnostics)
            losses["hand_kd"] = hand_kd_value
            total = total + self.hand_kd_weight * hand_kd_value

        if self.feat_kd_weight > 0 and self.feat_kd_proj is not None:
            if student_seq_feat is None or teacher_feats is None or teacher_feat_lengths is None:
                raise ValueError("student_seq_feat, teacher_feats, and teacher_feat_lengths are required for feat_kd")
            projected = self.feat_kd_proj(student_seq_feat)
            unscaled_mask = (
                temporal_unscaled.to(device=projected.device, dtype=torch.bool)
                if temporal_unscaled is not None
                else torch.ones(projected.size(0), device=projected.device, dtype=torch.bool)
            )
            effective_feat_mask = unscaled_mask & kd_mask if kd_mask is not None else unscaled_mask
            cos_sum = projected[:0].sum().float()
            for param in self.feat_kd_proj.parameters():
                cos_sum = cos_sum + param.reshape(-1)[:0].sum().float()
            frame_count = 0
            for b in range(projected.size(0)):
                if not bool(effective_feat_mask[b].item()):
                    continue
                sl = int(student_lengths[b].item())
                tl = int(teacher_feat_lengths[b].item())
                if sl <= 0 or sl != tl:
                    continue
                s_vec = F.normalize(projected[b, :sl].float(), p=2, dim=-1, eps=1e-6)
                t_vec = F.normalize(teacher_feats[b, :tl].detach().float(), p=2, dim=-1, eps=1e-6)
                cos_sum = cos_sum + (1.0 - (s_vec * t_vec).sum(dim=-1)).sum()
                frame_count += sl
            feat_kd_val = cos_sum / max(frame_count, 1)
            losses["feat_kd"] = feat_kd_val
            total = total + self.feat_kd_weight * feat_kd_val

        if self.hybrid_window_kd_weight > 0 and self.hybrid_window_kd is not None:
            if teacher_logits is None:
                raise ValueError("teacher_logits is required when hybrid_window_kd_weight > 0")
            unscaled_mask = (
                temporal_unscaled.to(device=student_logits.device, dtype=torch.bool)
                if temporal_unscaled is not None
                else torch.ones(student_logits.size(0), device=student_logits.device, dtype=torch.bool)
            )
            effective_hw_mask = unscaled_mask & kd_mask if kd_mask is not None else unscaled_mask
            valid_idx = [
                b for b in range(student_logits.size(0))
                if bool(effective_hw_mask[b].item()) and int(student_lengths[b].item()) == int(teacher_lengths[b].item())
            ]
            if valid_idx:
                idx_t = torch.tensor(valid_idx, device=student_logits.device, dtype=torch.long)
                hw_val = self.hybrid_window_kd(
                    student_logits.index_select(0, idx_t),
                    teacher_logits.index_select(0, idx_t),
                    student_lengths.index_select(0, idx_t),
                    teacher_lengths.index_select(0, idx_t),
                )
            else:
                hw_val = student_logits[:0].sum().float()
            losses["hybrid_window_kd"] = hw_val
            total = total + self.hybrid_window_kd_weight * hw_val

        if self.ce_weight > 0:
            if translation_logits is None or text_ids is None:
                raise ValueError("translation logits and labels are required for CE")
            batch, length, vocab = translation_logits.shape
            ce_value = self.ce_loss(
                translation_logits.reshape(batch * length, vocab),
                text_ids.reshape(batch * length),
            )
            losses["ce"] = ce_value
            total = total + self.ce_weight * ce_value

        losses["total"] = total
        return losses
