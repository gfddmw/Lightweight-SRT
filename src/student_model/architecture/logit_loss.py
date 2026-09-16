#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Retained CSL-Daily objectives: ground-truth CTC and native-frame KD."""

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


class MultiTaskLoss(nn.Module):
    """The supported CSL-Daily loss: CTC plus optional native-frame KD."""

    def __init__(
        self,
        ctc_weight=1.0,
        kd_weight=0.0,
        ce_weight=0.0,
        kd_temperature=2.0,
        ctc_blank=2004,
        teacher_to_student_map=None,
        student_num_classes=2005,
        teacher_blank=2004,
        kd_exclude_blank=False,
        kd_type="native_frame",
    ):
        super().__init__()
        if kd_type != "native_frame":
            raise ValueError("Only native_frame KD is retained for CSL-Daily")
        if min(float(ctc_weight), float(kd_weight), float(ce_weight)) < 0:
            raise ValueError("loss weights must be non-negative")
        if kd_weight > 0 and teacher_to_student_map is None:
            raise ValueError("native-frame KD requires a teacher class map")

        self.ctc_weight = float(ctc_weight)
        self.kd_weight = float(kd_weight)
        self.ce_weight = float(ce_weight)
        self.ctc_loss = nn.CTCLoss(blank=int(ctc_blank), zero_infinity=True)
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=0)
        self.kd_loss = None
        if teacher_to_student_map is not None:
            self.kd_loss = SequenceKDLoss(
                teacher_to_student_map=teacher_to_student_map,
                temperature=kd_temperature,
                student_num_classes=student_num_classes,
                teacher_blank=teacher_blank,
                exclude_blank=kd_exclude_blank,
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
    ):
        log_probs = F.log_softmax(student_logits, dim=-1).transpose(0, 1)
        ctc_value = self.ctc_loss(
            log_probs,
            gloss_ids,
            student_lengths,
            gloss_lengths,
        )
        losses = {"ctc": ctc_value}
        total = self.ctc_weight * ctc_value

        if self.kd_weight > 0:
            if teacher_logits is None or self.kd_loss is None:
                raise ValueError("teacher logits are required when KD is enabled")
            kd_value = self.kd_loss(
                student_logits,
                teacher_logits,
                student_lengths,
                teacher_lengths,
            )
            losses["kd"] = kd_value
            total = total + self.kd_weight * kd_value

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
