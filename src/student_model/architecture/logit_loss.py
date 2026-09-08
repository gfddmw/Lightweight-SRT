#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
时序序列知识蒸馏损失模块。

包含:
- SequenceKDLoss: KL 散度 + 温度缩放的时序概率分布对齐
- MultiTaskLoss: CTC + KD + CE 多任务损失组合器
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ctc_path_kd import CTCPathPosteriorKDLoss
from .corrnet_multilevel_kd import CorrNetMultiLevelKDLoss
from src.student_model.distillation.sequence_nbest_kd import (
    ConfidenceFilteredNBestKDLoss,
)


def build_teacher_to_student_class_map(teacher_gloss_dict, student_vocab,
                                       teacher_blank=0, student_blank=2004):
    """Build an exact teacher-class to student-class map from gloss names.

    CorrNet reserves class 0 for CTC blank and numbers glosses from 1.  The
    student vocabulary reserves four special tokens and orders glosses by a
    different rule, so tensor positions cannot be aligned by an offset.
    """
    if "vocab" in student_vocab:
        student_vocab = student_vocab["vocab"]

    teacher_ids = []
    parsed_entries = []
    missing_glosses = []
    for gloss, entry in teacher_gloss_dict.items():
        if not isinstance(entry, (list, tuple)) or not entry:
            raise ValueError(f"Invalid teacher vocabulary entry for {gloss!r}: {entry!r}")
        teacher_id = int(entry[0])
        if gloss not in student_vocab:
            missing_glosses.append(gloss)
            continue
        teacher_ids.append(teacher_id)
        parsed_entries.append((gloss, teacher_id, int(student_vocab[gloss])))

    if missing_glosses:
        preview = ", ".join(repr(x) for x in missing_glosses[:5])
        raise ValueError(
            f"Student vocabulary is missing {len(missing_glosses)} teacher glosses: {preview}"
        )
    if not teacher_ids:
        raise ValueError("Teacher vocabulary contains no gloss classes")
    if teacher_blank in teacher_ids:
        raise ValueError(f"Teacher blank id {teacher_blank} overlaps a gloss class")

    num_teacher_classes = max(max(teacher_ids), int(teacher_blank)) + 1
    mapping = torch.full((num_teacher_classes,), -1, dtype=torch.long)
    mapping[int(teacher_blank)] = int(student_blank)

    for gloss, teacher_id, student_id in parsed_entries:
        if mapping[teacher_id] != -1:
            raise ValueError(f"Duplicate teacher class id {teacher_id} at gloss {gloss!r}")
        mapping[teacher_id] = student_id

    missing_teacher_ids = torch.nonzero(mapping < 0, as_tuple=False).flatten().tolist()
    if missing_teacher_ids:
        raise ValueError(f"Teacher class ids are not contiguous; unmapped ids: {missing_teacher_ids[:10]}")
    if mapping.unique().numel() != mapping.numel():
        raise ValueError("Teacher classes map to duplicate student class ids")

    return mapping


class SequenceKDLoss(nn.Module):
    """时序序列知识蒸馏损失。

    通过 KL 散度对齐教师与学生的时序预测概率分布。
    处理维度不匹配（教师 2001 vs 学生 2005）和时序长度不匹配。

    Args:
        teacher_to_student_map: 每个教师类别对应的学生类别 ID；必须按 gloss 名称构建
        temperature: 蒸馏温度，默认 5.0
        student_num_classes: 学生输出类别总数；默认根据映射中的最大 ID 推导
    """

    def __init__(self, teacher_to_student_map, temperature=5.0,
                 student_num_classes=None, teacher_blank=0, exclude_blank=True):
        super().__init__()
        self.temperature = temperature
        class_map = torch.as_tensor(teacher_to_student_map, dtype=torch.long)
        if class_map.ndim != 1 or class_map.numel() == 0:
            raise ValueError("teacher_to_student_map must be a non-empty 1D sequence")
        if class_map.min().item() < 0:
            raise ValueError("teacher_to_student_map cannot contain negative student ids")
        if class_map.unique().numel() != class_map.numel():
            raise ValueError("teacher_to_student_map must map every teacher class uniquely")

        if student_num_classes is None:
            student_num_classes = int(class_map.max().item()) + 1
        if class_map.max().item() >= student_num_classes:
            raise ValueError(
                "teacher_to_student_map contains an id outside student_num_classes"
            )

        self.student_num_classes = int(student_num_classes)
        self.teacher_blank = int(teacher_blank)
        self.exclude_blank = bool(exclude_blank)
        if not 0 <= self.teacher_blank < class_map.numel():
            raise ValueError("teacher_blank is outside teacher_to_student_map")
        self.register_buffer("teacher_to_student_map", class_map, persistent=False)

    def _align_vocabulary(self, teacher_logits):
        """将教师 logits 从 [..., 2001] 映射到 [..., 2005]。

        CorrNet 的 blank 位于 0、gloss 位于 1..2000；学生的特殊 token
        位于 0..3、gloss 位于 4..2003、blank 位于 2004。两套 gloss
        顺序不同，因此通过显式类别映射重排，教师没有的学生类别填充 -inf。
        """
        B, T_t, teacher_num_classes = teacher_logits.shape
        if teacher_num_classes != self.teacher_to_student_map.numel():
            raise ValueError(
                f"Teacher logits have {teacher_num_classes} classes, but class mapping "
                f"has {self.teacher_to_student_map.numel()} entries"
            )

        aligned = torch.full((B, T_t, self.student_num_classes),
                             float('-inf'),
                             device=teacher_logits.device,
                             dtype=teacher_logits.dtype)
        aligned.index_copy_(
            -1,
            self.teacher_to_student_map.to(teacher_logits.device),
            teacher_logits,
        )
        return aligned

    def _align_temporal(self, student_logits, teacher_logits, student_lengths, teacher_lengths):
        """处理时序长度不匹配。

        学生输出的时间步 T_out 与教师的时间步 T_t 可能不同。
        策略：将教师 logits 在时间维度上线性插值到学生的时间步数。
        """
        batch_size, student_time, _ = student_logits.shape
        teacher_time = teacher_logits.size(1)
        aligned = teacher_logits.new_zeros(
            batch_size,
            student_time,
            teacher_logits.size(2),
        )

        for index in range(batch_size):
            student_length = min(int(student_lengths[index].item()), student_time)
            teacher_length = min(int(teacher_lengths[index].item()), teacher_time)
            if student_length <= 0 or teacher_length <= 0:
                continue

            valid_teacher = teacher_logits[index, :teacher_length].transpose(0, 1).unsqueeze(0)
            if teacher_length != student_length:
                valid_teacher = F.interpolate(
                    valid_teacher,
                    size=student_length,
                    mode='linear',
                    align_corners=False,
                )
            aligned[index, :student_length] = valid_teacher.squeeze(0).transpose(0, 1)

        return aligned

    def _build_mask(self, student_lengths, student_logits, teacher_lengths):
        """构建时序 padding mask。

        同时考虑学生和教师的实际长度，取两者较小值作为有效区域。
        返回 [B, T_out] 的 bool mask，True 表示有效。
        """
        B, T_out, _ = student_logits.shape
        device = student_logits.device

        student_mask = torch.arange(T_out, device=device).unsqueeze(0) < student_lengths.unsqueeze(1)
        teacher_has_frames = teacher_lengths.unsqueeze(1) > 0
        return student_mask & teacher_has_frames

    def forward(self, student_logits, teacher_logits, student_lengths, teacher_lengths):
        """计算 Sequence KD Loss。

        Args:
            student_logits: [B, T_out, 2005] 学生 CTC head 输出
            teacher_logits: [B, T_t, 2001] 教师 logits
            student_lengths: [B] 学生下采样后的有效长度
            teacher_lengths: [B] 教师原始有效长度

        Returns:
            scalar loss (float tensor)
        """
        teacher_aligned = self._align_temporal(
            student_logits, teacher_logits, student_lengths, teacher_lengths
        )
        mask = self._build_mask(student_lengths, student_logits, teacher_lengths)

        if self.exclude_blank:
            teacher_ids = torch.arange(
                self.teacher_to_student_map.numel(), device=teacher_logits.device
            )
            teacher_ids = teacher_ids[teacher_ids != self.teacher_blank]
            student_ids = self.teacher_to_student_map.to(student_logits.device).index_select(
                0, teacher_ids.to(student_logits.device)
            )
            selected_teacher = teacher_aligned.index_select(-1, teacher_ids)
            selected_student = student_logits.index_select(-1, student_ids)
            student_log_probs = F.log_softmax(
                selected_student / self.temperature, dim=-1
            )
            teacher_probs = F.softmax(
                selected_teacher / self.temperature, dim=-1
            ).detach()
        else:
            teacher_aligned = self._align_vocabulary(teacher_aligned)
            student_log_probs = F.log_softmax(student_logits / self.temperature, dim=-1)
            teacher_probs = F.softmax(teacher_aligned / self.temperature, dim=-1).detach()

        kl_per_token = F.kl_div(
            student_log_probs, teacher_probs,
            reduction='none', log_target=False
        ).sum(dim=-1)

        kl_per_token = kl_per_token * mask
        loss = kl_per_token.sum() / mask.sum().clamp(min=1)
        loss = loss * (self.temperature ** 2)

        return loss


class BlankAwareFrameKDLoss(SequenceKDLoss):
    """Frame-level temporal KL with downweighted blank-dominated frames.

    Teacher logits are interpolated to the student timeline and compared frame
    by frame. This is deliberately not called SoftCTC: it does not marginalize
    over CTC paths or consume a confusion-network target.
    """
    def __init__(
        self,
        teacher_to_student_map,
        temperature=4.0,
        student_num_classes=None,
        teacher_blank=0,
        blank_filter_threshold=0.95,
        **kwargs,
    ):
        super().__init__(
            teacher_to_student_map=teacher_to_student_map,
            temperature=temperature,
            student_num_classes=student_num_classes,
            teacher_blank=teacher_blank,
            exclude_blank=False,
        )
        self.blank_filter_threshold = float(blank_filter_threshold)
        if not 0.0 <= self.blank_filter_threshold <= 1.0:
            raise ValueError("blank_filter_threshold must be in [0, 1]")

    def forward(self, student_logits, teacher_logits, student_lengths, teacher_lengths):
        teacher_aligned = self._align_temporal(
            student_logits, teacher_logits, student_lengths, teacher_lengths
        )
        mask = self._build_mask(student_lengths, student_logits, teacher_lengths)

        # 检查 Teacher 在 Blank 上的原始 Softmax 置信度
        teacher_raw_probs = F.softmax(teacher_aligned, dim=-1)
        teacher_blank_probs = teacher_raw_probs[..., self.teacher_blank]

        # 如果 Teacher 在某帧对 Blank 高度绝对自信(> threshold)，降低该帧在蒸馏中的权重
        frame_weights = torch.where(
            teacher_blank_probs > self.blank_filter_threshold,
            0.1 * torch.ones_like(teacher_blank_probs),
            torch.ones_like(teacher_blank_probs),
        )

        teacher_aligned = self._align_vocabulary(teacher_aligned)
        student_log_probs = F.log_softmax(student_logits / self.temperature, dim=-1)
        teacher_probs = F.softmax(teacher_aligned / self.temperature, dim=-1).detach()

        kl_per_token = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction="none",
            log_target=False,
        ).sum(dim=-1)

        valid_mask = mask.float() * frame_weights
        loss = (kl_per_token * valid_mask).sum() / valid_mask.sum().clamp(min=1)
        loss = loss * (self.temperature ** 2)

        return loss


class FeatureProjector(nn.Module):
    """Training-only adapter from student features into the teacher space."""

    def __init__(self, input_dim=1024, hidden_dim=512, output_dim=1024):
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0 or output_dim <= 0:
            raise ValueError("Feature projector dimensions must be positive")
        self.norm = nn.LayerNorm(input_dim)
        self.hidden = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.GELU()
        self.output = nn.Linear(hidden_dim, output_dim)

    def forward(self, features):
        return self.output(self.activation(self.hidden(self.norm(features))))


class AuxiliaryCTCHead(nn.Module):
    """Training-only classifier that supervises the pre-adapter encoder sequence."""

    def __init__(self, input_dim=768, num_classes=2005):
        super().__init__()
        if input_dim <= 0 or num_classes <= 1:
            raise ValueError("Auxiliary CTC dimensions are invalid")
        self.classifier = nn.Linear(input_dim, num_classes)

    def forward(self, encoder_features):
        if encoder_features.ndim != 3:
            raise ValueError("encoder_features must have shape [B, T, C]")
        return self.classifier(encoder_features)


class IntermediateCTCSelfDistillationLoss(nn.Module):
    """Distill final CTC paths into a training-only intermediate head.

    Both heads use the student vocabulary, so the class map is the identity.
    The final logits are a detached teacher.  Matching target-conditioned CTC
    path posteriors avoids requiring their sparse spikes at identical frames.
    """

    def __init__(self, num_classes=2005, blank_id=2004, temperature=1.0):
        super().__init__()
        num_classes = int(num_classes)
        blank_id = int(blank_id)
        if num_classes <= 1:
            raise ValueError("num_classes must be greater than one")
        if not 0 <= blank_id < num_classes:
            raise ValueError("blank_id must be inside the student vocabulary")
        self.path_kd = CTCPathPosteriorKDLoss(
            teacher_to_student_map=torch.arange(num_classes),
            teacher_blank_id=blank_id,
            student_blank_id=blank_id,
            temperature=temperature,
        )

    @property
    def last_diagnostics(self):
        return self.path_kd.last_diagnostics

    def forward(
        self,
        intermediate_logits,
        final_logits,
        gloss_ids,
        intermediate_lengths,
        final_lengths,
        gloss_lengths,
    ):
        return self.path_kd(
            intermediate_logits,
            final_logits.detach(),
            gloss_ids,
            intermediate_lengths,
            final_lengths,
            gloss_lengths,
        )


class SequenceFeatureKDLoss(nn.Module):
    """Temporal feature-distillation loss for student and teacher sequences."""

    def __init__(self, loss_type="cosine", eps=1e-6):
        super().__init__()
        if loss_type != "cosine":
            raise ValueError(f"Unsupported feature KD loss: {loss_type}")
        self.loss_type = loss_type
        self.eps = float(eps)

    @staticmethod
    def _validate_inputs(student_features, teacher_features, student_lengths, teacher_lengths):
        if student_features.ndim != 3 or teacher_features.ndim != 3:
            raise ValueError("Student and teacher features must have shape [B, T, C]")
        if student_features.size(0) != teacher_features.size(0):
            raise ValueError("Student and teacher feature batches must have the same size")
        if student_features.size(2) != teacher_features.size(2):
            raise ValueError("Student and teacher feature dimensions must match")
        batch_size = student_features.size(0)
        if student_lengths.numel() != batch_size or teacher_lengths.numel() != batch_size:
            raise ValueError("Feature sequence lengths must contain one value per sample")

    @staticmethod
    def _align_temporal(student_features, teacher_features, student_lengths, teacher_lengths):
        batch_size, student_time, feature_dim = student_features.shape
        teacher_time = teacher_features.size(1)
        aligned = student_features.new_zeros(batch_size, student_time, feature_dim)

        for index in range(batch_size):
            student_length = min(max(int(student_lengths[index].item()), 0), student_time)
            teacher_length = min(max(int(teacher_lengths[index].item()), 0), teacher_time)
            if student_length == 0 or teacher_length == 0:
                continue

            valid_teacher = teacher_features[index, :teacher_length].transpose(0, 1).unsqueeze(0)
            if teacher_length != student_length:
                valid_teacher = F.interpolate(
                    valid_teacher,
                    size=student_length,
                    mode="linear",
                    align_corners=False,
                )
            aligned[index, :student_length] = valid_teacher.squeeze(0).transpose(0, 1)

        return aligned

    @staticmethod
    def _build_mask(student_features, student_lengths, teacher_lengths):
        student_time = student_features.size(1)
        valid_student = (
            torch.arange(student_time, device=student_features.device).unsqueeze(0)
            < student_lengths.to(student_features.device).unsqueeze(1)
        )
        teacher_has_frames = teacher_lengths.to(student_features.device).unsqueeze(1) > 0
        return valid_student & teacher_has_frames

    def forward(self, student_features, teacher_features, student_lengths, teacher_lengths):
        self._validate_inputs(
            student_features,
            teacher_features,
            student_lengths,
            teacher_lengths,
        )
        student_features_fp32 = student_features.float()
        teacher_features_fp32 = teacher_features.detach().to(
            device=student_features.device,
            dtype=torch.float32,
        )
        aligned_teacher = self._align_temporal(
            student_features_fp32,
            teacher_features_fp32,
            student_lengths,
            teacher_lengths,
        )
        mask = self._build_mask(student_features_fp32, student_lengths, teacher_lengths)
        valid_count = mask.sum()
        if valid_count.item() == 0:
            return student_features_fp32.sum() * 0.0

        normalized_student = F.normalize(
            student_features_fp32,
            p=2,
            dim=-1,
            eps=self.eps,
        )
        normalized_teacher = F.normalize(
            aligned_teacher,
            p=2,
            dim=-1,
            eps=self.eps,
        )
        per_token = (1.0 - (normalized_student * normalized_teacher).sum(dim=-1)).clamp_min(0.0)
        return (per_token * mask).sum() / valid_count


class MultiBranchFeatureKDLoss(nn.Module):
    """Distill joint, bone, and motion sequences through independent projectors."""

    branch_names = ("joint", "bone", "motion")

    def __init__(
        self,
        branch_dim=256,
        teacher_dim=1024,
        projector_hidden_dim=512,
    ):
        super().__init__()
        self.projectors = nn.ModuleDict(
            {
                name: FeatureProjector(
                    input_dim=branch_dim,
                    hidden_dim=projector_hidden_dim,
                    output_dim=teacher_dim,
                )
                for name in self.branch_names
            }
        )
        self.objective = SequenceFeatureKDLoss(loss_type="cosine")

    def forward(
        self,
        student_features,
        teacher_features,
        student_lengths,
        teacher_lengths,
    ):
        if not isinstance(student_features, dict):
            raise ValueError("multi-branch student features must be a dictionary")
        if set(student_features) != set(self.branch_names):
            raise ValueError(
                "multi-branch feature dictionary must contain exactly the "
                f"branch names {self.branch_names}"
            )

        losses = {}
        for name in self.branch_names:
            projected = self.projectors[name](student_features[name])
            losses[name] = self.objective(
                projected,
                teacher_features,
                student_lengths,
                teacher_lengths,
            )
        losses["total"] = torch.stack(
            [losses[name] for name in self.branch_names]
        ).mean()
        return losses


class MultiBranchMDAFeatureKDLoss(nn.Module):
    """Fuse shallow branch projections before direction alignment."""

    branch_names = ("joint", "bone", "motion")

    def __init__(self, branch_dim=256, teacher_dim=1024):
        super().__init__()
        self.projectors = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(branch_dim, teacher_dim, bias=False),
                    nn.ReLU(),
                )
                for name in self.branch_names
            }
        )
        self.objective = SequenceFeatureKDLoss(loss_type="cosine")

    def forward(
        self,
        student_features,
        teacher_features,
        student_lengths,
        teacher_lengths,
    ):
        if not isinstance(student_features, dict):
            raise ValueError("multi-branch student features must be a dictionary")
        if set(student_features) != set(self.branch_names):
            raise ValueError(
                "multi-branch feature dictionary must contain exactly the "
                f"branch names {self.branch_names}"
            )

        projected = {
            name: self.projectors[name](student_features[name])
            for name in self.branch_names
        }
        fused = torch.stack(
            [projected[name] for name in self.branch_names],
            dim=0,
        ).mean(dim=0)
        losses = {
            name: self.objective(
                projected[name],
                teacher_features,
                student_lengths,
                teacher_lengths,
            )
            for name in self.branch_names
        }
        losses["total"] = self.objective(
            fused,
            teacher_features,
            student_lengths,
            teacher_lengths,
        )
        return losses


class MultiBranchQualityWeightedMDAFeatureKDLoss(
    MultiBranchMDAFeatureKDLoss
):
    """Fuse projections using detached teacher-alignment quality weights."""

    def __init__(self, branch_dim=256, teacher_dim=1024, temperature=0.2):
        super().__init__(branch_dim=branch_dim, teacher_dim=teacher_dim)
        self.temperature = float(temperature)
        if self.temperature <= 0:
            raise ValueError("branch quality temperature must be positive")

    def forward(
        self,
        student_features,
        teacher_features,
        student_lengths,
        teacher_lengths,
    ):
        if not isinstance(student_features, dict):
            raise ValueError("multi-branch student features must be a dictionary")
        if set(student_features) != set(self.branch_names):
            raise ValueError(
                "multi-branch feature dictionary must contain exactly the "
                f"branch names {self.branch_names}"
            )

        projected = {
            name: self.projectors[name](student_features[name])
            for name in self.branch_names
        }
        losses = {
            name: self.objective(
                projected[name],
                teacher_features,
                student_lengths,
                teacher_lengths,
            )
            for name in self.branch_names
        }
        quality_logits = -torch.stack(
            [losses[name].detach() for name in self.branch_names]
        ) / self.temperature
        quality_weights = torch.softmax(quality_logits, dim=0)
        fused = sum(
            quality_weights[index] * projected[name]
            for index, name in enumerate(self.branch_names)
        )
        losses["total"] = self.objective(
            fused,
            teacher_features,
            student_lengths,
            teacher_lengths,
        )
        for index, name in enumerate(self.branch_names):
            losses[f"weight_{name}"] = quality_weights[index]
        return losses


class WLASLFeatureAdapter(nn.Module):
    """Non-linear hint adapter used by the WLASL feature-KD experiments."""

    def __init__(self, student_dim=768, teacher_dim=1024, hidden_dim=1536):
        super().__init__()
        if student_dim <= 0 or teacher_dim <= 0 or hidden_dim <= 0:
            raise ValueError("WLASL feature adapter dimensions must be positive")
        self.hidden = nn.Linear(student_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.activation = nn.ReLU()
        self.output = nn.Linear(hidden_dim, teacher_dim)

    def forward(self, features):
        return self.output(self.activation(self.norm(self.hidden(features))))


class SimilarityPreservingLoss(nn.Module):
    """Preserve pairwise sample relations while allowing different dimensions."""

    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = float(eps)

    def forward(self, student_features, teacher_features):
        if student_features.ndim != 2 or teacher_features.ndim != 2:
            raise ValueError("Similarity features must have shape [B, C]")
        if student_features.size(0) != teacher_features.size(0):
            raise ValueError("Student and teacher batches must have the same size")

        student = student_features.float()
        teacher = teacher_features.detach().to(
            device=student_features.device,
            dtype=torch.float32,
        )
        student_gram = student @ student.transpose(0, 1)
        teacher_gram = teacher @ teacher.transpose(0, 1)
        student_gram = F.normalize(student_gram, p=2, dim=1, eps=self.eps)
        teacher_gram = F.normalize(teacher_gram, p=2, dim=1, eps=self.eps)
        return (student_gram - teacher_gram).square().sum() / max(student.size(0), 1)


class WLASLFeatureHintLoss(nn.Module):
    """WLASL-style global hint loss adapted to padded continuous sequences.

    The local WLASL recognition recipe globally pools student and teacher
    features, aligns them with a non-linear adapter, and combines hint MSE with
    a batch-wise similarity-preserving objective. Here the global pooling is
    length-aware so padded CSL-Daily frames cannot affect the loss.
    """

    def __init__(
        self,
        student_dim=768,
        teacher_dim=1024,
        adapter_hidden_dim=1536,
        sp_weight=5.0,
    ):
        super().__init__()
        if sp_weight < 0:
            raise ValueError("Similarity-preserving weight must be non-negative")
        self.sp_weight = float(sp_weight)
        self.adapter = WLASLFeatureAdapter(
            student_dim=student_dim,
            teacher_dim=teacher_dim,
            hidden_dim=adapter_hidden_dim,
        )
        self.similarity_loss = SimilarityPreservingLoss()

    @staticmethod
    def _masked_mean(features, lengths):
        if features.ndim != 3:
            raise ValueError("Sequence features must have shape [B, T, C]")
        if lengths.numel() != features.size(0):
            raise ValueError("Sequence lengths must contain one value per sample")
        features = features.float()
        valid_lengths = lengths.to(features.device).clamp(min=0, max=features.size(1))
        mask = (
            torch.arange(features.size(1), device=features.device).unsqueeze(0)
            < valid_lengths.unsqueeze(1)
        ).unsqueeze(-1)
        denominator = valid_lengths.clamp(min=1).to(features.dtype).unsqueeze(1)
        return (features * mask).sum(dim=1) / denominator

    def forward(self, student_features, teacher_features, student_lengths, teacher_lengths):
        if student_features.size(0) != teacher_features.size(0):
            raise ValueError("Student and teacher feature batches must have the same size")
        student_global = self._masked_mean(student_features, student_lengths)
        teacher_global = self._masked_mean(
            teacher_features.detach().to(student_features.device),
            teacher_lengths,
        )
        adapted_student = self.adapter(student_global)
        mse = F.mse_loss(adapted_student, teacher_global)
        sp = self.similarity_loss(student_global, teacher_global)
        total = mse + self.sp_weight * sp
        return {"total": total, "mse": mse, "sp": sp}


class MultiTaskLoss(nn.Module):
    """多任务损失组合器：CTC + KD + CE (翻译)。

    Args:
        ctc_weight: CTC 损失权重，默认 1.0
        kd_weight: KD 蒸馏损失权重，默认 0.3
        ce_weight: 翻译 CE 损失权重，默认 0.0（翻译模块未接入时为 0）
        kd_temperature: KD 温度，默认 5.0
        ctc_blank: CTC blank index，默认 2004
        teacher_to_student_map: 教师类别到学生类别的显式映射；启用 KD 时必填
        student_num_classes: 学生 CTC 输出类别总数，默认 2005
    """

    def __init__(self, ctc_weight=1.0, kd_weight=0.3, ce_weight=0.0,
                 kd_temperature=5.0, ctc_blank=2004,
                 teacher_to_student_map=None, student_num_classes=2005,
                 teacher_blank=0, kd_exclude_blank=True,
                 kd_type="frame", blank_filter_threshold=0.95,
                 corrnet_frame_weight=0.25, corrnet_path_weight=1.0,
                 corrnet_blank_weight=0.25, corrnet_peak_weight=0.2,
                 corrnet_boundary_weight=0.1,
                 corrnet_min_teacher_confidence=0.0,
                 corrnet_min_target_similarity=0.0,
                 corrnet_confidence_weighted=False,
                 feature_kd_weight=0.0, feature_kd_loss="cosine",
                 feature_kd_student_dim=768, feature_kd_teacher_dim=1024,
                 feature_kd_projector_hidden_dim=512,
                 feature_kd_adapter_hidden_dim=1536, feature_kd_sp_weight=5.0,
                 feature_kd_branch_temperature=0.2,
                 aux_ctc_weight=0.0, aux_ctc_weights=None,
                 self_kd_weight=0.0, self_kd_temperature=1.0,
                 c2st_weight=0.0, sequence_kd_weight=0.0,
                 sequence_kd_min_teacher_advantage=None):
        super().__init__()
        self.ctc_weight = ctc_weight
        self.kd_weight = kd_weight
        self.ce_weight = ce_weight
        self.feature_kd_weight = float(feature_kd_weight)
        self.aux_ctc_weight = float(aux_ctc_weight)
        if self.aux_ctc_weight < 0:
            raise ValueError("aux_ctc_weight must be non-negative")
        self.aux_ctc_weights = {
            str(name): float(weight)
            for name, weight in (aux_ctc_weights or {}).items()
        }
        if any(weight < 0 for weight in self.aux_ctc_weights.values()):
            raise ValueError("auxiliary CTC weights must be non-negative")
        self.self_kd_weight = float(self_kd_weight)
        if self.self_kd_weight < 0:
            raise ValueError("self_kd_weight must be non-negative")
        self.self_kd_loss = IntermediateCTCSelfDistillationLoss(
            num_classes=student_num_classes,
            blank_id=ctc_blank,
            temperature=self_kd_temperature,
        )
        self.c2st_weight = float(c2st_weight)
        if self.c2st_weight < 0:
            raise ValueError("c2st_weight must be non-negative")
        self.sequence_kd_weight = float(sequence_kd_weight)
        if self.sequence_kd_weight < 0:
            raise ValueError("sequence_kd_weight must be non-negative")
        self.sequence_kd_loss = ConfidenceFilteredNBestKDLoss(
            blank_id=ctc_blank,
            min_teacher_advantage=sequence_kd_min_teacher_advantage,
        )
        valid_kd_types = {
            "frame",
            "native_frame",
            "native_ctc_path_posterior",
            "blank_aware_frame",
            "ctc_path_posterior",
            "corrnet_multilevel",
        }
        if kd_type not in valid_kd_types:
            known = ", ".join(sorted(valid_kd_types))
            raise ValueError(
                f"Unsupported kd_type {kd_type!r}; expected one of: {known}"
            )

        self.ctc_loss = nn.CTCLoss(blank=ctc_blank, zero_infinity=True)
        if kd_weight > 0 and teacher_to_student_map is None:
            raise ValueError(
                "teacher_to_student_map is required when KD loss is enabled"
            )
        self.kd_loss = None
        if teacher_to_student_map is not None:
            if kd_type == "corrnet_multilevel":
                self.kd_loss = CorrNetMultiLevelKDLoss(
                    teacher_to_student_map=teacher_to_student_map,
                    teacher_blank_id=teacher_blank,
                    student_blank_id=ctc_blank,
                    temperature=kd_temperature,
                    frame_weight=corrnet_frame_weight,
                    path_weight=corrnet_path_weight,
                    blank_weight=corrnet_blank_weight,
                    peak_weight=corrnet_peak_weight,
                    boundary_weight=corrnet_boundary_weight,
                    min_teacher_confidence=corrnet_min_teacher_confidence,
                    min_target_similarity=corrnet_min_target_similarity,
                    confidence_weighted=corrnet_confidence_weighted,
                )
            elif kd_type in {
                "ctc_path_posterior",
                "native_ctc_path_posterior",
            }:
                self.kd_loss = CTCPathPosteriorKDLoss(
                    teacher_to_student_map=teacher_to_student_map,
                    teacher_blank_id=teacher_blank,
                    student_blank_id=ctc_blank,
                    temperature=kd_temperature,
                )
            elif kd_type == "blank_aware_frame":
                self.kd_loss = BlankAwareFrameKDLoss(
                    teacher_to_student_map=teacher_to_student_map,
                    temperature=kd_temperature,
                    student_num_classes=student_num_classes,
                    teacher_blank=teacher_blank,
                    blank_filter_threshold=blank_filter_threshold,
                )
            else:
                self.kd_loss = SequenceKDLoss(
                    teacher_to_student_map=teacher_to_student_map,
                    temperature=kd_temperature,
                    student_num_classes=student_num_classes,
                    teacher_blank=teacher_blank,
                    exclude_blank=kd_exclude_blank,
                )
        if feature_kd_loss == "cosine":
            self.feature_kd_loss = SequenceFeatureKDLoss(loss_type=feature_kd_loss)
        elif feature_kd_loss == "multi_branch_cosine":
            self.feature_kd_loss = MultiBranchFeatureKDLoss(
                branch_dim=feature_kd_student_dim,
                teacher_dim=feature_kd_teacher_dim,
                projector_hidden_dim=feature_kd_projector_hidden_dim,
            )
        elif feature_kd_loss == "multi_branch_mda":
            self.feature_kd_loss = MultiBranchMDAFeatureKDLoss(
                branch_dim=feature_kd_student_dim,
                teacher_dim=feature_kd_teacher_dim,
            )
        elif feature_kd_loss == "multi_branch_quality_mda":
            self.feature_kd_loss = MultiBranchQualityWeightedMDAFeatureKDLoss(
                branch_dim=feature_kd_student_dim,
                teacher_dim=feature_kd_teacher_dim,
                temperature=feature_kd_branch_temperature,
            )
        elif feature_kd_loss == "wlasl_hint":
            self.feature_kd_loss = WLASLFeatureHintLoss(
                student_dim=feature_kd_student_dim,
                teacher_dim=feature_kd_teacher_dim,
                adapter_hidden_dim=feature_kd_adapter_hidden_dim,
                sp_weight=feature_kd_sp_weight,
            )
        else:
            raise ValueError(f"Unsupported feature KD loss: {feature_kd_loss}")
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=0)

    def forward(self, student_logits, teacher_logits, gloss_ids,
                student_lengths, teacher_lengths, gloss_lengths,
                translation_logits=None, text_ids=None,
                student_features=None, teacher_features=None,
                auxiliary_logits=None, c2st_loss=None,
                sequence_kd_targets=None):
        """计算组合多任务损失。

        Args:
            student_logits: [B, T_out, 2005] 学生 CTC logits
            teacher_logits: [B, T_t, 2001] 教师 logits
            gloss_ids: [B, G] gloss 标注
            student_lengths: [B] 学生输出有效长度
            teacher_lengths: [B] 教师有效长度
            gloss_lengths: [B] gloss 序列长度
            translation_logits: [B, L, text_vocab_size] 翻译输出 (可选, 为 C 预留)
            text_ids: [B, L] 文本标注 (可选, 为 C 预留)

        Returns:
            dict: {
                'total': total_loss,
                'ctc': ctc_loss_value,
                'kd': kd_loss_value,
                'ce': ce_loss_value (if applicable)
            }
        """
        losses = {}

        log_probs = F.log_softmax(student_logits, dim=-1).transpose(0, 1)
        ctc_val = self.ctc_loss(log_probs, gloss_ids, student_lengths, gloss_lengths)
        losses['ctc'] = ctc_val
        total = self.ctc_weight * ctc_val

        if self.aux_ctc_weight > 0:
            if auxiliary_logits is None or isinstance(auxiliary_logits, dict):
                raise ValueError(
                    "a tensor auxiliary_logits is required when legacy "
                    "auxiliary CTC is enabled"
                )
            auxiliary_log_probs = F.log_softmax(
                auxiliary_logits.float(), dim=-1
            ).transpose(0, 1)
            auxiliary_ctc_val = self.ctc_loss(
                auxiliary_log_probs,
                gloss_ids,
                student_lengths,
                gloss_lengths,
            )
            losses['aux_ctc'] = auxiliary_ctc_val
            total = total + self.aux_ctc_weight * auxiliary_ctc_val

        enabled_auxiliary_weights = {
            name: weight
            for name, weight in self.aux_ctc_weights.items()
            if weight > 0
        }
        if enabled_auxiliary_weights:
            if not isinstance(auxiliary_logits, dict):
                raise ValueError(
                    "named auxiliary_logits are required for multi-level "
                    "auxiliary CTC"
                )
            for name, weight in enabled_auxiliary_weights.items():
                if name not in auxiliary_logits:
                    raise ValueError(
                        f"auxiliary_logits are missing enabled level {name!r}"
                    )
                named_log_probs = F.log_softmax(
                    auxiliary_logits[name].float(),
                    dim=-1,
                ).transpose(0, 1)
                named_ctc = self.ctc_loss(
                    named_log_probs,
                    gloss_ids,
                    student_lengths,
                    gloss_lengths,
                )
                losses[f'aux_ctc_{name}'] = named_ctc
                total = total + weight * named_ctc

        if self.self_kd_weight > 0:
            if not isinstance(auxiliary_logits, dict):
                raise ValueError(
                    "named auxiliary_logits are required when intermediate "
                    "self-KD is enabled"
                )
            if 'encoder' not in auxiliary_logits:
                raise ValueError(
                    "auxiliary_logits are missing the encoder level required "
                    "for intermediate self-KD"
                )
            self_kd_val = self.self_kd_loss(
                auxiliary_logits['encoder'],
                student_logits,
                gloss_ids,
                student_lengths,
                student_lengths,
                gloss_lengths,
            )
            losses['self_kd'] = self_kd_val
            total = total + self.self_kd_weight * self_kd_val

        if self.c2st_weight > 0:
            if c2st_loss is None:
                raise ValueError(
                    "c2st_loss is required when C2ST-lite is enabled"
                )
            if c2st_loss.ndim != 0:
                raise ValueError("c2st_loss must be a scalar tensor")
            losses['c2st'] = c2st_loss
            total = total + self.c2st_weight * c2st_loss

        if self.sequence_kd_weight > 0:
            if sequence_kd_targets is None:
                raise ValueError(
                    "sequence_kd_targets are required when sequence KD is enabled"
                )
            sequence_kd_val = self.sequence_kd_loss(
                student_logits,
                student_lengths,
                sequence_kd_targets,
                target_ids=gloss_ids,
                target_lengths=gloss_lengths,
            )
            losses['sequence_kd'] = sequence_kd_val
            total = total + self.sequence_kd_weight * sequence_kd_val

        if self.kd_weight > 0:
            if isinstance(
                self.kd_loss,
                (CTCPathPosteriorKDLoss, CorrNetMultiLevelKDLoss),
            ):
                kd_result = self.kd_loss(
                    student_logits,
                    teacher_logits,
                    gloss_ids,
                    student_lengths,
                    teacher_lengths,
                    gloss_lengths,
                )
            else:
                kd_result = self.kd_loss(
                    student_logits,
                    teacher_logits,
                    student_lengths,
                    teacher_lengths,
                )
            if isinstance(kd_result, dict):
                kd_val = kd_result["total"]
                for component_name in CorrNetMultiLevelKDLoss.component_names:
                    losses[f"kd_{component_name}"] = kd_result[component_name]
            else:
                kd_val = kd_result
            losses['kd'] = kd_val
            total = total + self.kd_weight * kd_val

        if self.feature_kd_weight > 0:
            if student_features is None or teacher_features is None:
                raise ValueError(
                    "student_features and teacher_features are required when feature KD is enabled"
                )
            feature_kd_result = self.feature_kd_loss(
                student_features,
                teacher_features,
                student_lengths,
                teacher_lengths,
            )
            if isinstance(feature_kd_result, dict):
                feature_kd_val = feature_kd_result['total']
                if 'mse' in feature_kd_result:
                    losses['feature_hint_mse'] = feature_kd_result['mse']
                    losses['feature_hint_sp'] = feature_kd_result['sp']
                else:
                    for branch_name in MultiBranchFeatureKDLoss.branch_names:
                        losses[f'branch_feature_kd_{branch_name}'] = (
                            feature_kd_result[branch_name]
                        )
                        weight_key = f'weight_{branch_name}'
                        if weight_key in feature_kd_result:
                            losses[f'branch_feature_kd_weight_{branch_name}'] = (
                                feature_kd_result[weight_key]
                            )
            else:
                feature_kd_val = feature_kd_result
            losses['feature_kd'] = feature_kd_val
            total = total + self.feature_kd_weight * feature_kd_val

        if self.ce_weight > 0 and translation_logits is not None and text_ids is not None:
            B, L, V = translation_logits.shape
            ce_val = self.ce_loss(
                translation_logits.reshape(B * L, V),
                text_ids.reshape(B * L)
            )
            losses['ce'] = ce_val
            total = total + self.ce_weight * ce_val

        losses['total'] = total
        return losses
