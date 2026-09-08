#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import argparse
import json
import random
import numpy as np
from pathlib import Path

# 路径修复：确保项目根目录在 sys.path 中，以便直接运行和引用
CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import torch

import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.common.transforms.cslt_augment import SkeletonSpatialAugment
from src.common.teacher_cache import (
    atomic_write_json,
    manifest_sha256,
    sha256_file,
    validate_cache_for_training,
)
from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.architecture.four_part_stgcn import (
    FourPartMultiStreamSTGCN,
)
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.c2st_lite import (
    C2STLiteDecoder,
    masked_sequence_cross_entropy,
)
from src.student_model.architecture.c2st import C2STContextualTransducer
from src.student_model.evaluate_cslt import evaluate_model
from src.student_model.architecture.logit_loss import (
    AuxiliaryCTCHead,
    FeatureProjector,
    MultiTaskLoss,
    build_teacher_to_student_class_map,
)
from src.student_model.architecture.hypersign_training import (
    HYPERSIGN_PART_NAMES,
    compute_uncertainty_aware_collaborative_distillation,
)
from src.student_model.distillation.sequence_nbest_kd import SequenceNBestCache


C2ST_CALIBRATION_OBJECTIVE = "gt_nll_edit_risk_v2"
CORRNET_KD_COMPONENT_NAMES = ("frame", "path", "blank", "peak", "boundary")


DISTILLATION_RECIPES = {
    "logits003": {
        "kd_weight": 0.03,
        "kd_temperature": 5.0,
        "kd_warmup_epochs": 0,
        "kd_decay_start_epoch": 0,
        "kd_final_weight": None,
        "feature_kd_weight": 0.0,
        "feature_kd_loss": "cosine",
        "feature_kd_warmup_epochs": 0,
        "feature_kd_sp_weight": 0.0,
        "aux_ctc_weight": 0.0,
        "spatial_augment_probability": 0.0,
        "epochs": 10,
    },
    "blank_aware_frame_kd_v1": {
        "kd_weight": 0.03,
        "kd_temperature": 4.0,
        "kd_type": "blank_aware_frame",
        "blank_filter_threshold": 0.95,
        "kd_warmup_epochs": 0,
        "kd_decay_start_epoch": 0,
        "kd_final_weight": None,
        "feature_kd_weight": 0.0,
        "feature_kd_loss": "cosine",
        "feature_kd_warmup_epochs": 0,
        "feature_kd_sp_weight": 0.0,
        "aux_ctc_weight": 0.0,
        "spatial_augment_probability": 0.0,
        "epochs": 10,
    },
    "blank_aware_frame_kd_v2_decay": {
        "kd_weight": 0.005,
        "kd_temperature": 4.0,
        "kd_type": "blank_aware_frame",
        "blank_filter_threshold": 0.95,
        "kd_warmup_epochs": 0,
        "kd_decay_start_epoch": 6,
        "kd_final_weight": 0.0,
        "feature_kd_weight": 0.0,
        "feature_kd_loss": "cosine",
        "feature_kd_warmup_epochs": 0,
        "feature_kd_sp_weight": 0.0,
        "aux_ctc_weight": 0.0,
        "spatial_augment_probability": 0.0,
        "epochs": 10,
    },
    "holistic77_logits003_v1": {
        "skeleton_layout": "holistic77",
        "kd_weight": 0.03,
        "kd_temperature": 5.0,
        "kd_warmup_epochs": 0,
        "kd_decay_start_epoch": 0,
        "kd_final_weight": None,
        "kd_include_blank": False,
        "ce_weight": 0.0,
        "feature_kd_weight": 0.0,
        "feature_kd_loss": "cosine",
        "feature_kd_warmup_epochs": 0,
        "feature_kd_sp_weight": 0.0,
        "aux_ctc_weight": 0.0,
        "aux_ctc_encoder_weight": 0.0,
        "aux_ctc_adapter_weight": 0.0,
        "c2st_weight": 0.0,
        "spatial_augment_probability": 0.0,
    },
    # Validated CSL-Daily recipe. Keep augmentation and logits schedules out so
    # the global hint remains the only change relative to the logits baseline.
    "precision_hint_v1": {
        "kd_weight": 0.03,
        "kd_temperature": 5.0,
        "kd_warmup_epochs": 0,
        "kd_decay_start_epoch": 0,
        "kd_final_weight": None,
        "feature_kd_weight": 0.04,
        "feature_kd_loss": "wlasl_hint",
        "feature_kd_warmup_epochs": 3,
        "feature_kd_sp_weight": 5.0,
        "aux_ctc_weight": 0.0,
        "spatial_augment_probability": 0.0,
        "epochs": 10,
    },
    # S2Net-inspired adaptation: one independent training-only projector per
    # joint/bone/motion student pathway, supervised by the same CorrNet feature
    # sequence. Logits KD remains the proven 0.03 incumbent.
    "s2net_branch_v1": {
        "kd_weight": 0.03,
        "kd_temperature": 5.0,
        "kd_warmup_epochs": 0,
        "kd_decay_start_epoch": 0,
        "kd_final_weight": None,
        "feature_kd_weight": 0.005,
        "feature_kd_loss": "multi_branch_cosine",
        "feature_kd_warmup_epochs": 3,
        "feature_kd_sp_weight": 0.0,
        "aux_ctc_weight": 0.0,
        "spatial_augment_probability": 0.0,
        "epochs": 10,
    },
    # Controlled projector-structure ablation. Relative to s2net_branch_v1,
    # only the feature objective changes: shallow Linear+ReLU projectors are
    # averaged before one direction-alignment loss.
    "s2net_mda_v2": {
        "kd_weight": 0.03,
        "kd_temperature": 5.0,
        "kd_warmup_epochs": 0,
        "kd_decay_start_epoch": 0,
        "kd_final_weight": None,
        "feature_kd_weight": 0.005,
        "feature_kd_loss": "multi_branch_mda",
        "feature_kd_warmup_epochs": 3,
        "feature_kd_sp_weight": 0.0,
        "aux_ctc_weight": 0.0,
        "spatial_augment_probability": 0.0,
        "epochs": 10,
    },
    # Gradient-calibrated MDA recipe. The one-batch controlled comparison
    # keeps FeatureKD below 0.1% of the CTC gradient norm at this weight.
    "s2net_mda_w05_v3": {
        "kd_weight": 0.03,
        "kd_temperature": 5.0,
        "kd_warmup_epochs": 0,
        "kd_decay_start_epoch": 0,
        "kd_final_weight": None,
        "feature_kd_weight": 0.05,
        "feature_kd_loss": "multi_branch_mda",
        "feature_kd_warmup_epochs": 3,
        "feature_kd_sp_weight": 0.0,
        "aux_ctc_weight": 0.0,
        "spatial_augment_probability": 0.0,
        "epochs": 10,
    },
    # Late representation-curriculum ablation: preserve the stable uniform MDA
    # path through epoch 8, halve it at epoch 9, and let logits/CTC finish alone.
    "s2net_mda_late_decay_v6": {
        "kd_weight": 0.03,
        "kd_temperature": 5.0,
        "kd_warmup_epochs": 0,
        "kd_decay_start_epoch": 0,
        "kd_final_weight": None,
        "feature_kd_weight": 0.05,
        "feature_kd_loss": "multi_branch_mda",
        "feature_kd_warmup_epochs": 3,
        "feature_kd_decay_start_epoch": 8,
        "feature_kd_final_weight": 0.0,
        "feature_kd_sp_weight": 0.0,
        "aux_ctc_weight": 0.0,
        "spatial_augment_probability": 0.0,
        "epochs": 10,
    },
    # Quality-aware MDA ablation. Keep every v3 training hyperparameter and
    # replace only uniform projector averaging with detached alignment-quality
    # weights so a persistently weak branch cannot dominate the fused hint.
    "s2net_quality_mda_v4": {
        "kd_weight": 0.03,
        "kd_temperature": 5.0,
        "kd_warmup_epochs": 0,
        "kd_decay_start_epoch": 0,
        "kd_final_weight": None,
        "feature_kd_weight": 0.05,
        "feature_kd_loss": "multi_branch_quality_mda",
        "feature_kd_warmup_epochs": 3,
        "feature_kd_decay_start_epoch": 0,
        "feature_kd_final_weight": None,
        "feature_kd_sp_weight": 0.0,
        "feature_kd_branch_temperature": 0.2,
        "aux_ctc_weight": 0.0,
        "spatial_augment_probability": 0.0,
        "epochs": 10,
    },
    # Continue the quality-aware representation curriculum through epoch 5,
    # then remove the feature constraint linearly so the proven logits/CTC
    # objectives control late optimization.
    "s2net_quality_mda_decay_v5": {
        "kd_weight": 0.03,
        "kd_temperature": 5.0,
        "kd_warmup_epochs": 0,
        "kd_decay_start_epoch": 0,
        "kd_final_weight": None,
        "feature_kd_weight": 0.05,
        "feature_kd_loss": "multi_branch_quality_mda",
        "feature_kd_warmup_epochs": 3,
        "feature_kd_decay_start_epoch": 6,
        "feature_kd_final_weight": 0.0,
        "feature_kd_sp_weight": 0.0,
        "feature_kd_branch_temperature": 0.2,
        "aux_ctc_weight": 0.0,
        "spatial_augment_probability": 0.0,
        "epochs": 10,
    },
    # Context-aware auxiliary training while preserving the deployable CTC
    # model. Two auxiliary CTC heads supervise pre/post-adapter features; the
    # causal gloss decoder cross-attends to the post-adapter sequence.
    "c2st_lite_aux2_v1": {
        "kd_weight": 0.03,
        "kd_temperature": 5.0,
        "kd_warmup_epochs": 0,
        "kd_decay_start_epoch": 0,
        "kd_final_weight": None,
        "feature_kd_weight": 0.0,
        "feature_kd_loss": "cosine",
        "feature_kd_warmup_epochs": 0,
        "feature_kd_sp_weight": 0.0,
        "aux_ctc_weight": 0.0,
        "aux_ctc_encoder_weight": 0.03,
        "aux_ctc_adapter_weight": 0.05,
        "aux_ctc_decay_start_epoch": 8,
        "aux_ctc_decay_end_epoch": 10,
        "aux_ctc_final_scale": 0.0,
        "c2st_weight": 0.2,
        "c2st_d_model": 256,
        "c2st_nhead": 4,
        "c2st_num_layers": 2,
        "c2st_ff_dim": 1024,
        "c2st_dropout": 0.1,
        "c2st_max_target_length": 64,
        "spatial_augment_probability": 0.0,
        "epochs": 10,
    },
    # Full C2ST objective plus target-conditioned CTC path-posterior and
    # feature distillation.  The C2ST sidecar is training/inference capable;
    # the deployable skeleton CTC model remains checkpoint-compatible.
    "full_c2st_path_kd_v1": {
        "kd_weight": 0.05,
        "kd_temperature": 1.0,
        "kd_type": "ctc_path_posterior",
        "kd_warmup_epochs": 1,
        "kd_decay_start_epoch": 8,
        "kd_final_weight": 0.02,
        "feature_kd_weight": 0.005,
        "feature_kd_loss": "cosine",
        "feature_kd_warmup_epochs": 2,
        "feature_kd_sp_weight": 0.0,
        "aux_ctc_weight": 0.0,
        "aux_ctc_encoder_weight": 0.0,
        "aux_ctc_adapter_weight": 0.0,
        "c2st_type": "full",
        "c2st_weight": 0.1,
        "c2st_d_model": 256,
        "c2st_language_num_layers": 2,
        "c2st_dropout": 0.1,
        "c2st_max_target_length": 64,
        "c2st_consistency_weight": 1.0,
        "c2st_sequence_calibration_weight": 1.0,
        "c2st_calibration_beam_width": 4,
        "c2st_calibration_token_top_k": 4,
        "c2st_gloss_token_min_id": 4,
        "spatial_augment_probability": 0.0,
        "epochs": 10,
    },
    # Isolated, alignment-aware KD recipe for the deployable holistic77 model.
    # External CorrNet supervision is deliberately weak because earlier 0.03+
    # path-KD runs regressed WER.  The encoder head and its self-KD objective
    # are training-only and are removed when the core CSLTModel is exported.
    "holistic77_path_self_kd_v1": {
        "skeleton_layout": "holistic77",
        "kd_weight": 0.003,
        "kd_temperature": 1.0,
        "kd_type": "ctc_path_posterior",
        "kd_warmup_epochs": 2,
        "kd_decay_start_epoch": 9,
        "kd_final_weight": 0.0,
        "kd_include_blank": False,
        "feature_kd_weight": 0.0,
        "feature_kd_loss": "cosine",
        "feature_kd_warmup_epochs": 0,
        "feature_kd_sp_weight": 0.0,
        "aux_ctc_weight": 0.0,
        "aux_ctc_encoder_weight": 0.05,
        "aux_ctc_adapter_weight": 0.0,
        "aux_ctc_decay_start_epoch": 9,
        "aux_ctc_decay_end_epoch": 12,
        "aux_ctc_final_scale": 0.0,
        "self_kd_weight": 0.01,
        "self_kd_temperature": 1.0,
        "self_kd_warmup_epochs": 2,
        "self_kd_decay_start_epoch": 9,
        "self_kd_final_weight": 0.0,
        "c2st_weight": 0.0,
        "spatial_augment_probability": 0.0,
        "epochs": 12,
    },
    # CoSign and the CSLT student share the same 2005-class vocabulary.  Match
    # target-conditioned CTC path posteriors instead of raw frame positions,
    # then anneal the weak teacher constraint so final epochs can optimize CTC.
    "holistic77_cosign_path_kd_v1": {
        "skeleton_layout": "holistic77",
        "kd_weight": 0.005,
        "kd_temperature": 1.0,
        "kd_type": "native_ctc_path_posterior",
        "kd_warmup_epochs": 1,
        "kd_decay_start_epoch": 6,
        "kd_final_weight": 0.0,
        "kd_include_blank": False,
        "feature_kd_weight": 0.0,
        "aux_ctc_weight": 0.0,
        "aux_ctc_encoder_weight": 0.0,
        "aux_ctc_adapter_weight": 0.0,
        "self_kd_weight": 0.0,
        "hypersign_part_ctc_weight": 0.0,
        "hypersign_uacd_weight": 0.0,
        "c2st_weight": 0.0,
        "sequence_kd_weight": 0.0,
        "spatial_augment_probability": 0.0,
        "early_stopping_patience": 4,
        "early_stopping_start_epoch": 7,
        "epochs": 10,
    },
    # Same controlled CoSign path-KD experiment, but use asymmetric PCGrad:
    # the ground-truth CTC gradient is never modified, while only the part of
    # the weighted teacher gradient that points against CTC is removed.
    "holistic77_cosign_path_kd_pcgrad_v1": {
        "skeleton_layout": "holistic77",
        "kd_weight": 0.005,
        "kd_temperature": 1.0,
        "kd_type": "native_ctc_path_posterior",
        "kd_gradient_surgery": "ctc_primary_pcgrad",
        "kd_warmup_epochs": 1,
        "kd_decay_start_epoch": 6,
        "kd_final_weight": 0.0,
        "kd_include_blank": False,
        "feature_kd_weight": 0.0,
        "aux_ctc_weight": 0.0,
        "aux_ctc_encoder_weight": 0.0,
        "aux_ctc_adapter_weight": 0.0,
        "self_kd_weight": 0.0,
        "hypersign_part_ctc_weight": 0.0,
        "hypersign_uacd_weight": 0.0,
        "c2st_weight": 0.0,
        "sequence_kd_weight": 0.0,
        "spatial_augment_probability": 0.0,
        "early_stopping_patience": 4,
        "early_stopping_start_epoch": 7,
        "epochs": 10,
    },
    # CorrNet+ full-frame supervision with complementary temporal cues.  The
    # logits terms share one time alignment, while the feature projector is a
    # training-only 1024-D alignment head and is not exported with the student.
    "holistic77_corrnet_multilevel_kd_v1": {
        "skeleton_layout": "holistic77",
        "kd_weight": 0.05,
        "kd_temperature": 2.0,
        "kd_type": "corrnet_multilevel",
        "kd_warmup_epochs": 2,
        "kd_decay_start_epoch": 14,
        "kd_final_weight": 0.02,
        "kd_include_blank": True,
        "corrnet_frame_weight": 0.25,
        "corrnet_path_weight": 1.0,
        "corrnet_blank_weight": 0.25,
        "corrnet_peak_weight": 0.20,
        "corrnet_boundary_weight": 0.10,
        "feature_kd_weight": 0.01,
        "feature_kd_loss": "cosine",
        "feature_kd_warmup_epochs": 2,
        "feature_kd_decay_start_epoch": 14,
        "feature_kd_final_weight": 0.003,
        "feature_kd_projector": "mlp",
        "feature_kd_projector_hidden_dim": 512,
        "feature_kd_sp_weight": 0.0,
        "aux_ctc_weight": 0.0,
        "aux_ctc_encoder_weight": 0.0,
        "aux_ctc_adapter_weight": 0.0,
        "self_kd_weight": 0.0,
        "hypersign_part_ctc_weight": 0.0,
        "hypersign_uacd_weight": 0.0,
        "c2st_weight": 0.0,
        "sequence_kd_weight": 0.0,
        "spatial_augment_probability": 0.0,
        "epochs": 20,
    },
    # Conservative hybrid recipe derived from the v1 gradient audit.  Frame
    # KD is confidence/agreement gated and substantially reduced; the existing
    # offline-filtered N-best targets add sequence supervision without changing
    # the deployable ST-GCN architecture.
    "holistic77_corrnet_confidence_nbest_kd_v2": {
        "skeleton_layout": "holistic77",
        "kd_weight": 0.0125,
        "kd_temperature": 2.0,
        "kd_type": "corrnet_multilevel",
        "kd_warmup_epochs": 5,
        "kd_decay_start_epoch": 9,
        "kd_final_weight": 0.0025,
        "kd_include_blank": True,
        "corrnet_frame_weight": 0.10,
        "corrnet_path_weight": 1.0,
        "corrnet_blank_weight": 0.10,
        "corrnet_peak_weight": 0.05,
        "corrnet_boundary_weight": 0.05,
        "corrnet_min_teacher_confidence": 0.55,
        "corrnet_min_target_similarity": 0.75,
        "corrnet_confidence_weighted": True,
        "feature_kd_weight": 0.02,
        "feature_kd_loss": "cosine",
        "feature_kd_warmup_epochs": 5,
        "feature_kd_decay_start_epoch": 9,
        "feature_kd_final_weight": 0.005,
        "feature_kd_projector": "mlp",
        "feature_kd_projector_hidden_dim": 512,
        "feature_kd_sp_weight": 0.0,
        "sequence_kd_weight": 0.01,
        "sequence_kd_warmup_epochs": 5,
        "sequence_kd_decay_start_epoch": 9,
        "sequence_kd_final_weight": 0.0,
        "aux_ctc_weight": 0.0,
        "aux_ctc_encoder_weight": 0.0,
        "aux_ctc_adapter_weight": 0.0,
        "self_kd_weight": 0.0,
        "hypersign_part_ctc_weight": 0.0,
        "hypersign_uacd_weight": 0.0,
        "c2st_weight": 0.0,
        "spatial_augment_probability": 0.0,
        "epochs": 12,
    },
    # Training-only N-best sequence supervision. The teacher is decoded and
    # confidence-filtered offline, so training neither loads teacher tensors
    # nor changes the deployable student architecture.
    "holistic77_nbest_sequence_kd_v1": {
        "skeleton_layout": "holistic77",
        "kd_weight": 0.0,
        "feature_kd_weight": 0.0,
        "aux_ctc_weight": 0.0,
        "aux_ctc_encoder_weight": 0.0,
        "aux_ctc_adapter_weight": 0.0,
        "self_kd_weight": 0.0,
        "hypersign_part_ctc_weight": 0.0,
        "hypersign_uacd_weight": 0.0,
        "c2st_weight": 0.0,
        "sequence_kd_weight": 0.02,
        "sequence_kd_warmup_epochs": 2,
        "sequence_kd_decay_start_epoch": 5,
        "sequence_kd_final_weight": 0.0,
        "spatial_augment_probability": 0.0,
        "epochs": 6,
    },
    # Pure sequence-level distillation from a composed CoSign + CorrNet N-best
    # cache. Frame/path logits and feature KD stay disabled. At each update a
    # teacher contributes only when its top sequence is strictly closer to the
    # ground truth than the student's current greedy CTC sequence.
    "holistic77_dual_teacher_advantage_nbest_kd_v1": {
        "skeleton_layout": "holistic77",
        "kd_weight": 0.0,
        "feature_kd_weight": 0.0,
        "aux_ctc_weight": 0.0,
        "aux_ctc_encoder_weight": 0.0,
        "aux_ctc_adapter_weight": 0.0,
        "self_kd_weight": 0.0,
        "hypersign_part_ctc_weight": 0.0,
        "hypersign_uacd_weight": 0.0,
        "c2st_weight": 0.0,
        "sequence_kd_weight": 0.01,
        "sequence_kd_warmup_epochs": 2,
        "sequence_kd_decay_start_epoch": 6,
        "sequence_kd_final_weight": 0.0,
        "sequence_kd_min_teacher_advantage": 0.0,
        "spatial_augment_probability": 0.0,
        "early_stopping_patience": 3,
        "early_stopping_start_epoch": 4,
        "epochs": 8,
    },
}


def get_distillation_recipe(name):
    """Return an isolated copy of a named, controlled KD configuration."""
    try:
        return dict(DISTILLATION_RECIPES[str(name)])
    except KeyError as exc:
        known = ", ".join(sorted(DISTILLATION_RECIPES))
        raise ValueError(
            f"Unknown distillation recipe {name!r}; expected one of: {known}"
        ) from exc


def resolve_kd_blank_mode(kd_type, kd_include_blank=False):
    """Return the effective treatment of the teacher blank class."""
    if kd_type == "blank_aware_frame":
        return "downweighted"
    if kd_type == "frame":
        return "included" if kd_include_blank else "excluded"
    if kd_type == "native_frame":
        return "included_student_native"
    if kd_type == "ctc_path_posterior":
        return "target_conditioned_path_posterior"
    if kd_type == "native_ctc_path_posterior":
        return "target_conditioned_path_posterior_student_native"
    if kd_type == "corrnet_multilevel":
        return "full_posterior_and_temporal_cues"
    raise ValueError(f"Unsupported kd_type {kd_type!r}")


def resolve_teacher_class_map(
    *,
    kd_type,
    teacher_gloss_dict_path,
    student_vocab_path,
    teacher_blank=0,
    student_blank=2004,
):
    """Build CorrNet's lexical map or CoSign's native identity map."""
    student_vocab_path = Path(student_vocab_path)
    if not student_vocab_path.is_file():
        raise FileNotFoundError(
            f"Student gloss vocabulary not found: {student_vocab_path}"
        )
    if kd_type in {'native_frame', 'native_ctc_path_posterior'}:
        return torch.arange(int(student_blank) + 1, dtype=torch.long)

    teacher_gloss_dict_path = Path(teacher_gloss_dict_path)
    if not teacher_gloss_dict_path.is_file():
        raise FileNotFoundError(
            f"Teacher gloss dictionary not found: {teacher_gloss_dict_path}"
        )
    teacher_gloss_dict = np.load(
        teacher_gloss_dict_path, allow_pickle=True
    ).item()
    with student_vocab_path.open('r', encoding='utf-8') as f:
        student_gloss_vocab = json.load(f)
    return build_teacher_to_student_class_map(
        teacher_gloss_dict,
        student_gloss_vocab,
        teacher_blank=teacher_blank,
        student_blank=student_blank,
    )


def apply_distillation_recipe(args):
    """Apply a named recipe; custom leaves all explicit CLI values untouched."""
    if args.distillation_recipe == "custom":
        return {}
    values = get_distillation_recipe(args.distillation_recipe)
    for key, value in values.items():
        setattr(args, key, value)
    return values


class DualLogger(object):
    """
    双向日志记录器，同时将输出流输出到控制台和指定日志文件，并实时刷新。
    """
    def __init__(self, terminal, file_path):
        self.terminal = terminal
        self.log_file = open(file_path, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.terminal.flush()
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()


def set_random_seed(seed):
    """Seed Python, NumPy, and PyTorch for controlled training comparisons."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_data_order_generator(seed):
    """Create a DataLoader RNG isolated from model/module initialization."""
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def capture_random_state(data_order_generator=None):
    """Capture reproducibility state using weights-only-safe values."""
    numpy_state = np.random.get_state()
    state = {
        'python': random.getstate(),
        'numpy': {
            'bit_generator': numpy_state[0],
            'keys': torch.from_numpy(numpy_state[1].copy()),
            'position': int(numpy_state[2]),
            'has_gauss': int(numpy_state[3]),
            'cached_gaussian': float(numpy_state[4]),
        },
        'torch': torch.get_rng_state(),
        'cuda': (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
    }
    if data_order_generator is not None:
        state['data_order_generator'] = data_order_generator.get_state()
    return state


def make_weights_only_safe(value):
    """Recursively remove NumPy objects rejected by safe torch loading."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if isinstance(value, dict):
        return {
            key: make_weights_only_safe(item)
            for key, item in value.items()
        }
    if isinstance(value, tuple):
        return tuple(make_weights_only_safe(item) for item in value)
    if isinstance(value, list):
        return [make_weights_only_safe(item) for item in value]
    return value


def atomic_save_checkpoint(payload, checkpoint_path):
    """Write a weights-only-safe checkpoint without exposing a partial file."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint_path.with_suffix(
        checkpoint_path.suffix + '.tmp'
    )
    torch.save(make_weights_only_safe(payload), temporary_path)
    os.replace(temporary_path, checkpoint_path)


def validate_batch_checkpoint_interval(interval, accumulation_steps):
    """Require rolling checkpoints to land after a complete optimizer step."""
    interval = int(interval)
    accumulation_steps = int(accumulation_steps)
    if interval < 0:
        raise ValueError('--batch_checkpoint_interval must be non-negative')
    if accumulation_steps <= 0:
        raise ValueError('--accumulation_steps must be positive')
    if interval and interval % accumulation_steps != 0:
        raise ValueError(
            '--batch_checkpoint_interval must be a multiple of '
            '--accumulation_steps'
        )


def training_loop_state_from_checkpoint(checkpoint):
    """Resolve epoch- and batch-scoped checkpoints to a loop position."""
    scope = checkpoint.get('checkpoint_scope', 'epoch')
    if scope == 'epoch':
        start_epoch = int(checkpoint['epoch'])
        resume_batch_index = 0
        epoch_start_state = None
        epoch_statistics = None
    elif scope == 'batch':
        start_epoch = int(checkpoint.get('epoch_index', checkpoint['epoch']))
        resume_batch_index = int(checkpoint.get('next_batch_index', -1))
        epoch_start_state = checkpoint.get(
            'epoch_start_data_order_generator_state'
        )
        epoch_statistics = checkpoint.get('epoch_statistics')
        if resume_batch_index < 0:
            raise ValueError(
                'Batch checkpoint next_batch_index must be non-negative'
            )
        if epoch_start_state is None:
            raise ValueError(
                'Batch checkpoint is missing '
                'epoch_start_data_order_generator_state'
            )
        if epoch_statistics is None:
            raise ValueError(
                'Batch checkpoint is missing epoch_statistics'
            )
    else:
        raise ValueError(f'Unsupported checkpoint_scope: {scope!r}')

    if start_epoch < 0:
        raise ValueError('Resume checkpoint epoch must be non-negative')
    return {
        'start_epoch': start_epoch,
        'resume_batch_index': resume_batch_index,
        'epoch_start_data_order_generator_state': epoch_start_state,
        'epoch_statistics': epoch_statistics,
    }


def load_weights_only_checkpoint(checkpoint_path):
    """Safely load tensor checkpoints, including legacy NumPy scalars."""
    from numpy._core.multiarray import scalar as numpy_scalar_constructor

    legacy_numpy_globals = [
        numpy_scalar_constructor,
        np.dtype,
        type(np.dtype(np.float64)),
    ]
    with torch.serialization.safe_globals(legacy_numpy_globals):
        return torch.load(
            checkpoint_path,
            map_location='cpu',
            weights_only=True,
        )


def restore_random_state(state, data_order_generator=None):
    """Restore Python, NumPy, PyTorch, CUDA, and DataLoader RNG streams."""
    if not state:
        return
    random.setstate(state['python'])
    numpy_state = state['numpy']
    np.random.set_state((
        numpy_state['bit_generator'],
        numpy_state['keys'].cpu().numpy(),
        int(numpy_state['position']),
        int(numpy_state['has_gauss']),
        float(numpy_state['cached_gaussian']),
    ))
    torch.set_rng_state(state['torch'].cpu())
    if torch.cuda.is_available() and state.get('cuda') is not None:
        torch.cuda.set_rng_state_all(state['cuda'])
    if (data_order_generator is not None
            and state.get('data_order_generator') is not None):
        data_order_generator.set_state(state['data_order_generator'].cpu())


def feature_kd_weight_for_epoch(
        base_weight, epoch_index, warmup_epochs, total_epochs=None,
        decay_start_epoch=0, final_weight=None):
    """Warm up feature KD, then optionally linearly decay it."""
    base_weight = float(base_weight)
    epoch_index = int(epoch_index)
    warmup_epochs = int(warmup_epochs)
    decay_start_epoch = int(decay_start_epoch)
    if base_weight < 0:
        raise ValueError("feature_kd_weight must be non-negative")
    if warmup_epochs < 0:
        raise ValueError("feature_kd_warmup_epochs must be non-negative")
    if epoch_index < 0:
        raise ValueError("epoch_index must be non-negative")
    if total_epochs is None:
        if decay_start_epoch or final_weight is not None:
            raise ValueError(
                "total_epochs is required when feature KD decay is configured"
            )
    else:
        total_epochs = int(total_epochs)
        if total_epochs <= 0:
            raise ValueError("total_epochs must be positive")
        if epoch_index >= total_epochs:
            raise ValueError("epoch_index must be below total_epochs")
        if not 0 <= warmup_epochs <= total_epochs:
            raise ValueError(
                "feature_kd_warmup_epochs must be within [0, total_epochs]"
            )
        if not 0 <= decay_start_epoch <= total_epochs:
            raise ValueError(
                "feature_kd_decay_start_epoch must be within [0, total_epochs]"
            )

    final_weight = (
        base_weight if final_weight is None else float(final_weight)
    )
    if not 0 <= final_weight <= base_weight:
        raise ValueError(
            "feature_kd_final_weight must be within "
            "[0, feature_kd_weight]"
        )
    if decay_start_epoch and decay_start_epoch <= warmup_epochs:
        raise ValueError(
            "feature_kd_decay_start_epoch must be after "
            "feature_kd_warmup_epochs"
        )

    if base_weight == 0 or warmup_epochs == 0:
        current_weight = base_weight
    else:
        progress = min(epoch_index / warmup_epochs, 1.0)
        current_weight = base_weight * progress

    epoch_number = epoch_index + 1
    if decay_start_epoch and epoch_number >= decay_start_epoch:
        if epoch_number == total_epochs:
            return final_weight
        decay_progress = (epoch_number - decay_start_epoch) / (
            total_epochs - decay_start_epoch
        )
        current_weight = (
            base_weight
            + (final_weight - base_weight) * decay_progress
        )
    return current_weight


def kd_weight_for_epoch(base_weight, epoch_number, total_epochs,
                        warmup_epochs=0, decay_start_epoch=0,
                        final_weight=None):
    """Return the logits-KD weight for a one-based training epoch."""
    base_weight = float(base_weight)
    epoch_number = int(epoch_number)
    total_epochs = int(total_epochs)
    warmup_epochs = int(warmup_epochs)
    decay_start_epoch = int(decay_start_epoch)
    final_weight = base_weight if final_weight is None else float(final_weight)

    if base_weight < 0:
        raise ValueError("kd_weight must be non-negative")
    if total_epochs <= 0:
        raise ValueError("total_epochs must be positive")
    if not 1 <= epoch_number <= total_epochs:
        raise ValueError("epoch_number must be within [1, total_epochs]")
    if not 0 <= warmup_epochs <= total_epochs:
        raise ValueError("kd_warmup_epochs must be within [0, total_epochs]")
    if not 0 <= decay_start_epoch <= total_epochs:
        raise ValueError("kd_decay_start_epoch must be within [0, total_epochs]")
    if not 0 <= final_weight <= base_weight:
        raise ValueError("kd_final_weight must be within [0, kd_weight]")
    if decay_start_epoch and decay_start_epoch <= warmup_epochs:
        raise ValueError("kd_decay_start_epoch must be after kd_warmup_epochs")

    if warmup_epochs <= 1:
        current_weight = base_weight
    else:
        warmup_progress = min((epoch_number - 1) / (warmup_epochs - 1), 1.0)
        current_weight = base_weight * warmup_progress

    if decay_start_epoch and epoch_number >= decay_start_epoch:
        if epoch_number == total_epochs:
            return final_weight
        decay_progress = (epoch_number - decay_start_epoch) / (
            total_epochs - decay_start_epoch
        )
        current_weight = base_weight + (final_weight - base_weight) * decay_progress
    return current_weight


def self_kd_weight_for_epoch(base_weight, epoch_number, total_epochs,
                             warmup_epochs=0, decay_start_epoch=0,
                             final_weight=None):
    """Return the independent intermediate self-KD weight for an epoch."""
    return kd_weight_for_epoch(
        base_weight,
        epoch_number,
        total_epochs,
        warmup_epochs=warmup_epochs,
        decay_start_epoch=decay_start_epoch,
        final_weight=final_weight,
    )


def sequence_kd_weight_for_epoch(base_weight, epoch_number, total_epochs,
                                 warmup_epochs=0, decay_start_epoch=0,
                                 final_weight=None):
    """Return the independent N-best sequence-KD weight for an epoch."""
    return kd_weight_for_epoch(
        base_weight,
        epoch_number,
        total_epochs,
        warmup_epochs=warmup_epochs,
        decay_start_epoch=decay_start_epoch,
        final_weight=final_weight,
    )


def encoder_auxiliary_head_required(aux_ctc_encoder_weight, self_kd_weight):
    """Whether training needs the encoder classifier sidecar."""
    return (
        float(aux_ctc_encoder_weight) > 0
        or float(self_kd_weight) > 0
    )


def auxiliary_ctc_scale_for_epoch(
    epoch_number,
    total_epochs,
    decay_start_epoch=0,
    final_scale=1.0,
    decay_end_epoch=0,
):
    """Return the shared multiplier for both auxiliary CTC levels."""
    epoch_number = int(epoch_number)
    total_epochs = int(total_epochs)
    decay_start_epoch = int(decay_start_epoch)
    decay_end_epoch = int(decay_end_epoch)
    final_scale = float(final_scale)
    if total_epochs <= 0:
        raise ValueError("total_epochs must be positive")
    if not 1 <= epoch_number <= total_epochs:
        raise ValueError("epoch_number must be within [1, total_epochs]")
    if not 0 <= decay_start_epoch < total_epochs:
        raise ValueError(
            "aux_ctc_decay_start_epoch must be within [0, total_epochs)"
        )
    if decay_end_epoch == 0:
        decay_end_epoch = total_epochs
    if not 1 <= decay_end_epoch <= total_epochs:
        raise ValueError(
            "aux_ctc_decay_end_epoch must be within [1, total_epochs]"
        )
    if decay_start_epoch and decay_end_epoch <= decay_start_epoch:
        raise ValueError(
            "aux_ctc_decay_end_epoch must be after "
            "aux_ctc_decay_start_epoch"
        )
    if not 0 <= final_scale <= 1:
        raise ValueError("aux_ctc_final_scale must be within [0, 1]")
    if decay_start_epoch == 0 or epoch_number <= decay_start_epoch:
        return 1.0
    if epoch_number >= decay_end_epoch:
        return final_scale
    progress = (epoch_number - decay_start_epoch) / (
        decay_end_epoch - decay_start_epoch
    )
    return 1.0 + (final_scale - 1.0) * progress


def should_run_dev_evaluation(epoch_number, total_epochs, interval):
    """Return whether a one-based epoch should run periodic dev evaluation."""
    epoch_number = int(epoch_number)
    total_epochs = int(total_epochs)
    interval = int(interval)
    if interval <= 0:
        return False
    return epoch_number % interval == 0 or epoch_number == total_epochs


def select_primary_dev_metrics(evaluation_result):
    """Use CTC for selection while retaining optional C2ST diagnostics."""
    if "ctc" in evaluation_result:
        return evaluation_result["ctc"], evaluation_result.get("c2st")
    return evaluation_result, None


def gradient_accumulation_window_size(batch_index, total_batches, steps):
    """Return the actual microbatch count in the current accumulation window."""
    batch_index = int(batch_index)
    total_batches = int(total_batches)
    steps = int(steps)
    if steps <= 0:
        raise ValueError("gradient accumulation steps must be positive")
    if total_batches <= 0:
        raise ValueError("total_batches must be positive")
    if batch_index < 0 or batch_index >= total_batches:
        raise ValueError("batch_index must identify a batch in the epoch")
    window_start = (batch_index // steps) * steps
    return min(steps, total_batches - window_start)


def update_best_ctc_loss(current_ctc_loss, best_ctc_loss):
    """Update the stationary fallback-checkpoint metric."""
    current_ctc_loss = float(current_ctc_loss)
    best_ctc_loss = float(best_ctc_loss)
    if current_ctc_loss < best_ctc_loss:
        return current_ctc_loss, True
    return best_ctc_loss, False


def best_ctc_loss_from_checkpoint(checkpoint):
    """Migrate the best CTC selection metric from checkpoint version 3 or older."""
    if checkpoint.get('best_ctc_loss') is not None:
        return float(checkpoint['best_ctc_loss'])
    if checkpoint.get('ctc_loss') is not None:
        return float(checkpoint['ctc_loss'])
    return float('inf')


def update_best_dev_checkpoint(
    model,
    metrics,
    best_wer,
    work_dir,
    epoch_number,
    c2st_module=None,
):
    """Persist a model and its paired C2ST state on a strict WER improvement."""
    current_wer = float(metrics['wer'])
    if current_wer >= float(best_wer):
        return float(best_wer), False

    work_dir = Path(work_dir)
    torch.save(model.state_dict(), work_dir / 'best_model_by_dev_wer.pt')
    if c2st_module is not None:
        torch.save(
            c2st_module.state_dict(),
            work_dir / 'best_c2st_by_dev_wer.pt',
        )
    metadata = {
        'epoch': int(epoch_number),
        'wer': current_wer,
        'bleu_4': float(metrics['bleu_4']),
        'rouge_l': float(metrics['rouge_l']),
    }
    atomic_write_json(work_dir / 'best_dev_metrics.json', metadata)
    return current_wer, True


def _is_holistic77_new_parameter(name):
    """Return whether a parameter belongs to a newly initialized 77-joint branch."""
    return (
        '.body_net.' in name
        or '.face_net.' in name
        or name.endswith('.fusion_weights')
        or name.endswith('.residual_gates')
        or name.startswith('mphf_lite.')
    )


def set_holistic77_transferred_trainable(model, trainable):
    """Freeze/unfreeze D3-transferred hand, temporal, and CTC parameters."""
    trainable = bool(trainable)
    for name, parameter in model.named_parameters():
        if not _is_holistic77_new_parameter(name):
            parameter.requires_grad_(trainable)
    return model


def enforce_holistic77_transfer_freeze(model):
    """Keep frozen transferred modules in eval mode so BN statistics stay fixed."""
    transferred_module_names = {
        'encoder.joint_net.hand_net',
        'encoder.bone_net.hand_net',
        'encoder.motion_net.hand_net',
        'temporal_adapter',
        'ctc_head',
    }
    for name, module in model.named_modules():
        if name in transferred_module_names:
            module.eval()
    return model


def build_optimizer(model, auxiliary_parameters=(), optimizer_name='adam',
                    lr=1e-4, encoder_lr_scale=1.0, weight_decay=0.0,
                    holistic77_split_lr=False, transferred_lr_scale=0.05):
    """Build deduplicated encoder/task parameter groups for fine-tuning."""
    optimizer_name = str(optimizer_name).lower()
    if optimizer_name not in {'adam', 'adamw'}:
        raise ValueError("optimizer_name must be 'adam' or 'adamw'")
    if float(lr) <= 0:
        raise ValueError('lr must be positive')
    if not 0 < float(encoder_lr_scale) <= 1:
        raise ValueError('encoder_lr_scale must be in (0, 1]')
    if not 0 < float(transferred_lr_scale) <= 1:
        raise ValueError('transferred_lr_scale must be in (0, 1]')
    if float(weight_decay) < 0:
        raise ValueError('weight_decay must be non-negative')

    encoder_ids = {
        id(parameter)
        for parameter in model.encoder.parameters()
        if parameter.requires_grad
    }
    encoder_parameters = []
    task_parameters = []
    all_parameters = []
    seen = set()

    def add_parameter(parameter, target):
        if not parameter.requires_grad or id(parameter) in seen:
            return
        seen.add(id(parameter))
        target.append(parameter)
        all_parameters.append(parameter)

    groups = []
    if holistic77_split_lr:
        transferred_parameters = []
        new_parameters = []
        for name, parameter in model.named_parameters():
            add_parameter(
                parameter,
                new_parameters
                if _is_holistic77_new_parameter(name)
                else transferred_parameters,
            )
        for parameter in auxiliary_parameters:
            add_parameter(parameter, new_parameters)
        if transferred_parameters:
            groups.append({
                'params': transferred_parameters,
                'lr': float(lr) * float(transferred_lr_scale),
                'name': 'transferred',
            })
        if new_parameters:
            groups.append({
                'params': new_parameters,
                'lr': float(lr),
                'name': 'new',
            })
    else:
        for parameter in model.parameters():
            add_parameter(
                parameter,
                encoder_parameters if id(parameter) in encoder_ids else task_parameters,
            )
        for parameter in auxiliary_parameters:
            add_parameter(parameter, task_parameters)
        if encoder_parameters:
            groups.append({
                'params': encoder_parameters,
                'lr': float(lr) * float(encoder_lr_scale),
                'name': 'encoder',
            })
        if task_parameters:
            groups.append({
                'params': task_parameters,
                'lr': float(lr),
                'name': 'task',
            })
    optimizer_class = optim.AdamW if optimizer_name == 'adamw' else optim.Adam
    optimizer = optimizer_class(groups, lr=float(lr), weight_decay=float(weight_decay))
    return optimizer, all_parameters


class DevWEREarlyStopping:
    """Stop after a configured number of dev checks without useful progress."""

    def __init__(self, patience=0, min_delta=0.0, start_epoch=1):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.start_epoch = int(start_epoch)
        if self.patience < 0:
            raise ValueError('patience must be non-negative')
        if self.min_delta < 0:
            raise ValueError('min_delta must be non-negative')
        if self.start_epoch < 1:
            raise ValueError('start_epoch must be positive')
        self.best_wer = float('inf')
        self.bad_evaluations = 0

    @property
    def enabled(self):
        return self.patience > 0

    def step(self, wer, epoch_number=None):
        wer = float(wer)
        if wer < self.best_wer - self.min_delta:
            self.best_wer = wer
            self.bad_evaluations = 0
            return False
        if epoch_number is not None and int(epoch_number) < self.start_epoch:
            self.bad_evaluations = 0
            return False
        self.bad_evaluations += 1
        return self.enabled and self.bad_evaluations >= self.patience

    def state_dict(self):
        return {
            'patience': self.patience,
            'min_delta': self.min_delta,
            'start_epoch': self.start_epoch,
            'best_wer': self.best_wer,
            'bad_evaluations': self.bad_evaluations,
        }

    def load_state_dict(self, state_dict):
        if int(state_dict['patience']) != self.patience:
            raise ValueError(
                "Resume early-stopping patience does not match the checkpoint"
            )
        if float(state_dict['min_delta']) != self.min_delta:
            raise ValueError(
                "Resume early-stopping min_delta does not match the checkpoint"
            )
        if (
            'start_epoch' in state_dict
            and int(state_dict['start_epoch']) != self.start_epoch
        ):
            raise ValueError(
                "Resume early-stopping start_epoch does not match the checkpoint"
            )
        self.best_wer = float(state_dict['best_wer'])
        self.bad_evaluations = int(state_dict['bad_evaluations'])


def gradient_alignment_metrics(loss_a, loss_b, parameters, loss_b_scale=1.0):
    """Measure gradient alignment, scaling the second norm in FP32.

    The second loss is differentiated before applying its training weight. This
    avoids unscaled FP16 gradients underflowing during diagnostics; the reported
    norm is then multiplied by the weight in Python/FP32.
    """
    loss_b_scale = float(loss_b_scale)
    if loss_b_scale < 0:
        raise ValueError("loss_b_scale must be non-negative")
    parameters = tuple(parameter for parameter in parameters if parameter.requires_grad)
    if not parameters:
        return None

    gradients_a = torch.autograd.grad(
        loss_a,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )
    gradients_b = torch.autograd.grad(
        loss_b,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )

    dot = loss_a.new_zeros((), dtype=torch.float32)
    norm_a_sq = loss_a.new_zeros((), dtype=torch.float32)
    norm_b_sq = loss_a.new_zeros((), dtype=torch.float32)
    has_shared_gradient = False
    for gradient_a, gradient_b in zip(gradients_a, gradients_b):
        if gradient_a is None or gradient_b is None:
            continue
        gradient_a = gradient_a.detach().float()
        gradient_b = gradient_b.detach().float()
        dot = dot + (gradient_a * gradient_b).sum()
        norm_a_sq = norm_a_sq + gradient_a.square().sum()
        norm_b_sq = norm_b_sq + gradient_b.square().sum()
        has_shared_gradient = True

    if not has_shared_gradient or norm_a_sq.item() == 0 or norm_b_sq.item() == 0:
        return None
    norm_a = norm_a_sq.sqrt()
    norm_b = norm_b_sq.sqrt()
    weighted_feature_norm = norm_b.item() * loss_b_scale
    return {
        'ctc_norm': norm_a.item(),
        'feature_norm': weighted_feature_norm,
        'weighted_feature_to_ctc_ratio': (
            weighted_feature_norm / norm_a.item()
        ),
        'cosine': (dot / (norm_a * norm_b)).clamp(-1.0, 1.0).item(),
    }


def validate_ctc_primary_pcgrad_configuration(
    *,
    gradient_surgery,
    kd_weight,
    auxiliary_weights,
):
    """Fail closed when CTC-primary PCGrad would silently drop other losses."""
    if gradient_surgery == 'none':
        return
    if gradient_surgery != 'ctc_primary_pcgrad':
        raise ValueError(f"Unsupported KD gradient surgery: {gradient_surgery}")
    if float(kd_weight) <= 0:
        raise ValueError(
            'ctc_primary_pcgrad requires a positive logits KD weight'
        )
    active_auxiliary = [
        str(name)
        for name, weight in auxiliary_weights.items()
        if float(weight) > 0
    ]
    if active_auxiliary:
        raise ValueError(
            'ctc_primary_pcgrad currently isolates CTC versus logits KD; '
            'disable other auxiliary objectives: '
            + ', '.join(sorted(active_auxiliary))
        )


def ctc_primary_pcgrad_backward(
    ctc_loss,
    kd_loss,
    parameters,
    *,
    kd_weight,
    accumulation_divisor=1.0,
    gradient_scale=None,
    scaler=None,
):
    """Accumulate CTC-primary asymmetric PCGrad gradients.

    CTC is the protected objective.  When the weighted KD gradient conflicts
    with it, only KD's component parallel to the negative CTC direction is
    removed.  Existing ``parameter.grad`` values are preserved so this helper
    is compatible with gradient accumulation.  ``gradient_scale`` makes the
    manually accumulated gradients compatible with ``GradScaler.step``.
    """
    kd_weight = float(kd_weight)
    accumulation_divisor = float(accumulation_divisor)
    if scaler is not None and gradient_scale is not None:
        raise ValueError("provide scaler or gradient_scale, not both")
    if scaler is not None:
        # GradScaler initializes its internal scale lazily in scale().  PCGrad
        # writes gradients manually, so initialize that state explicitly before
        # the caller invokes unscale_/step/update.
        scaler.scale(ctc_loss)
        gradient_scale = scaler.get_scale()
    gradient_scale = 1.0 if gradient_scale is None else float(gradient_scale)
    if kd_weight <= 0:
        raise ValueError("kd_weight must be positive for CTC-primary PCGrad")
    if accumulation_divisor <= 0:
        raise ValueError("accumulation_divisor must be positive")
    if gradient_scale <= 0:
        raise ValueError("gradient_scale must be positive")

    parameters = tuple(
        parameter for parameter in parameters if parameter.requires_grad
    )
    if not parameters:
        raise ValueError("CTC-primary PCGrad requires trainable parameters")

    ctc_gradients = torch.autograd.grad(
        ctc_loss / accumulation_divisor,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )
    kd_gradients = torch.autograd.grad(
        kd_weight * kd_loss / accumulation_divisor,
        parameters,
        retain_graph=False,
        allow_unused=True,
    )

    dot = ctc_loss.new_zeros((), dtype=torch.float32)
    ctc_norm_sq = ctc_loss.new_zeros((), dtype=torch.float32)
    kd_norm_sq = ctc_loss.new_zeros((), dtype=torch.float32)
    for ctc_gradient, kd_gradient in zip(ctc_gradients, kd_gradients):
        if ctc_gradient is not None:
            ctc_norm_sq = ctc_norm_sq + ctc_gradient.detach().float().square().sum()
        if kd_gradient is not None:
            kd_norm_sq = kd_norm_sq + kd_gradient.detach().float().square().sum()
        if ctc_gradient is not None and kd_gradient is not None:
            dot = dot + (
                ctc_gradient.detach().float() * kd_gradient.detach().float()
            ).sum()

    has_ctc = ctc_norm_sq.item() > 0
    has_kd = kd_norm_sq.item() > 0
    conflict = bool(has_ctc and has_kd and dot.item() < 0)
    projection_coefficient = (
        dot / ctc_norm_sq
        if conflict
        else ctc_loss.new_zeros((), dtype=torch.float32)
    )

    projected_dot = ctc_loss.new_zeros((), dtype=torch.float32)
    projected_kd_norm_sq = ctc_loss.new_zeros((), dtype=torch.float32)
    for parameter, ctc_gradient, kd_gradient in zip(
        parameters,
        ctc_gradients,
        kd_gradients,
    ):
        combined_gradient = None
        projected_kd_gradient = kd_gradient
        if conflict and ctc_gradient is not None and kd_gradient is not None:
            projected_kd_gradient = (
                kd_gradient
                - projection_coefficient.to(
                    device=ctc_gradient.device,
                    dtype=ctc_gradient.dtype,
                ) * ctc_gradient
            )
        if ctc_gradient is not None:
            combined_gradient = ctc_gradient
        if projected_kd_gradient is not None:
            combined_gradient = (
                projected_kd_gradient
                if combined_gradient is None
                else combined_gradient + projected_kd_gradient
            )
            projected_kd_float = projected_kd_gradient.detach().float()
            projected_kd_norm_sq = (
                projected_kd_norm_sq + projected_kd_float.square().sum()
            )
            if ctc_gradient is not None:
                projected_dot = projected_dot + (
                    ctc_gradient.detach().float() * projected_kd_float
                ).sum()
        if combined_gradient is None:
            continue
        scaled_gradient = combined_gradient.detach() * gradient_scale
        if parameter.grad is None:
            parameter.grad = scaled_gradient.clone()
        else:
            parameter.grad.add_(scaled_gradient)

    ctc_norm = ctc_norm_sq.sqrt()
    kd_norm = kd_norm_sq.sqrt()
    projected_kd_norm = projected_kd_norm_sq.sqrt()
    cosine_before = (
        (dot / (ctc_norm * kd_norm)).clamp(-1.0, 1.0).item()
        if has_ctc and has_kd
        else 0.0
    )
    cosine_after = (
        (projected_dot / (ctc_norm * projected_kd_norm))
        .clamp(-1.0, 1.0)
        .item()
        if has_ctc and projected_kd_norm_sq.item() > 0
        else 0.0
    )
    return {
        'conflict': conflict,
        'ctc_norm': ctc_norm.item(),
        'feature_norm': kd_norm.item(),
        'weighted_feature_to_ctc_ratio': (
            kd_norm.item() / ctc_norm.item() if has_ctc else 0.0
        ),
        'cosine': cosine_before,
        'cosine_before': cosine_before,
        'cosine_after': cosine_after,
        'projected_kd_norm': projected_kd_norm.item(),
    }



def load_pretrained_weights(model, weights_path):
    """
    加载 WLASL2000 孤立词 SOTA 预训练权重。
    实现权重名称映射，加上 "encoder." 前缀，并丢弃 fcn 分类头。
    """
    print(f"==================================================")
    print(f"开始加载预训练权重: {weights_path}")
    print(f"==================================================")
    
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"未找到预训练权重文件: {weights_path}")
        
    checkpoint = torch.load(weights_path, map_location='cpu')
    model_state = model.state_dict()
    
    new_state_dict = {}
    ignored_keys = []
    mapped_count = 0
    
    for k, v in checkpoint.items():
        if "." in k:
            stream_name, suffix = k.split(".", 1)
            hand_key = f"encoder.{stream_name}.hand_net.{suffix}"
            if (
                stream_name in {"joint_net", "bone_net", "motion_net"}
                and hand_key in model_state
                and model_state[hand_key].shape == v.shape
            ):
                new_state_dict[hand_key] = v
                mapped_count += 1
                continue
        # 丢弃 classification fcn 分类头
        if "fcn" in k or k == "fusion_weights":
            ignored_keys.append(k)
            continue
            
        # 映射名称：添加 "encoder." 前缀
        new_k = "encoder." + k
        
        if new_k in model_state:
            # 校验 shape 是否匹配
            if model_state[new_k].shape == v.shape:
                new_state_dict[new_k] = v
                mapped_count += 1
            else:
                print(f"维度不匹配: {new_k} | 目标模型形状 {model_state[new_k].shape} | 权重文件形状 {v.shape}")
        else:
            print(f"键名在目标模型中不存在: {new_k}")
            
    print(f"成功映射权重键值对数量: {mapped_count} 个")
    print(f"已过滤 (包含 'fcn' 的分类头) 的键值对数量: {len(ignored_keys)} 个")
    
    # 允许不完全加载，因为 TemporalAdapter 和 CTCHead 不在 WLASL2000 backbone 中
    missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
    print(f"非严格加载报告:")
    print(f"  - 缺失参数 (未加载) 数量: {len(missing_keys)} (大部分属于 temporal_adapter 和 ctc_head，此为预期表现)")
    if unexpected_keys:
        print(f"  - 冗余参数 数量: {len(unexpected_keys)}")
        
    print(f"==================================================\n")
    return model


def load_model_checkpoint(
    model,
    checkpoint_path,
    allowed_missing_prefixes=(),
):
    """Strictly load a complete CSLT model for second-stage fine-tuning."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint = load_weights_only_checkpoint(checkpoint_path)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError(
            f"Complete model checkpoint has no state_dict: {checkpoint_path}"
        )

    allowed_missing_prefixes = tuple(allowed_missing_prefixes)
    incompatible = model.load_state_dict(state_dict, strict=False)
    disallowed_missing = [
        key
        for key in incompatible.missing_keys
        if not any(key.startswith(prefix) for prefix in allowed_missing_prefixes)
    ]
    if disallowed_missing or incompatible.unexpected_keys:
        details = []
        if disallowed_missing:
            details.append(f"missing keys: {disallowed_missing}")
        if incompatible.unexpected_keys:
            details.append(
                f"unexpected keys: {list(incompatible.unexpected_keys)}"
            )
        raise RuntimeError(
            "Complete model checkpoint is incompatible; " + "; ".join(details)
        )
    print(
        "Loaded complete model checkpoint "
        f"({len(state_dict)} tensors): {checkpoint_path}"
    )
    if incompatible.missing_keys:
        print(
            "Initialized new model tensors not present in the checkpoint: "
            + ", ".join(incompatible.missing_keys)
        )
    return model


def load_hand42_checkpoint_into_holistic77(model, checkpoint_path):
    """Transfer a complete hand42 D3 model into the holistic77 hand path."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint = load_weights_only_checkpoint(checkpoint_path)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError(f'hand42 checkpoint has no state_dict: {checkpoint_path}')

    target_state = model.state_dict()
    mapped_state = {}
    stream_counts = {
        'joint_net': 0,
        'bone_net': 0,
        'motion_net': 0,
    }
    task_counts = {'temporal_adapter': 0, 'ctc_head': 0}
    shape_mismatches = []
    for source_key, value in state_dict.items():
        source_key = source_key.removeprefix('module.')
        target_key = None
        for stream_name in stream_counts:
            prefix = f'encoder.{stream_name}.'
            if source_key.startswith(prefix):
                suffix = source_key[len(prefix):]
                target_key = f'{prefix}hand_net.{suffix}'
                break
        if target_key is None and source_key.startswith(
            ('temporal_adapter.', 'ctc_head.')
        ):
            target_key = source_key
        if target_key is None or target_key not in target_state:
            continue
        if target_state[target_key].shape != value.shape:
            shape_mismatches.append((source_key, target_key))
            continue
        mapped_state[target_key] = value
        if source_key.startswith('encoder.'):
            stream_counts[source_key.split('.')[1]] += 1
        else:
            task_counts[source_key.split('.')[0]] += 1

    missing_groups = [
        name
        for name, count in {**stream_counts, **task_counts}.items()
        if count == 0
    ]
    if missing_groups:
        raise ValueError(
            'hand42 checkpoint is incompatible with holistic77 transfer; '
            f'no compatible tensors for: {", ".join(missing_groups)}'
        )
    model.load_state_dict(mapped_state, strict=False)
    print(
        f'Loaded hand42 D3 transfer ({len(mapped_state)} tensors) into '
        f'holistic77 hand/temporal/CTC paths: {checkpoint_path}'
    )
    if shape_mismatches:
        print(f'Skipped {len(shape_mismatches)} shape-mismatched tensors.')
    print(
        'Transfer groups: '
        + ', '.join(
            f'{name}={count}'
            for name, count in {**stream_counts, **task_counts}.items()
        )
    )
    return model


RESUME_COMPATIBILITY_KEYS = (
    'seed',
    'skeleton_layout',
    'skeleton_dir',
    'hand42_skeleton_dir',
    'kd_weight',
    'kd_temperature',
    'kd_warmup_epochs',
    'kd_decay_start_epoch',
    'kd_final_weight',
    'kd_type',
    'kd_blank_mode',
    'kd_exclude_blank',
    'corrnet_frame_weight',
    'corrnet_path_weight',
    'corrnet_blank_weight',
    'corrnet_peak_weight',
    'corrnet_boundary_weight',
    'corrnet_min_teacher_confidence',
    'corrnet_min_target_similarity',
    'corrnet_confidence_weighted',
    'aux_ctc_weight',
    'aux_ctc_encoder_weight',
    'aux_ctc_adapter_weight',
    'aux_ctc_decay_start_epoch',
    'aux_ctc_decay_end_epoch',
    'aux_ctc_final_scale',
    'self_kd_weight',
    'self_kd_temperature',
    'self_kd_warmup_epochs',
    'self_kd_decay_start_epoch',
    'self_kd_final_weight',
    'sequence_kd_weight',
    'sequence_kd_warmup_epochs',
    'sequence_kd_decay_start_epoch',
    'sequence_kd_final_weight',
    'sequence_kd_min_teacher_advantage',
    'sequence_kd_cache_manifest_sha256',
    'hypersign_part_ctc_weight',
    'hypersign_uacd_weight',
    'hypersign_confidence_temperature',
    'hypersign_distill_temperature',
    'mphf_lite_enabled',
    'mphf_lite_bottleneck_dim',
    'mphf_lite_part_dropout',
    'c2st_type',
    'c2st_weight',
    'c2st_d_model',
    'c2st_nhead',
    'c2st_num_layers',
    'c2st_ff_dim',
    'c2st_dropout',
    'c2st_max_target_length',
    'c2st_language_num_layers',
    'c2st_consistency_weight',
    'c2st_sequence_calibration_weight',
    'c2st_calibration_objective',
    'c2st_calibration_beam_width',
    'c2st_calibration_token_top_k',
    'c2st_gloss_token_min_id',
    'c2st_language_model_checkpoint',
    'c2st_freeze_language_model',
    'feature_kd_weight',
    'feature_kd_loss',
    'feature_kd_warmup_epochs',
    'feature_kd_decay_start_epoch',
    'feature_kd_final_weight',
    'feature_kd_projector',
    'feature_kd_projector_hidden_dim',
    'feature_kd_adapter_hidden_dim',
    'feature_kd_sp_weight',
    'feature_kd_branch_temperature',
    'batch_size',
    'accumulation_steps',
    'optimizer',
    'lr',
    'weight_decay',
    'encoder_lr_scale',
    'holistic77_split_lr',
    'transferred_lr_scale',
    'freeze_transferred',
    'lr_scheduler',
    'lr_scheduler_factor',
    'lr_scheduler_patience',
    'min_lr',
    'early_stopping_patience',
    'early_stopping_min_delta',
    'early_stopping_start_epoch',
    'temporal_adapter_type',
    'temporal_adapter_dropout',
    'temporal_adapter_bottleneck_channels',
    'spatial_augment_probability',
    'spatial_augment_rotation_deg',
    'spatial_augment_scale_min',
    'spatial_augment_scale_max',
    'spatial_augment_translation',
    'teacher_cache_manifest_sha256',
    'fp16',
)


def _normalize_legacy_resume_metadata(checkpoint_metadata):
    normalized = dict(checkpoint_metadata or {})
    if (
        normalized.get('c2st_type') == 'full'
        and 'c2st_calibration_objective' not in normalized
    ):
        normalized['c2st_calibration_objective'] = (
            'legacy_blank_reward_v1'
        )
    recipe_values = normalized.get('distillation_recipe_values')
    recipe_kd_type = (
        recipe_values.get('kd_type')
        if isinstance(recipe_values, dict)
        else None
    )
    is_legacy_blank_aware = (
        normalized.get('kd_type') == 'sequence_soft_ctc'
        or recipe_kd_type == 'sequence_soft_ctc'
        or normalized.get('distillation_recipe') == 'sequence_soft_ctc_kd_v1'
    )
    if is_legacy_blank_aware:
        warnings.warn(
            "Normalized legacy KD metadata from sequence_soft_ctc to "
            "blank_aware_frame for resume compatibility.",
            RuntimeWarning,
        )
        normalized['kd_type'] = 'blank_aware_frame'
        normalized['kd_blank_mode'] = 'downweighted'
        normalized['kd_exclude_blank'] = False
    return normalized


def _validate_resume_metadata(checkpoint_metadata, current_metadata):
    checkpoint_metadata = _normalize_legacy_resume_metadata(
        checkpoint_metadata
    )
    current_metadata = current_metadata or {}
    mismatches = []
    for key in RESUME_COMPATIBILITY_KEYS:
        if key not in checkpoint_metadata or key not in current_metadata:
            continue
        if checkpoint_metadata[key] != current_metadata[key]:
            mismatches.append(
                f"{key}: checkpoint={checkpoint_metadata[key]!r}, "
                f"current={current_metadata[key]!r}"
            )
    if mismatches:
        raise ValueError(
            "Resume configuration is incompatible:\n- "
            + "\n- ".join(mismatches)
        )


def _restore_optional_module(checkpoint, key, module):
    state_dict = checkpoint.get(key)
    if module is None:
        if state_dict is not None:
            raise ValueError(
                f"Checkpoint contains {key}, but the current run has no "
                "matching module"
            )
        return
    if state_dict is None:
        if module.state_dict():
            raise ValueError(
                f"Checkpoint is missing required training state: {key}"
            )
        return
    module.load_state_dict(state_dict, strict=True)


def _restore_c2st_module(checkpoint, module):
    """Restore the generic C2ST sidecar while accepting legacy key names."""
    if 'c2st_module_state_dict' in checkpoint:
        state_dict = checkpoint.get('c2st_module_state_dict')
        compatibility_checkpoint = dict(checkpoint)
        compatibility_checkpoint['c2st_module_state_dict'] = state_dict
        _restore_optional_module(
            compatibility_checkpoint,
            'c2st_module_state_dict',
            module,
        )
        return
    _restore_optional_module(
        checkpoint,
        'c2st_decoder_state_dict',
        module,
    )


def restore_training_checkpoint(
    checkpoint_path,
    *,
    model,
    optimizer,
    scheduler,
    scaler,
    feature_kd_module,
    feature_projector,
    auxiliary_ctc_head,
    early_stopping,
    data_order_generator,
    current_run_metadata,
    auxiliary_ctc_heads=None,
    c2st_decoder=None,
):
    """Restore a full epoch/batch checkpoint and return the loop state."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint = load_weights_only_checkpoint(checkpoint_path)
    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"Resume checkpoint must be a training-state dictionary: "
            f"{checkpoint_path}"
        )
    for key in ('epoch', 'model_state_dict', 'optimizer_state_dict'):
        if key not in checkpoint:
            raise ValueError(
                f"Resume checkpoint is missing required training state: {key}"
            )

    _validate_resume_metadata(
        checkpoint.get('run_metadata'),
        current_run_metadata,
    )
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    _restore_optional_module(
        checkpoint,
        'feature_kd_module_state_dict',
        feature_kd_module,
    )
    _restore_optional_module(
        checkpoint,
        'feature_projector_state_dict',
        feature_projector,
    )
    _restore_optional_module(
        checkpoint,
        'auxiliary_ctc_head_state_dict',
        auxiliary_ctc_head,
    )
    _restore_optional_module(
        checkpoint,
        'auxiliary_ctc_heads_state_dict',
        auxiliary_ctc_heads,
    )
    _restore_c2st_module(checkpoint, c2st_decoder)
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    scheduler_state = checkpoint.get('scheduler_state_dict')
    if scheduler is None:
        if scheduler_state is not None:
            raise ValueError(
                "Checkpoint contains scheduler state, but the current run "
                "has no scheduler"
            )
    elif scheduler_state is None:
        raise ValueError(
            "Current run enables a scheduler, but the checkpoint has no "
            "scheduler state"
        )
    else:
        scheduler.load_state_dict(scheduler_state)

    scaler_state = checkpoint.get('scaler_state_dict')
    if scaler is not None and scaler_state is not None:
        scaler.load_state_dict(scaler_state)
    elif scaler is not None and scaler_state is None:
        warnings.warn(
            "Legacy checkpoint has no GradScaler state; resuming with a fresh "
            "scaler.",
            RuntimeWarning,
        )

    best_loss = float(checkpoint.get('best_loss', checkpoint.get('loss', float('inf'))))
    best_ctc_loss = best_ctc_loss_from_checkpoint(checkpoint)
    best_dev_wer = checkpoint.get('best_dev_wer')
    if best_dev_wer is None:
        best_metrics_path = checkpoint_path.parent / 'best_dev_metrics.json'
        if best_metrics_path.is_file():
            with best_metrics_path.open('r', encoding='utf-8') as file:
                best_dev_wer = json.load(file)['wer']
        elif checkpoint.get('dev_metrics') is not None:
            best_dev_wer = checkpoint['dev_metrics']['wer']
        else:
            best_dev_wer = float('inf')
    best_dev_wer = float(best_dev_wer)

    early_stopping_state = checkpoint.get('early_stopping_state_dict')
    if early_stopping_state is not None:
        early_stopping.load_state_dict(early_stopping_state)
    else:
        early_stopping.best_wer = best_dev_wer
        early_stopping.bad_evaluations = 0
        warnings.warn(
            "Legacy checkpoint has no early-stopping state; restored the best "
            "dev WER and reset the non-improvement counter.",
            RuntimeWarning,
        )

    random_state = checkpoint.get('random_state')
    if random_state is not None:
        restore_random_state(random_state, data_order_generator)
    else:
        generator_state = checkpoint.get('data_order_generator_state')
        if generator_state is not None:
            data_order_generator.set_state(generator_state.cpu())
        warnings.warn(
            "Legacy checkpoint has incomplete RNG state; resumed training is "
            "valid but cannot reproduce the uninterrupted batch sequence "
            "bit-for-bit.",
            RuntimeWarning,
        )

    loop_state = training_loop_state_from_checkpoint(checkpoint)
    start_epoch = loop_state['start_epoch']
    resume_batch_index = loop_state['resume_batch_index']
    if resume_batch_index:
        position = (
            f"epoch {start_epoch + 1}, next batch "
            f"{resume_batch_index + 1}"
        )
    else:
        position = f"epoch {start_epoch}"
    print(f"Resumed complete training state from {position}: {checkpoint_path}")
    return {
        **loop_state,
        'start_epoch': start_epoch,
        'best_loss': best_loss,
        'best_ctc_loss': best_ctc_loss,
        'best_dev_wer': best_dev_wer,
    }


def prepare_input(
    batch,
    device,
    skeleton_layout="hand42",
    *,
    load_teacher_features=True,
    load_teacher_logits=True,
):
    """
    处理输入数据，将 42 个关节点 (包含左右手各 21 个点)
    拆分为左右手两个 instance (M=2)，拼接成形状为 [B, C, T, 21, 2] 的张量。
    同时返回教师 logits 和教师序列长度用于知识蒸馏。
    """
    joints = batch["joints"]  # [B, C, T, 42, 1]
    bones = batch["bones"]    # [B, C, T, 42, 1]
    motion = batch["motion"]  # [B, C, T, 42, 1]

    # 左右手各 21 个点，并在最后一个维度 M 上进行 concat，从而得到 M=2 维
    expected_points = {"hand42": 42, "holistic77": 77}
    if skeleton_layout not in expected_points:
        raise ValueError(f"Unsupported skeleton layout: {skeleton_layout}")
    actual_points = joints.shape[-2]
    if actual_points != expected_points[skeleton_layout]:
        raise ValueError(
            f"{skeleton_layout} expects {expected_points[skeleton_layout]} "
            f"points, got {actual_points}"
        )
    if bones.shape != joints.shape or motion.shape != joints.shape:
        raise ValueError("joint, bone, and motion input shapes must match")

    if skeleton_layout == "hand42":
        joints_split = torch.cat(
            [joints[..., :21, :], joints[..., 21:, :]], dim=-1
        ).to(device)
        bones_split = torch.cat(
            [bones[..., :21, :], bones[..., 21:, :]], dim=-1
        ).to(device)
        motion_split = torch.cat(
            [motion[..., :21, :], motion[..., 21:, :]], dim=-1
        ).to(device)
    else:
        joints_split = joints.to(device)
        bones_split = bones.to(device)
        motion_split = motion.to(device)

    input_lengths = batch["input_lengths"].to(device)
    gloss_ids = batch["gloss_ids"].to(device)
    gloss_lengths = batch["gloss_lengths"].to(device)
    teacher_features = (
        batch["teacher_feats"].to(device) if load_teacher_features else None
    )
    teacher_logits = (
        batch["teacher_logits"].to(device) if load_teacher_logits else None
    )
    teacher_lengths = batch["teacher_lengths"].to(device)

    return (joints_split, bones_split, motion_split,
            input_lengths, gloss_ids, gloss_lengths,
            teacher_features, teacher_logits, teacher_lengths)


def compute_training_auxiliary_outputs(
    outputs,
    *,
    legacy_auxiliary_head=None,
    auxiliary_ctc_heads=None,
    c2st_decoder=None,
    c2st_type="lite",
    student_lengths=None,
    gloss_ids=None,
    gloss_lengths=None,
):
    """Build training-only head outputs without changing ``CSLTModel``."""
    auxiliary_logits = None
    if legacy_auxiliary_head is not None:
        auxiliary_logits = legacy_auxiliary_head(outputs["encoder_feat"])
    elif auxiliary_ctc_heads is not None:
        auxiliary_logits = {}
        if 'encoder' in auxiliary_ctc_heads:
            auxiliary_logits['encoder'] = auxiliary_ctc_heads['encoder'](
                outputs["encoder_feat"]
            )
        if 'adapter' in auxiliary_ctc_heads:
            auxiliary_logits['adapter'] = auxiliary_ctc_heads['adapter'](
                outputs["adapted_feat"]
            )
        part_head_names = {
            f'part_{part_name}' for part_name in HYPERSIGN_PART_NAMES
        }
        enabled_part_heads = part_head_names.intersection(auxiliary_ctc_heads)
        if enabled_part_heads:
            if 'part_features' not in outputs:
                raise ValueError(
                    'HyperSign part heads require holistic77 part_features'
                )
            for part_name in HYPERSIGN_PART_NAMES:
                head_name = f'part_{part_name}'
                if head_name in auxiliary_ctc_heads:
                    auxiliary_logits[head_name] = auxiliary_ctc_heads[
                        head_name
                    ](outputs['part_features'][part_name])

    c2st_loss = None
    if c2st_decoder is not None:
        if student_lengths is None or gloss_ids is None or gloss_lengths is None:
            raise ValueError(
                "C2ST requires student_lengths, gloss_ids, and "
                "gloss_lengths"
            )
        if c2st_type == "full":
            c2st_result = c2st_decoder(
                local_features=outputs["encoder_feat"],
                global_features=outputs["adapted_feat"],
                visual_lengths=student_lengths,
                targets=gloss_ids,
                target_lengths=gloss_lengths,
            )
            c2st_loss = c2st_result["loss"]
        elif c2st_type == "lite":
            c2st_logits = c2st_decoder(
                visual_features=outputs["adapted_feat"],
                visual_lengths=student_lengths,
                gloss_ids=gloss_ids,
                gloss_lengths=gloss_lengths,
            )
            c2st_loss = masked_sequence_cross_entropy(
                c2st_logits,
                gloss_ids,
                gloss_lengths,
            )
        else:
            raise ValueError(
                f"Unsupported c2st_type {c2st_type!r}; expected lite or full"
            )
    return auxiliary_logits, c2st_loss


def validate_hypersign_training_options(
    *,
    skeleton_layout,
    part_ctc_weight,
    uacd_weight,
    confidence_temperature,
    distillation_temperature,
):
    """Validate the lightweight HyperSign-inspired training configuration."""
    if part_ctc_weight < 0:
        raise ValueError('--hypersign_part_ctc_weight must be non-negative')
    if uacd_weight < 0:
        raise ValueError('--hypersign_uacd_weight must be non-negative')
    if confidence_temperature <= 0:
        raise ValueError(
            '--hypersign_confidence_temperature must be positive'
        )
    if distillation_temperature <= 0:
        raise ValueError(
            '--hypersign_distill_temperature must be positive'
        )
    if (part_ctc_weight > 0 or uacd_weight > 0) and skeleton_layout != 'holistic77':
        raise ValueError(
            'HyperSign part training requires --skeleton_layout holistic77'
        )


def validate_mphf_lite_options(
    *,
    enabled,
    skeleton_layout,
    bottleneck_dim,
    part_dropout,
):
    """Validate the lightweight fixed part-hypergraph configuration."""
    if int(bottleneck_dim) <= 0:
        raise ValueError('--mphf_lite_bottleneck must be positive')
    if not 0 <= float(part_dropout) < 1:
        raise ValueError('--mphf_lite_part_dropout must be in [0, 1)')
    if enabled and skeleton_layout != 'holistic77':
        raise ValueError('MPHF-Lite requires --skeleton_layout holistic77')


def add_hypersign_collaborative_loss(
    loss_dict,
    *,
    fused_logits,
    auxiliary_logits,
    valid_lengths,
    weight,
    confidence_temperature,
    distillation_temperature,
):
    """Add fused/part collaborative distillation to a loss dictionary."""
    if weight <= 0:
        return None
    if not isinstance(auxiliary_logits, dict):
        raise ValueError('HyperSign UACD requires named part logits')
    logits_by_head = {'fused': fused_logits}
    for part_name in HYPERSIGN_PART_NAMES:
        head_name = f'part_{part_name}'
        if head_name not in auxiliary_logits:
            raise ValueError(f'HyperSign UACD is missing {head_name!r}')
        logits_by_head[part_name] = auxiliary_logits[head_name]
    result = compute_uncertainty_aware_collaborative_distillation(
        logits_by_head,
        valid_lengths=valid_lengths,
        confidence_temperature=confidence_temperature,
        distillation_temperature=distillation_temperature,
    )
    loss_dict['hypersign_uacd'] = result['loss']
    loss_dict['total'] = loss_dict['total'] + float(weight) * result['loss']
    return result


def auxiliary_logits_to_float(auxiliary_logits):
    if isinstance(auxiliary_logits, dict):
        return {
            name: logits.float()
            for name, logits in auxiliary_logits.items()
        }
    if auxiliary_logits is not None:
        return auxiliary_logits.float()
    return None


def main():
    # Windows 编码修复，防止在 GBK 控制台打印 UTF-8 时报错，并开启行缓冲确保实时输出
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', line_buffering=True)

    parser = argparse.ArgumentParser(description="CSLT Temporal fine-tuning script with CTC Loss")
    parser.add_argument(
        '--distillation_recipe',
        choices=('custom', *sorted(DISTILLATION_RECIPES)),
        default='custom',
        help=(
            'Named KD preset. A named recipe overrides its related CLI '
            'parameters; custom preserves explicit arguments (default: custom)'
        ),
    )


    
    # 数据相关参数
    parser.add_argument('--global_index_path', type=str, default='data/csl_daily/vocabularies/global_index.json',
                        help='Data global index path')
    parser.add_argument(
        '--skeleton_layout',
        choices=('hand42', 'holistic77'),
        default='hand42',
        help='Student skeleton layout (default: hand42)',
    )
    parser.add_argument(
        '--skeleton_dir',
        type=str,
        default=None,
        help='Optional skeleton directory overriding paths in the global index',
    )
    parser.add_argument(
        '--hand42_skeleton_dir',
        type=str,
        default=None,
        help=(
            'For holistic77, overlay nodes 9:51 from matching hand42 '
            'skeleton files (all joint/bone/motion channels)'
        ),
    )
    parser.add_argument('--teacher_cache_root', type=str, default=None,
                        help='Validated CorrNet or CoSign cache root; required when KD is enabled')
    parser.add_argument(
        '--sequence_kd_cache_root',
        type=str,
        default=None,
        help='Completed confidence-filtered N-best cache root',
    )
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size for training (default: 4)')
    parser.add_argument('--spatial_augment_probability', type=float, default=0.0,
                        help='Probability of teacher-aligned skeleton spatial augmentation')
    parser.add_argument('--spatial_augment_rotation_deg', type=float, default=5.0,
                        help='Maximum absolute in-plane augmentation rotation')
    parser.add_argument('--spatial_augment_scale_min', type=float, default=0.9,
                        help='Minimum skeleton augmentation scale')
    parser.add_argument('--spatial_augment_scale_max', type=float, default=1.1,
                        help='Maximum skeleton augmentation scale')
    parser.add_argument('--spatial_augment_translation', type=float, default=0.02,
                        help='Maximum absolute normalized joint translation')
    
    # 优化与训练控制
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate (default: 1e-4)')
    parser.add_argument('--optimizer', choices=('adam', 'adamw'), default='adam',
                        help='Optimizer (default: adam; use adamw for regularized fine-tuning)')
    parser.add_argument('--weight_decay', type=float, default=0.0,
                        help='Optimizer weight decay (default: 0.0)')
    parser.add_argument('--encoder_lr_scale', type=float, default=1.0,
                        help='Encoder LR multiplier in (0, 1] (default: 1.0)')
    parser.add_argument(
        '--holistic77_split_lr',
        action='store_true',
        help='Use separate learning rates for transferred and new holistic77 parameters',
    )
    parser.add_argument(
        '--transferred_lr_scale',
        type=float,
        default=0.05,
        help='D3-transferred parameter LR multiplier in (0, 1] (default: 0.05)',
    )
    parser.add_argument(
        '--freeze_transferred',
        action='store_true',
        help='Freeze hand, temporal-adapter, and CTC parameters for phase-1 training',
    )
    parser.add_argument('--lr_scheduler', choices=('none', 'plateau'), default='none',
                        help='Learning-rate scheduler driven by periodic dev WER')
    parser.add_argument('--lr_scheduler_factor', type=float, default=0.5,
                        help='Plateau LR reduction factor (default: 0.5)')
    parser.add_argument('--lr_scheduler_patience', type=int, default=1,
                        help='Dev evaluations tolerated before reducing LR (default: 1)')
    parser.add_argument('--min_lr', type=float, default=1e-6,
                        help='Minimum LR for the plateau scheduler (default: 1e-6)')
    parser.add_argument('--early_stopping_patience', type=int, default=0,
                        help='Stop after N non-improving dev evaluations; 0 disables')
    parser.add_argument('--early_stopping_min_delta', type=float, default=0.0,
                        help='Minimum absolute dev-WER improvement for early stopping')
    parser.add_argument(
        '--early_stopping_start_epoch',
        type=int,
        default=1,
        help=(
            'First one-based epoch whose non-improving dev result consumes '
            'early-stopping patience (default: 1)'
        ),
    )
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of training epochs (default: 10)')
    parser.add_argument('--accumulation_steps', type=int, default=8,
                        help='Number of batches to accumulate gradients before optimizer step (default: 8)')
    parser.add_argument(
        '--batch_checkpoint_interval',
        type=int,
        default=0,
        help=(
            'Atomically update batch_latest.pt every N batches at an '
            'optimizer boundary; 0 disables (default: 0)'
        ),
    )
    parser.add_argument('--max_train_batches', type=int, default=None,
                        help='Optional per-epoch batch limit for smoke testing')
    parser.add_argument('--eval_interval', type=int, default=0,
                        help='Evaluate dev WER every N epochs; 0 disables (default: 0)')
    parser.add_argument('--eval_batch_size', type=int, default=8,
                        help='Batch size for periodic dev evaluation (default: 8)')
    parser.add_argument('--debug_overfit', action='store_true', default=False,
                        help='Debug overfitting mode: use 20 samples to train on a single batch for 50 epochs')
    parser.add_argument('--work_dir', type=str, default='work_dir/CSL',
                        help='Directory to save checkpoints and logs')
    parser.add_argument('--num_workers', type=int, default=2,
                        help='Number of workers for data loading (default: 2)')
    parser.add_argument('--fp16', action='store_true', default=False,
                        help='Enable mixed precision training (AMP) to speed up')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducible comparisons (default: 42)')
    initialization_group = parser.add_mutually_exclusive_group()
    initialization_group.add_argument(
        '--load_weights',
        type=str,
        default=None,
        help='Load WLASL encoder initialization weights',
    )
    initialization_group.add_argument(
        '--load_model_checkpoint',
        type=str,
        default=None,
        help='Strictly load a complete CSLT model for second-stage fine-tuning',
    )
    initialization_group.add_argument(
        '--load_hand42_model_checkpoint',
        type=str,
        default=None,
        help='Transfer a complete hand42 D3 checkpoint into a holistic77 model',
    )
    initialization_group.add_argument(
        '--resume_checkpoint',
        type=str,
        default=None,
        help=(
            'Resume model, training-only heads, optimizer, scheduler, scaler, '
            'RNG, and loop position from a full epoch or batch checkpoint'
        ),
    )
    parser.add_argument(
        '--temporal_adapter',
        choices=('legacy', 'residual_multiscale'),
        default='legacy',
        help='Temporal adapter architecture (default: legacy)',
    )
    parser.add_argument(
        '--temporal_adapter_dropout',
        type=float,
        default=0.1,
        help='Dropout inside residual multi-scale adapter blocks (default: 0.1)',
    )
    parser.add_argument(
        '--temporal_adapter_bottleneck',
        type=int,
        default=256,
        help='Residual adapter bottleneck channels (default: 256)',
    )

    # 蒸馏相关参数
    parser.add_argument('--kd_weight', type=float, default=0.0,
                        help='KD loss weight (default: 0.0, no distillation)')
    parser.add_argument('--kd_temperature', type=float, default=5.0,
                        help='KD temperature for softening (default: 5.0)')
    parser.add_argument('--kd_warmup_epochs', type=int, default=0,
                        help='Epochs used to ramp logits KD from zero to full weight')
    parser.add_argument('--kd_decay_start_epoch', type=int, default=0,
                        help='One-based epoch to begin linear logits-KD decay; 0 disables')
    parser.add_argument('--kd_final_weight', type=float, default=None,
                        help='Final logits-KD weight reached on the last epoch')
    parser.add_argument('--ce_weight', type=float, default=0.0,
                        help='Translation CE loss weight (default: 0.0, reserved for W4)')
    parser.add_argument('--kd_include_blank', action='store_true', default=False,
                        help='Compatibility option: include CorrNet blank in KD (default: excluded)')
    parser.add_argument('--kd_type', type=str, default='frame',
                        choices=['frame', 'native_frame', 'native_ctc_path_posterior', 'blank_aware_frame', 'ctc_path_posterior', 'corrnet_multilevel'],
                        help='KD loss type; native_ctc_path_posterior uses CoSign\'s student-native vocabulary with target-conditioned temporal alignment')
    parser.add_argument(
        '--kd_gradient_surgery',
        choices=('none', 'ctc_primary_pcgrad'),
        default='none',
        help=(
            'Gradient conflict handling for logits KD. ctc_primary_pcgrad '
            'keeps the CTC gradient intact and projects only conflicting KD '
            'components (default: none)'
        ),
    )
    parser.add_argument('--blank_filter_threshold', type=float, default=0.95,
                        help='Threshold above which blank-dominated frames are downweighted in blank_aware_frame KD')
    parser.add_argument('--corrnet_frame_weight', type=float, default=0.25,
                        help='Frame-posterior term inside corrnet_multilevel KD')
    parser.add_argument('--corrnet_path_weight', type=float, default=1.0,
                        help='Target-conditioned CTC path term inside corrnet_multilevel KD')
    parser.add_argument('--corrnet_blank_weight', type=float, default=0.25,
                        help='Blank/nonblank posterior term inside corrnet_multilevel KD')
    parser.add_argument('--corrnet_peak_weight', type=float, default=0.20,
                        help='Gloss temporal-peak term inside corrnet_multilevel KD')
    parser.add_argument('--corrnet_boundary_weight', type=float, default=0.10,
                        help='Posterior-change action-boundary term inside corrnet_multilevel KD')
    parser.add_argument(
        '--corrnet_min_teacher_confidence',
        type=float,
        default=0.0,
        help='Reject CorrNet multi-level KD samples below mean teacher top-1 confidence',
    )
    parser.add_argument(
        '--corrnet_min_target_similarity',
        type=float,
        default=0.0,
        help='Reject CorrNet multi-level KD samples whose greedy sequence disagrees with ground truth',
    )
    parser.add_argument(
        '--corrnet_confidence_weighted',
        action='store_true',
        default=False,
        help='Weight accepted CorrNet KD samples by confidence times target similarity',
    )
    parser.add_argument('--aux_ctc_weight', type=float, default=0.0,
                        help='Training-only CTC supervision weight on encoder_feat (default: 0.0)')
    parser.add_argument('--aux_ctc_encoder_weight', type=float, default=0.0,
                        help='First auxiliary CTC weight on encoder_feat')
    parser.add_argument('--aux_ctc_adapter_weight', type=float, default=0.0,
                        help='Second auxiliary CTC weight on adapted_feat')
    parser.add_argument('--aux_ctc_decay_start_epoch', type=int, default=0,
                        help='One-based epoch after which both new auxiliary CTC weights decay')
    parser.add_argument('--aux_ctc_decay_end_epoch', type=int, default=0,
                        help='Epoch where auxiliary CTC reaches final scale; 0 uses final epoch')
    parser.add_argument('--aux_ctc_final_scale', type=float, default=1.0,
                        help='Final multiplier for both new auxiliary CTC weights')
    parser.add_argument('--self_kd_weight', type=float, default=0.0,
                        help='Path-posterior self-KD weight from final CTC logits to the encoder head')
    parser.add_argument('--self_kd_temperature', type=float, default=1.0,
                        help='Intermediate CTC self-KD temperature (default: 1.0)')
    parser.add_argument('--self_kd_warmup_epochs', type=int, default=0,
                        help='Epochs used to ramp intermediate self-KD to full weight')
    parser.add_argument('--self_kd_decay_start_epoch', type=int, default=0,
                        help='One-based epoch to begin linear self-KD decay; 0 disables')
    parser.add_argument('--self_kd_final_weight', type=float, default=None,
                        help='Final intermediate self-KD weight reached on the last epoch')
    parser.add_argument('--sequence_kd_weight', type=float, default=0.0,
                        help='Confidence-filtered N-best sequence KD weight')
    parser.add_argument('--sequence_kd_warmup_epochs', type=int, default=0,
                        help='Epochs used to ramp N-best sequence KD to full weight')
    parser.add_argument('--sequence_kd_decay_start_epoch', type=int, default=0,
                        help='One-based epoch to begin N-best sequence-KD decay')
    parser.add_argument('--sequence_kd_final_weight', type=float, default=None,
                        help='Final N-best sequence-KD weight on the last epoch')
    parser.add_argument(
        '--sequence_kd_min_teacher_advantage',
        type=float,
        default=None,
        help=(
            'Require teacher target similarity minus current student greedy '
            'similarity to exceed this value; unset disables the gate'
        ),
    )
    parser.add_argument(
        '--hypersign_part_ctc_weight',
        type=float,
        default=0.0,
        help='Total weight of the mean body/left-hand/right-hand/face CTC loss',
    )
    parser.add_argument(
        '--hypersign_uacd_weight',
        type=float,
        default=0.0,
        help='Weight of HyperSign-style uncertainty-aware collaborative KD',
    )
    parser.add_argument(
        '--hypersign_confidence_temperature',
        type=float,
        default=1.0,
        help='Entropy-to-confidence softmax temperature (default: 1.0)',
    )
    parser.add_argument(
        '--hypersign_distill_temperature',
        type=float,
        default=2.0,
        help='Collaborative teacher/student softmax temperature (default: 2.0)',
    )
    parser.add_argument(
        '--mphf_lite',
        action='store_true',
        default=False,
        help='Enable fixed five-part MPHF-Lite residual fusion for holistic77',
    )
    parser.add_argument(
        '--mphf_lite_bottleneck',
        type=int,
        default=96,
        help='MPHF-Lite shared hypergraph width (default: 96)',
    )
    parser.add_argument(
        '--mphf_lite_part_dropout',
        type=float,
        default=0.1,
        help='Training-only MPHF-Lite part dropout (default: 0.1)',
    )
    parser.add_argument('--c2st_weight', type=float, default=0.0,
                        help='C2ST auxiliary objective weight')
    parser.add_argument('--c2st_type', choices=('lite', 'full'), default='lite',
                        help='C2ST implementation: legacy CE decoder or full conditional transducer')
    parser.add_argument('--c2st_d_model', type=int, default=256,
                        help='C2ST-lite decoder hidden dimension')
    parser.add_argument('--c2st_nhead', type=int, default=4,
                        help='C2ST-lite decoder attention heads')
    parser.add_argument('--c2st_num_layers', type=int, default=2,
                        help='C2ST-lite Transformer decoder layers')
    parser.add_argument('--c2st_ff_dim', type=int, default=1024,
                        help='C2ST-lite feed-forward hidden dimension')
    parser.add_argument('--c2st_dropout', type=float, default=0.1,
                        help='C2ST-lite decoder dropout')
    parser.add_argument('--c2st_max_target_length', type=int, default=64,
                        help='Maximum gloss target length for C2ST')
    parser.add_argument('--c2st_language_num_layers', type=int, default=2,
                        help='Causal gloss language-model GRU layers for full C2ST')
    parser.add_argument('--c2st_consistency_weight', type=float, default=1.0,
                        help='Chunk/video symmetric KL weight inside full C2ST')
    parser.add_argument('--c2st_sequence_calibration_weight', type=float, default=1.0,
                        help='Weight of edit-calibrated alternative sequence mass in [0,1]')
    parser.add_argument('--c2st_calibration_beam_width', type=int, default=4,
                        help='Training sequence-calibration beam width; 0 disables STC alternatives')
    parser.add_argument('--c2st_calibration_token_top_k', type=int, default=4,
                        help='Non-blank candidates per state for sequence calibration')
    parser.add_argument('--c2st_gloss_token_min_id', type=int, default=4,
                        help='First student vocabulary id that is a decodable gloss')
    parser.add_argument('--c2st_language_model_checkpoint', type=str, default=None,
                        help='Optional separately pretrained causal gloss-LM state dict')
    parser.add_argument('--c2st_freeze_language_model', action='store_true', default=False,
                        help='Freeze the loaded gloss LM while training its cross-modal adapter')
    parser.add_argument('--feature_kd_weight', type=float, default=0.0,
                        help='Temporal feature KD loss weight (default: 0.0, disabled)')
    parser.add_argument(
        '--feature_kd_loss',
        choices=(
            'cosine',
            'wlasl_hint',
            'multi_branch_cosine',
            'multi_branch_mda',
            'multi_branch_quality_mda',
        ),
        default='cosine',
        help=(
            'Feature KD objective: temporal cosine, WLASL-style global hint, '
            'independent joint/bone/motion losses, shallow MDA fusion, or '
            'quality-weighted shallow MDA fusion'
        ),
    )
    parser.add_argument(
        '--feature_kd_branch_temperature',
        type=float,
        default=0.2,
        help='Detached branch-quality softmax temperature (default: 0.2)',
    )
    parser.add_argument('--feature_kd_warmup_epochs', type=int, default=1,
                        help='Epochs used to ramp feature KD from zero to full weight (default: 1)')
    parser.add_argument(
        '--feature_kd_decay_start_epoch',
        type=int,
        default=0,
        help='One-based epoch to begin linear feature-KD decay; 0 disables',
    )
    parser.add_argument(
        '--feature_kd_final_weight',
        type=float,
        default=None,
        help='Final feature-KD weight reached on the last epoch',
    )
    parser.add_argument('--feature_kd_projector', choices=('mlp', 'direct'), default='mlp',
                        help='Feature alignment head: mlp is recommended; direct reproduces legacy behavior')
    parser.add_argument('--feature_kd_projector_hidden_dim', type=int, default=512,
                        help='Hidden dimension of the training-only Feature KD projector (default: 512)')
    parser.add_argument('--feature_kd_adapter_hidden_dim', type=int, default=1536,
                        help='Hidden dimension of the WLASL hint adapter (default: 1536 = 2 x 768)')
    parser.add_argument('--feature_kd_sp_weight', type=float, default=5.0,
                        help='Similarity-preserving term inside WLASL hint loss (default: 5.0)')
    parser.add_argument(
        '--teacher_gloss_dict_path',
        type=str,
        default='src/teacher_model/CorrNet/preprocess/CSL-Daily/gloss_dict.npy',
        help='CorrNet gloss dictionary used to define teacher logit class ids',
    )
    parser.add_argument(
        '--student_gloss_vocab_path',
        type=str,
        default='data/csl_daily/vocabularies/gloss_vocab.json',
        help='Student CSL-Daily vocabulary used to define CTC class ids',
    )
    
    args = parser.parse_args()
    applied_recipe = apply_distillation_recipe(args)
    set_random_seed(args.seed)
    if args.kd_weight < 0:
        raise ValueError('--kd_weight must be non-negative')
    if args.kd_gradient_surgery != 'none' and args.kd_weight <= 0:
        raise ValueError(
            '--kd_gradient_surgery requires a positive --kd_weight'
        )
    kd_weight_for_epoch(
        args.kd_weight,
        epoch_number=1,
        total_epochs=args.epochs,
        warmup_epochs=args.kd_warmup_epochs,
        decay_start_epoch=args.kd_decay_start_epoch,
        final_weight=args.kd_final_weight,
    )
    corrnet_component_weights = {
        'frame': args.corrnet_frame_weight,
        'path': args.corrnet_path_weight,
        'blank': args.corrnet_blank_weight,
        'peak': args.corrnet_peak_weight,
        'boundary': args.corrnet_boundary_weight,
    }
    if any(weight < 0 for weight in corrnet_component_weights.values()):
        raise ValueError('--corrnet_*_weight values must be non-negative')
    for name, value in {
        '--corrnet_min_teacher_confidence': args.corrnet_min_teacher_confidence,
        '--corrnet_min_target_similarity': args.corrnet_min_target_similarity,
    }.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError(f'{name} must be in [0, 1]')
    if (args.kd_type == 'corrnet_multilevel'
            and not any(weight > 0 for weight in corrnet_component_weights.values())):
        raise ValueError(
            'corrnet_multilevel requires at least one positive component weight'
        )
    if args.self_kd_weight < 0:
        raise ValueError('--self_kd_weight must be non-negative')
    if args.self_kd_temperature <= 0:
        raise ValueError('--self_kd_temperature must be positive')
    self_kd_weight_for_epoch(
        args.self_kd_weight,
        epoch_number=1,
        total_epochs=args.epochs,
        warmup_epochs=args.self_kd_warmup_epochs,
        decay_start_epoch=args.self_kd_decay_start_epoch,
        final_weight=args.self_kd_final_weight,
    )
    if args.sequence_kd_weight < 0:
        raise ValueError('--sequence_kd_weight must be non-negative')
    if (
        args.sequence_kd_min_teacher_advantage is not None
        and args.sequence_kd_min_teacher_advantage < 0
    ):
        raise ValueError(
            '--sequence_kd_min_teacher_advantage must be non-negative'
        )
    sequence_kd_weight_for_epoch(
        args.sequence_kd_weight,
        epoch_number=1,
        total_epochs=args.epochs,
        warmup_epochs=args.sequence_kd_warmup_epochs,
        decay_start_epoch=args.sequence_kd_decay_start_epoch,
        final_weight=args.sequence_kd_final_weight,
    )
    if args.aux_ctc_weight < 0:
        raise ValueError('--aux_ctc_weight must be non-negative')
    if args.aux_ctc_encoder_weight < 0:
        raise ValueError('--aux_ctc_encoder_weight must be non-negative')
    if args.aux_ctc_adapter_weight < 0:
        raise ValueError('--aux_ctc_adapter_weight must be non-negative')
    validate_hypersign_training_options(
        skeleton_layout=args.skeleton_layout,
        part_ctc_weight=args.hypersign_part_ctc_weight,
        uacd_weight=args.hypersign_uacd_weight,
        confidence_temperature=args.hypersign_confidence_temperature,
        distillation_temperature=args.hypersign_distill_temperature,
    )
    validate_mphf_lite_options(
        enabled=args.mphf_lite,
        skeleton_layout=args.skeleton_layout,
        bottleneck_dim=args.mphf_lite_bottleneck,
        part_dropout=args.mphf_lite_part_dropout,
    )
    if (args.aux_ctc_weight > 0
            and (args.aux_ctc_encoder_weight > 0
                 or args.aux_ctc_adapter_weight > 0)):
        raise ValueError(
            '--aux_ctc_weight cannot be combined with the two-level '
            'auxiliary CTC options'
        )
    auxiliary_ctc_scale_for_epoch(
        epoch_number=1,
        total_epochs=args.epochs,
        decay_start_epoch=args.aux_ctc_decay_start_epoch,
        decay_end_epoch=args.aux_ctc_decay_end_epoch,
        final_scale=args.aux_ctc_final_scale,
    )
    if args.c2st_weight < 0:
        raise ValueError('--c2st_weight must be non-negative')
    for name in (
        'c2st_d_model',
        'c2st_nhead',
        'c2st_num_layers',
        'c2st_ff_dim',
        'c2st_max_target_length',
        'c2st_language_num_layers',
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f'--{name} must be positive')
    if args.c2st_type == 'lite' and args.c2st_d_model % args.c2st_nhead != 0:
        raise ValueError('--c2st_d_model must be divisible by --c2st_nhead')
    if args.c2st_type == 'full' and args.c2st_d_model % 2 != 0:
        raise ValueError('--c2st_d_model must be even for full C2ST')
    validate_ctc_primary_pcgrad_configuration(
        gradient_surgery=args.kd_gradient_surgery,
        kd_weight=args.kd_weight,
        auxiliary_weights={
            'ce': args.ce_weight,
            'feature_kd': args.feature_kd_weight,
            'aux_ctc': args.aux_ctc_weight,
            'aux_ctc_encoder': args.aux_ctc_encoder_weight,
            'aux_ctc_adapter': args.aux_ctc_adapter_weight,
            'self_kd': args.self_kd_weight,
            'sequence_kd': args.sequence_kd_weight,
            'hypersign_part_ctc': args.hypersign_part_ctc_weight,
            'hypersign_uacd': args.hypersign_uacd_weight,
            'c2st': args.c2st_weight,
        },
    )
    if not 0 <= args.c2st_dropout < 1:
        raise ValueError('--c2st_dropout must be in [0, 1)')
    if args.c2st_consistency_weight < 0:
        raise ValueError('--c2st_consistency_weight must be non-negative')
    if not 0 <= args.c2st_sequence_calibration_weight <= 1:
        raise ValueError(
            '--c2st_sequence_calibration_weight must be in [0, 1]'
        )
    if args.c2st_calibration_beam_width < 0:
        raise ValueError('--c2st_calibration_beam_width must be non-negative')
    if args.c2st_calibration_token_top_k <= 0:
        raise ValueError('--c2st_calibration_token_top_k must be positive')
    if not 0 <= args.c2st_gloss_token_min_id < 2005:
        raise ValueError('--c2st_gloss_token_min_id must be in [0, 2005)')
    if args.c2st_freeze_language_model and not args.c2st_language_model_checkpoint:
        raise ValueError(
            '--c2st_freeze_language_model requires '
            '--c2st_language_model_checkpoint'
        )
    if args.feature_kd_weight < 0:
        raise ValueError('--feature_kd_weight must be non-negative')
    feature_kd_weight_for_epoch(
        args.feature_kd_weight,
        epoch_index=0,
        warmup_epochs=args.feature_kd_warmup_epochs,
        total_epochs=args.epochs,
        decay_start_epoch=args.feature_kd_decay_start_epoch,
        final_weight=args.feature_kd_final_weight,
    )
    if args.feature_kd_projector_hidden_dim <= 0:
        raise ValueError('--feature_kd_projector_hidden_dim must be positive')
    if args.feature_kd_adapter_hidden_dim <= 0:
        raise ValueError('--feature_kd_adapter_hidden_dim must be positive')
    if args.feature_kd_sp_weight < 0:
        raise ValueError('--feature_kd_sp_weight must be non-negative')
    if args.max_train_batches is not None and args.max_train_batches <= 0:
        raise ValueError('--max_train_batches must be positive when provided')
    if args.accumulation_steps <= 0:
        raise ValueError('--accumulation_steps must be positive')
    validate_batch_checkpoint_interval(
        args.batch_checkpoint_interval,
        args.accumulation_steps,
    )
    if args.eval_interval < 0:
        raise ValueError('--eval_interval must be non-negative')
    if args.eval_batch_size <= 0:
        raise ValueError('--eval_batch_size must be positive')
    if args.lr <= 0:
        raise ValueError('--lr must be positive')
    if args.weight_decay < 0:
        raise ValueError('--weight_decay must be non-negative')
    if not 0 < args.encoder_lr_scale <= 1:
        raise ValueError('--encoder_lr_scale must be in (0, 1]')
    if not 0 < args.transferred_lr_scale <= 1:
        raise ValueError('--transferred_lr_scale must be in (0, 1]')
    holistic77_transfer_requested = (
        args.load_hand42_model_checkpoint
        or args.hand42_skeleton_dir
        or args.holistic77_split_lr
        or args.freeze_transferred
    )
    if holistic77_transfer_requested and args.skeleton_layout != 'holistic77':
        raise ValueError(
            'hand42 transfer controls require --skeleton_layout holistic77'
        )
    if args.freeze_transferred and not args.holistic77_split_lr:
        raise ValueError('--freeze_transferred requires --holistic77_split_lr')
    if not 0 < args.lr_scheduler_factor < 1:
        raise ValueError('--lr_scheduler_factor must be in (0, 1)')
    if args.lr_scheduler_patience < 0:
        raise ValueError('--lr_scheduler_patience must be non-negative')
    if args.min_lr < 0:
        raise ValueError('--min_lr must be non-negative')
    if args.early_stopping_patience < 0:
        raise ValueError('--early_stopping_patience must be non-negative')
    if args.early_stopping_min_delta < 0:
        raise ValueError('--early_stopping_min_delta must be non-negative')
    if args.early_stopping_start_epoch < 1:
        raise ValueError('--early_stopping_start_epoch must be positive')
    if (
        args.early_stopping_patience > 0
        and args.early_stopping_start_epoch > args.epochs
    ):
        raise ValueError(
            '--early_stopping_start_epoch must not exceed --epochs when '
            'early stopping is enabled'
        )
    if not 0 <= args.temporal_adapter_dropout < 1:
        raise ValueError('--temporal_adapter_dropout must be in [0, 1)')
    if args.temporal_adapter_bottleneck <= 0:
        raise ValueError('--temporal_adapter_bottleneck must be positive')
    if ((args.lr_scheduler != 'none' or args.early_stopping_patience > 0)
            and args.eval_interval <= 0):
        raise ValueError('scheduler/early stopping requires --eval_interval > 0')
    if args.resume_checkpoint and args.debug_overfit:
        raise ValueError('--resume_checkpoint does not support --debug_overfit')
    load_teacher_logits = args.kd_weight > 0
    load_teacher_features = args.feature_kd_weight > 0
    distillation_enabled = load_teacher_logits or load_teacher_features
    spatial_augment = SkeletonSpatialAugment(
        probability=args.spatial_augment_probability,
        rotation_degrees=args.spatial_augment_rotation_deg,
        scale_min=args.spatial_augment_scale_min,
        scale_max=args.spatial_augment_scale_max,
        translation=args.spatial_augment_translation,
    )
    train_transform = spatial_augment if args.spatial_augment_probability > 0 else None

    global_index_path = Path(args.global_index_path)
    if not global_index_path.is_absolute():
        global_index_path = PROJECT_ROOT / global_index_path
    with global_index_path.open('r', encoding='utf-8') as f:
        global_index = json.load(f)
    train_sample_ids = [
        sample_id for sample_id, metadata in global_index.items()
        if metadata.get('subset') == 'train'
    ]
    validated_cache = None
    if args.teacher_cache_root:
        validated_cache = validate_cache_for_training(
            args.teacher_cache_root,
            train_sample_ids,
            require_features=load_teacher_features,
            require_logits=load_teacher_logits,
        )
    elif distillation_enabled:
        raise ValueError('--teacher_cache_root is required when distillation is enabled')
    sequence_kd_cache = None
    sequence_kd_cache_manifest_hash = None
    if args.sequence_kd_weight > 0:
        if not args.sequence_kd_cache_root:
            raise ValueError(
                '--sequence_kd_cache_root is required when sequence KD is enabled'
            )
        sequence_kd_cache = SequenceNBestCache(
            args.sequence_kd_cache_root,
            train_sample_ids,
            expected_source_manifest_sha256=(
                validated_cache['manifest_sha256']
                if validated_cache is not None else None
            ),
            expected_student_vocab_sha256=sha256_file(
                Path(args.student_gloss_vocab_path).resolve()
            ),
            expected_student_blank_id=2004,
        )
        sequence_kd_cache_manifest_hash = manifest_sha256(
            sequence_kd_cache.root / 'manifest.json'
        )
    
    # 建立模型参数和日志保存路径
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float('inf')
    best_ctc_loss = float('inf')
    best_dev_wer = float('inf')
    
    # 启动双向日志记录（控制台 + 文件）
    log_file = work_dir / "train.log"
    sys.stdout = DualLogger(sys.stdout, log_file)
    sys.stderr = DualLogger(sys.stderr, log_file)
    print(f"Random seed: {args.seed}")
    kd_blank_mode = resolve_kd_blank_mode(
        args.kd_type,
        kd_include_blank=args.kd_include_blank,
    )
    run_metadata = {
        'seed': args.seed,
        'skeleton_layout': args.skeleton_layout,
        'skeleton_dir': args.skeleton_dir,
        'hand42_skeleton_dir': args.hand42_skeleton_dir,
        'load_weights': args.load_weights,
        'load_model_checkpoint': args.load_model_checkpoint,
        'load_hand42_model_checkpoint': args.load_hand42_model_checkpoint,
        'resume_checkpoint': args.resume_checkpoint,
        'distillation_recipe': args.distillation_recipe,
        'distillation_recipe_values': applied_recipe,
        'kd_weight': args.kd_weight,
        'kd_temperature': args.kd_temperature,
        'kd_warmup_epochs': args.kd_warmup_epochs,
        'kd_decay_start_epoch': args.kd_decay_start_epoch,
        'kd_final_weight': args.kd_final_weight,
        'kd_type': args.kd_type,
        'kd_gradient_surgery': args.kd_gradient_surgery,
        'kd_blank_mode': kd_blank_mode,
        'kd_exclude_blank': kd_blank_mode == 'excluded',
        'corrnet_frame_weight': args.corrnet_frame_weight,
        'corrnet_path_weight': args.corrnet_path_weight,
        'corrnet_blank_weight': args.corrnet_blank_weight,
        'corrnet_peak_weight': args.corrnet_peak_weight,
        'corrnet_boundary_weight': args.corrnet_boundary_weight,
        'corrnet_min_teacher_confidence': args.corrnet_min_teacher_confidence,
        'corrnet_min_target_similarity': args.corrnet_min_target_similarity,
        'corrnet_confidence_weighted': args.corrnet_confidence_weighted,
        'aux_ctc_weight': args.aux_ctc_weight,
        'aux_ctc_encoder_weight': args.aux_ctc_encoder_weight,
        'aux_ctc_adapter_weight': args.aux_ctc_adapter_weight,
        'aux_ctc_decay_start_epoch': args.aux_ctc_decay_start_epoch,
        'aux_ctc_decay_end_epoch': args.aux_ctc_decay_end_epoch,
        'aux_ctc_final_scale': args.aux_ctc_final_scale,
        'self_kd_weight': args.self_kd_weight,
        'self_kd_temperature': args.self_kd_temperature,
        'self_kd_warmup_epochs': args.self_kd_warmup_epochs,
        'self_kd_decay_start_epoch': args.self_kd_decay_start_epoch,
        'self_kd_final_weight': args.self_kd_final_weight,
        'sequence_kd_weight': args.sequence_kd_weight,
        'sequence_kd_warmup_epochs': args.sequence_kd_warmup_epochs,
        'sequence_kd_decay_start_epoch': args.sequence_kd_decay_start_epoch,
        'sequence_kd_final_weight': args.sequence_kd_final_weight,
        'sequence_kd_min_teacher_advantage': (
            args.sequence_kd_min_teacher_advantage
        ),
        'sequence_kd_cache_root': (
            str(sequence_kd_cache.root) if sequence_kd_cache else None
        ),
        'sequence_kd_cache_manifest_sha256': (
            sequence_kd_cache_manifest_hash
        ),
        'hypersign_part_ctc_weight': args.hypersign_part_ctc_weight,
        'hypersign_uacd_weight': args.hypersign_uacd_weight,
        'hypersign_confidence_temperature': (
            args.hypersign_confidence_temperature
        ),
        'hypersign_distill_temperature': (
            args.hypersign_distill_temperature
        ),
        'mphf_lite_enabled': args.mphf_lite,
        'mphf_lite_bottleneck_dim': args.mphf_lite_bottleneck,
        'mphf_lite_part_dropout': args.mphf_lite_part_dropout,
        'c2st_type': args.c2st_type,
        'c2st_weight': args.c2st_weight,
        'c2st_d_model': args.c2st_d_model,
        'c2st_nhead': args.c2st_nhead,
        'c2st_num_layers': args.c2st_num_layers,
        'c2st_ff_dim': args.c2st_ff_dim,
        'c2st_dropout': args.c2st_dropout,
        'c2st_max_target_length': args.c2st_max_target_length,
        'c2st_language_num_layers': args.c2st_language_num_layers,
        'c2st_consistency_weight': args.c2st_consistency_weight,
        'c2st_sequence_calibration_weight': (
            args.c2st_sequence_calibration_weight
        ),
        'c2st_calibration_objective': C2ST_CALIBRATION_OBJECTIVE,
        'c2st_calibration_beam_width': args.c2st_calibration_beam_width,
        'c2st_calibration_token_top_k': args.c2st_calibration_token_top_k,
        'c2st_gloss_token_min_id': args.c2st_gloss_token_min_id,
        'c2st_language_model_checkpoint': args.c2st_language_model_checkpoint,
        'c2st_freeze_language_model': args.c2st_freeze_language_model,
        'feature_kd_weight': args.feature_kd_weight,
        'feature_kd_loss': args.feature_kd_loss,
        'feature_kd_warmup_epochs': args.feature_kd_warmup_epochs,
        'feature_kd_decay_start_epoch': args.feature_kd_decay_start_epoch,
        'feature_kd_final_weight': args.feature_kd_final_weight,
        'feature_kd_projector': args.feature_kd_projector,
        'feature_kd_projector_hidden_dim': args.feature_kd_projector_hidden_dim,
        'feature_kd_adapter_hidden_dim': args.feature_kd_adapter_hidden_dim,
        'feature_kd_sp_weight': args.feature_kd_sp_weight,
        'feature_kd_branch_temperature': args.feature_kd_branch_temperature,
        'batch_size': args.batch_size,
        'accumulation_steps': args.accumulation_steps,
        'batch_checkpoint_interval': args.batch_checkpoint_interval,
        'max_train_batches': args.max_train_batches,
        'eval_interval': args.eval_interval,
        'eval_batch_size': args.eval_batch_size,
        'optimizer': args.optimizer,
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'encoder_lr_scale': args.encoder_lr_scale,
        'holistic77_split_lr': args.holistic77_split_lr,
        'transferred_lr_scale': args.transferred_lr_scale,
        'freeze_transferred': args.freeze_transferred,
        'lr_scheduler': args.lr_scheduler,
        'lr_scheduler_factor': args.lr_scheduler_factor,
        'lr_scheduler_patience': args.lr_scheduler_patience,
        'min_lr': args.min_lr,
        'early_stopping_patience': args.early_stopping_patience,
        'early_stopping_min_delta': args.early_stopping_min_delta,
        'early_stopping_start_epoch': args.early_stopping_start_epoch,
        'fp16': args.fp16,
        'temporal_adapter_type': args.temporal_adapter,
        'temporal_adapter_dropout': args.temporal_adapter_dropout,
        'temporal_adapter_bottleneck_channels': args.temporal_adapter_bottleneck,
        'spatial_augment_probability': args.spatial_augment_probability,
        'spatial_augment_rotation_deg': args.spatial_augment_rotation_deg,
        'spatial_augment_scale_min': args.spatial_augment_scale_min,
        'spatial_augment_scale_max': args.spatial_augment_scale_max,
        'spatial_augment_translation': args.spatial_augment_translation,
        'teacher_cache_root': str(validated_cache['root']) if validated_cache else None,
        'teacher_cache_manifest_sha256': (
            validated_cache['manifest_sha256'] if validated_cache else None
        ),
    }
    atomic_write_json(work_dir / 'run_metadata.json', run_metadata)
    print(f"Run metadata: {json.dumps(run_metadata, ensure_ascii=False)}")
    if applied_recipe:
        print(
            f"Distillation recipe: {args.distillation_recipe} "
            "(validated values override related CLI arguments)"
        )
    
    # 1. 实例化 Dataset
    dataset = CSLTDataset(
        global_index_path=args.global_index_path,
        subset="train",
        in_channels=3,
        skeleton_dir=args.skeleton_dir,
        hand42_skeleton_dir=args.hand42_skeleton_dir,
        expected_num_points=(77 if args.skeleton_layout == 'holistic77' else 42),
        teacher_features_dir=(validated_cache['features'] if validated_cache else None),
        teacher_logits_dir=(validated_cache['logits'] if validated_cache else None),
        load_teacher=False,
        load_teacher_features=load_teacher_features,
        load_teacher_logits=load_teacher_logits,
        teacher_num_classes=(
            2005
            if args.kd_type in {'native_frame', 'native_ctc_path_posterior'}
            else 2001
        ),
        transform=train_transform,
    )
    if train_transform is not None:
        print(
            "Skeleton spatial augmentation: "
            f"p={args.spatial_augment_probability:g}, "
            f"rotation=±{args.spatial_augment_rotation_deg:g}deg, "
            f"scale=[{args.spatial_augment_scale_min:g}, "
            f"{args.spatial_augment_scale_max:g}], "
            f"translation=±{args.spatial_augment_translation:g}"
        )
    print(f"成功加载训练集，共有 {len(dataset)} 个样本")
    
    # Debug 过拟合配置
    if args.debug_overfit:
        print("开启 debug_overfit 模式！")
        dataset.sample_ids = dataset.sample_ids[:20]
        print(f"已将训练集样本限制为前 {len(dataset.sample_ids)} 条。")
        args.epochs = 50
        batch_size = args.batch_size  # 使用较小 batch_size 防止 OOM，之后仅对第一个 batch 进行过拟合
    else:
        batch_size = args.batch_size
        
    # 2. 配置 DataLoader
    data_order_generator = make_data_order_generator(args.seed)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(not args.debug_overfit),  # overfit 时固定顺序
        collate_fn=cslt_collate_fn,
        num_workers=0 if args.debug_overfit else args.num_workers,
        pin_memory=True,
        persistent_workers=(
            args.num_workers > 0
            and not args.debug_overfit
            and args.batch_checkpoint_interval == 0
        ),
        generator=data_order_generator,
    )
    train_batches_per_epoch = min(
        len(dataloader),
        args.max_train_batches or len(dataloader),
    )

    dev_dataloader = None
    dev_id_to_gloss = None
    if args.eval_interval > 0 and not args.debug_overfit:
        dev_dataset = CSLTDataset(
            global_index_path=args.global_index_path,
            subset='dev',
            in_channels=3,
            skeleton_dir=args.skeleton_dir,
            hand42_skeleton_dir=args.hand42_skeleton_dir,
            expected_num_points=(77 if args.skeleton_layout == 'holistic77' else 42),
            load_teacher=False,
        )
        dev_dataloader = DataLoader(
            dev_dataset,
            batch_size=args.eval_batch_size,
            shuffle=False,
            collate_fn=cslt_collate_fn,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0),
        )
        with Path(args.student_gloss_vocab_path).open('r', encoding='utf-8') as file:
            dev_gloss_vocab = json.load(file)['vocab']
        dev_id_to_gloss = {value: key for key, value in dev_gloss_vocab.items()}
        print(
            f"Periodic dev evaluation enabled: every {args.eval_interval} epochs "
            f"({len(dev_dataset)} samples)"
        )
    
    # 3. 初始化模型
    print("正在构建 CSLTModel 与 MultiStreamSTGCN encoder...")
    if args.skeleton_layout == 'holistic77':
        encoder = FourPartMultiStreamSTGCN(
            num_class=10,
            in_channels=3,
            edge_importance_weighting=True,
        )
    else:
        graph_args = {'layout': 'openpose', 'strategy': 'spatial'}
        encoder = MultiStreamSTGCN(
            num_class=10,
            in_channels=3,
            graph_args=graph_args,
            edge_importance_weighting=True,
        )
    
    model = CSLTModel(
        encoder=encoder,
        in_channels=768,
        out_channels=1024,
        num_classes=2005,
        temporal_adapter_type=args.temporal_adapter,
        temporal_adapter_bottleneck_channels=args.temporal_adapter_bottleneck,
        temporal_adapter_dropout=args.temporal_adapter_dropout,
        mphf_lite_enabled=args.mphf_lite,
        mphf_lite_bottleneck_dim=args.mphf_lite_bottleneck,
        mphf_lite_part_dropout=args.mphf_lite_part_dropout,
    )
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    print(
        f"Skeleton layout: {args.skeleton_layout}; "
        f"parameters total/trainable: "
        f"{total_parameters:,}/{trainable_parameters:,}"
    )
    print(
        f"Temporal adapter: {args.temporal_adapter} "
        f"(bottleneck={args.temporal_adapter_bottleneck}, "
        f"dropout={args.temporal_adapter_dropout:g})"
    )
    if args.mphf_lite:
        mphf_parameters = sum(
            parameter.numel() for parameter in model.mphf_lite.parameters()
        )
        print(
            "MPHF-Lite: enabled "
            f"(bottleneck={args.mphf_lite_bottleneck}, "
            f"part_dropout={args.mphf_lite_part_dropout:g}, "
            f"parameters={mphf_parameters:,})"
        )
    
    # 4. 加载预训练权重
    if args.resume_checkpoint:
        print(
            "Full training resume requested; state restoration is deferred "
            "until training-only modules and the optimizer are constructed."
        )
    elif args.load_model_checkpoint:
        model = load_model_checkpoint(
            model,
            args.load_model_checkpoint,
            allowed_missing_prefixes=(
                ('mphf_lite.',) if args.mphf_lite else ()
            ),
        )
    elif args.load_hand42_model_checkpoint:
        model = load_hand42_checkpoint_into_holistic77(
            model,
            args.load_hand42_model_checkpoint,
        )
    elif args.load_weights:
        model = load_pretrained_weights(model, args.load_weights)
    else:
        print("提示：默认不加载权重，模型将从头（随机初始化）开始训练。")
    
    # 5. 配置硬件设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前使用的训练设备: {device}")
    model.to(device)

    auxiliary_ctc_head = None
    if args.aux_ctc_weight > 0:
        auxiliary_ctc_head = AuxiliaryCTCHead(
            input_dim=768,
            num_classes=2005,
        ).to(device).train()
        print(
            "Auxiliary CTC supervision enabled on encoder_feat "
            f"(weight={args.aux_ctc_weight:g})"
        )

    auxiliary_ctc_heads = None
    auxiliary_head_modules = {}
    if encoder_auxiliary_head_required(
        args.aux_ctc_encoder_weight,
        args.self_kd_weight,
    ):
        auxiliary_head_modules['encoder'] = AuxiliaryCTCHead(
                input_dim=768,
                num_classes=2005,
            )
    if args.aux_ctc_adapter_weight > 0:
        auxiliary_head_modules['adapter'] = AuxiliaryCTCHead(
                input_dim=1024,
                num_classes=2005,
            )
    hypersign_training_enabled = (
        args.hypersign_part_ctc_weight > 0
        or args.hypersign_uacd_weight > 0
    )
    if hypersign_training_enabled:
        for part_name in HYPERSIGN_PART_NAMES:
            auxiliary_head_modules[f'part_{part_name}'] = AuxiliaryCTCHead(
                input_dim=768,
                num_classes=2005,
            )
    if auxiliary_head_modules:
        auxiliary_ctc_heads = nn.ModuleDict(
            auxiliary_head_modules
        ).to(device).train()
    if args.aux_ctc_encoder_weight > 0 or args.aux_ctc_adapter_weight > 0:
        print(
            "Two-level auxiliary CTC enabled "
            f"(encoder={args.aux_ctc_encoder_weight:g}, "
            f"adapter={args.aux_ctc_adapter_weight:g}, "
            f"decay_start={args.aux_ctc_decay_start_epoch or 'disabled'}, "
            f"decay_end={args.aux_ctc_decay_end_epoch or args.epochs}, "
            f"final_scale={args.aux_ctc_final_scale:g})"
        )
    if args.self_kd_weight > 0:
        print(
            "Intermediate CTC path self-distillation enabled "
            f"(weight={args.self_kd_weight:g}, "
            f"temperature={args.self_kd_temperature:g}, "
            f"warmup={args.self_kd_warmup_epochs}, "
            f"decay_start={args.self_kd_decay_start_epoch or 'disabled'}, "
            f"final={args.self_kd_final_weight})"
        )
    if args.sequence_kd_weight > 0:
        statistics = sequence_kd_cache.manifest.get('statistics', {})
        print(
            "Confidence-filtered N-best sequence KD enabled "
            f"(weight={args.sequence_kd_weight:g}, "
            f"warmup={args.sequence_kd_warmup_epochs}, "
            f"decay_start={args.sequence_kd_decay_start_epoch or 'disabled'}, "
            f"final={args.sequence_kd_final_weight}, "
            f"min_teacher_advantage="
            f"{args.sequence_kd_min_teacher_advantage}, "
            f"cache_acceptance={statistics.get('acceptance_rate', 'unknown')})"
        )
    if hypersign_training_enabled:
        print(
            "HyperSign-style holistic supervision enabled "
            f"(mean part CTC weight={args.hypersign_part_ctc_weight:g}, "
            f"UACD weight={args.hypersign_uacd_weight:g}, "
            f"confidence T={args.hypersign_confidence_temperature:g}, "
            f"distill T={args.hypersign_distill_temperature:g})"
        )

    c2st_decoder = None
    if args.c2st_weight > 0:
        if args.c2st_type == 'full':
            c2st_decoder = C2STContextualTransducer(
                local_visual_dim=768,
                global_visual_dim=1024,
                num_classes=2005,
                blank_id=2004,
                d_model=args.c2st_d_model,
                language_num_layers=args.c2st_language_num_layers,
                dropout=args.c2st_dropout,
                consistency_weight=args.c2st_consistency_weight,
                sequence_calibration_weight=(
                    args.c2st_sequence_calibration_weight
                ),
                calibration_beam_width=args.c2st_calibration_beam_width,
                calibration_token_top_k=args.c2st_calibration_token_top_k,
                max_target_length=args.c2st_max_target_length,
                gloss_token_min_id=args.c2st_gloss_token_min_id,
                language_model_checkpoint=(
                    args.c2st_language_model_checkpoint
                ),
                freeze_language_model=args.c2st_freeze_language_model,
            ).to(device).train()
            print(
                "Full C2ST conditional transducer enabled "
                f"(weight={args.c2st_weight:g}, d_model={args.c2st_d_model}, "
                f"LM_layers={args.c2st_language_num_layers}, "
                f"calibration_beam={args.c2st_calibration_beam_width}, "
                f"consistency={args.c2st_consistency_weight:g})"
            )
        else:
            c2st_decoder = C2STLiteDecoder(
                visual_dim=1024,
                num_classes=2005,
                d_model=args.c2st_d_model,
                nhead=args.c2st_nhead,
                num_layers=args.c2st_num_layers,
                dim_feedforward=args.c2st_ff_dim,
                dropout=args.c2st_dropout,
                max_target_length=args.c2st_max_target_length,
            ).to(device).train()
            print(
                "C2ST-lite contextual auxiliary decoder enabled "
                f"(weight={args.c2st_weight:g}, d_model={args.c2st_d_model}, "
                f"layers={args.c2st_num_layers}, heads={args.c2st_nhead})"
            )

    feature_projector = None
    if args.feature_kd_weight > 0 and args.feature_kd_loss == 'cosine':
        if args.feature_kd_projector == 'mlp':
            feature_projector = FeatureProjector(
                input_dim=1024,
                hidden_dim=args.feature_kd_projector_hidden_dim,
                output_dim=1024,
            )
        else:
            feature_projector = nn.Identity()
        feature_projector.to(device).train()
        print(
            f"Feature KD projector: {args.feature_kd_projector} "
            f"(hidden_dim={args.feature_kd_projector_hidden_dim})"
        )
    elif (args.feature_kd_weight > 0
            and args.feature_kd_loss == 'multi_branch_cosine'):
        print(
            "Feature KD: independent joint/bone/motion projectors "
            f"(256->{args.feature_kd_projector_hidden_dim}->1024)"
        )
    elif (args.feature_kd_weight > 0
            and args.feature_kd_loss == 'multi_branch_mda'):
        print(
            "Feature KD: shallow joint/bone/motion MDA ensemble "
            "(256->1024 Linear+ReLU, mean-before-cosine)"
        )
    elif (args.feature_kd_weight > 0
            and args.feature_kd_loss == 'multi_branch_quality_mda'):
        print(
            "Feature KD: quality-weighted shallow joint/bone/motion MDA "
            "(256->1024 Linear+ReLU, detached quality softmax, "
            f"temperature={args.feature_kd_branch_temperature:g})"
        )
    elif args.feature_kd_weight > 0:
        print(
            "Feature KD: WLASL global hint "
            f"(adapter_hidden_dim={args.feature_kd_adapter_hidden_dim}, "
            f"sp_weight={args.feature_kd_sp_weight})"
        )
    
    # 6. 损失函数与优化器
    # 使用 gloss 字符串构建精确类别映射。CorrNet 的 blank=0、gloss=1..2000，
    # 学生的 blank=2004、gloss=4..2003，且两边 gloss 排列顺序不同。
    teacher_to_student_map = None
    if args.kd_weight > 0:
        teacher_to_student_map = resolve_teacher_class_map(
            kd_type=args.kd_type,
            teacher_gloss_dict_path=args.teacher_gloss_dict_path,
            student_vocab_path=args.student_gloss_vocab_path,
            teacher_blank=0,
            student_blank=2004,
        )
        print(
            f"KD 类别映射校验通过: {teacher_to_student_map.numel()} 个教师类别，"
            f"blank "
            f"{2004 if args.kd_type in {'native_frame', 'native_ctc_path_posterior'} else 0} -> "
            f"{teacher_to_student_map[2004 if args.kd_type in {'native_frame', 'native_ctc_path_posterior'} else 0].item()}"
        )

    # 使用 MultiTaskLoss 组合 CTC + KD + CE
    multi_task_loss = MultiTaskLoss(
        ctc_weight=1.0,
        kd_weight=args.kd_weight,
        ce_weight=args.ce_weight,
        kd_temperature=args.kd_temperature,
        ctc_blank=2004,
        teacher_to_student_map=teacher_to_student_map,
        student_num_classes=2005,
        teacher_blank=(
            2004
            if args.kd_type in {'native_frame', 'native_ctc_path_posterior'}
            else 0
        ),
        kd_exclude_blank=(
            False
            if args.kd_type in {'native_frame', 'native_ctc_path_posterior'}
            else not args.kd_include_blank
        ),
        kd_type=args.kd_type,
        blank_filter_threshold=args.blank_filter_threshold,
        corrnet_frame_weight=args.corrnet_frame_weight,
        corrnet_path_weight=args.corrnet_path_weight,
        corrnet_blank_weight=args.corrnet_blank_weight,
        corrnet_peak_weight=args.corrnet_peak_weight,
        corrnet_boundary_weight=args.corrnet_boundary_weight,
        corrnet_min_teacher_confidence=args.corrnet_min_teacher_confidence,
        corrnet_min_target_similarity=args.corrnet_min_target_similarity,
        corrnet_confidence_weighted=args.corrnet_confidence_weighted,
        feature_kd_weight=args.feature_kd_weight,
        feature_kd_loss=args.feature_kd_loss,
        feature_kd_student_dim=(
            256
            if args.feature_kd_loss in {
                'multi_branch_cosine',
                'multi_branch_mda',
                'multi_branch_quality_mda',
            }
            else 768
        ),
        feature_kd_teacher_dim=1024,
        feature_kd_projector_hidden_dim=args.feature_kd_projector_hidden_dim,
        feature_kd_adapter_hidden_dim=args.feature_kd_adapter_hidden_dim,
        feature_kd_sp_weight=args.feature_kd_sp_weight,
        feature_kd_branch_temperature=args.feature_kd_branch_temperature,
        aux_ctc_weight=args.aux_ctc_weight,
        aux_ctc_weights={
            'encoder': args.aux_ctc_encoder_weight,
            'adapter': args.aux_ctc_adapter_weight,
            **{
                f'part_{part_name}': args.hypersign_part_ctc_weight / 4.0
                for part_name in HYPERSIGN_PART_NAMES
            },
        },
        self_kd_weight=args.self_kd_weight,
        self_kd_temperature=args.self_kd_temperature,
        c2st_weight=args.c2st_weight,
        sequence_kd_weight=args.sequence_kd_weight,
        sequence_kd_min_teacher_advantage=(
            args.sequence_kd_min_teacher_advantage
        ),
    ).to(device)
    auxiliary_parameters = []
    if auxiliary_ctc_head is not None:
        auxiliary_parameters.extend(auxiliary_ctc_head.parameters())
    if auxiliary_ctc_heads is not None:
        auxiliary_parameters.extend(auxiliary_ctc_heads.parameters())
    if c2st_decoder is not None:
        auxiliary_parameters.extend(c2st_decoder.parameters())
    if feature_projector is not None:
        auxiliary_parameters.extend(feature_projector.parameters())
    auxiliary_parameters.extend(
        parameter for parameter in multi_task_loss.parameters()
        if parameter.requires_grad
    )
    if args.freeze_transferred:
        set_holistic77_transferred_trainable(model, False)
        print(
            'Phase-1 freeze enabled: training body/face/fusion parameters only; '
            'transferred hand/temporal/CTC parameters stay fixed.'
        )
    feature_gradient_parameters = list(
        model.encoder.parameters()
        if args.feature_kd_loss in {
            'wlasl_hint',
            'multi_branch_cosine',
            'multi_branch_mda',
            'multi_branch_quality_mda',
        }
        else model.temporal_adapter.parameters()
    )
    optimizer, trainable_parameters = build_optimizer(
        model=model,
        auxiliary_parameters=auxiliary_parameters,
        optimizer_name=args.optimizer,
        lr=args.lr,
        encoder_lr_scale=args.encoder_lr_scale,
        weight_decay=args.weight_decay,
        holistic77_split_lr=args.holistic77_split_lr,
        transferred_lr_scale=args.transferred_lr_scale,
    )
    scheduler = None
    if args.lr_scheduler == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=args.lr_scheduler_factor,
            patience=args.lr_scheduler_patience,
            min_lr=args.min_lr,
        )
    early_stopping = DevWEREarlyStopping(
        patience=args.early_stopping_patience,
        min_delta=args.early_stopping_min_delta,
        start_epoch=args.early_stopping_start_epoch,
    )
    print(
        f"Optimizer: {args.optimizer} | weight_decay={args.weight_decay:g} | "
        + " | ".join(
            f"{group['name']}_lr={group['lr']:.3e}"
            for group in optimizer.param_groups
        )
    )
    if scheduler is not None:
        print(
            "Dev-WER plateau scheduler: "
            f"factor={args.lr_scheduler_factor:g}, "
            f"patience={args.lr_scheduler_patience}, min_lr={args.min_lr:.3e}"
        )
    if early_stopping.enabled:
        print(
            "Dev-WER early stopping: "
            f"patience={args.early_stopping_patience}, "
            f"min_delta={args.early_stopping_min_delta:g}, "
            f"start_epoch={args.early_stopping_start_epoch}"
        )
    
    # 混合精度 GradScaler
    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16)
    start_epoch = 0
    resume_batch_index = 0
    resume_epoch_start_generator_state = None
    resume_epoch_statistics = None
    if args.resume_checkpoint:
        resumed_state = restore_training_checkpoint(
            args.resume_checkpoint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            feature_kd_module=(
                multi_task_loss.feature_kd_loss
                if args.feature_kd_weight > 0
                else None
            ),
            feature_projector=feature_projector,
            auxiliary_ctc_head=auxiliary_ctc_head,
            early_stopping=early_stopping,
            data_order_generator=data_order_generator,
            current_run_metadata=run_metadata,
            auxiliary_ctc_heads=auxiliary_ctc_heads,
            c2st_decoder=c2st_decoder,
        )
        start_epoch = resumed_state['start_epoch']
        resume_batch_index = resumed_state['resume_batch_index']
        resume_epoch_start_generator_state = resumed_state[
            'epoch_start_data_order_generator_state'
        ]
        resume_epoch_statistics = resumed_state['epoch_statistics']
        best_loss = resumed_state['best_loss']
        best_ctc_loss = resumed_state['best_ctc_loss']
        best_dev_wer = resumed_state['best_dev_wer']
        if start_epoch >= args.epochs:
            raise ValueError(
                f"Resume checkpoint is already at epoch {start_epoch}, but "
                f"--epochs is {args.epochs}; choose a larger total epoch count"
            )
    
    model.train()
    if args.freeze_transferred:
        enforce_holistic77_transfer_freeze(model)
    
    # 7. 开始训练循环
    if args.debug_overfit:
        print("开始单批次过拟合训练循环 (50 Epochs)...")
        debug_batch = next(iter(dataloader))

        joints, bones, motion, input_lengths, gloss_ids, gloss_lengths, teacher_features, teacher_logits, teacher_lengths = \
            prepare_input(
                debug_batch,
                device,
                skeleton_layout=args.skeleton_layout,
                load_teacher_features=load_teacher_features,
                load_teacher_logits=load_teacher_logits,
            )

        student_lengths_debug = (input_lengths - 1) // 4 + 1
        debug_sequence_kd_targets = (
            sequence_kd_cache.get_many(debug_batch['vids'])
            if sequence_kd_cache is not None
            else None
        )

        for epoch in range(start_epoch, args.epochs):
            if args.freeze_transferred:
                enforce_holistic77_transfer_freeze(model)
            optimizer.zero_grad()
            gradient_metrics = None
            kd_gradient_metrics = None
            current_kd_weight = kd_weight_for_epoch(
                args.kd_weight,
                epoch_number=epoch + 1,
                total_epochs=args.epochs,
                warmup_epochs=args.kd_warmup_epochs,
                decay_start_epoch=args.kd_decay_start_epoch,
                final_weight=args.kd_final_weight,
            )
            multi_task_loss.kd_weight = current_kd_weight
            current_self_kd_weight = self_kd_weight_for_epoch(
                args.self_kd_weight,
                epoch_number=epoch + 1,
                total_epochs=args.epochs,
                warmup_epochs=args.self_kd_warmup_epochs,
                decay_start_epoch=args.self_kd_decay_start_epoch,
                final_weight=args.self_kd_final_weight,
            )
            multi_task_loss.self_kd_weight = current_self_kd_weight
            current_sequence_kd_weight = sequence_kd_weight_for_epoch(
                args.sequence_kd_weight,
                epoch_number=epoch + 1,
                total_epochs=args.epochs,
                warmup_epochs=args.sequence_kd_warmup_epochs,
                decay_start_epoch=args.sequence_kd_decay_start_epoch,
                final_weight=args.sequence_kd_final_weight,
            )
            multi_task_loss.sequence_kd_weight = current_sequence_kd_weight
            current_feature_kd_weight = feature_kd_weight_for_epoch(
                args.feature_kd_weight,
                epoch,
                args.feature_kd_warmup_epochs,
                total_epochs=args.epochs,
                decay_start_epoch=args.feature_kd_decay_start_epoch,
                final_weight=args.feature_kd_final_weight,
            )
            multi_task_loss.feature_kd_weight = current_feature_kd_weight
            current_aux_ctc_scale = auxiliary_ctc_scale_for_epoch(
                epoch_number=epoch + 1,
                total_epochs=args.epochs,
                decay_start_epoch=args.aux_ctc_decay_start_epoch,
                decay_end_epoch=args.aux_ctc_decay_end_epoch,
                final_scale=args.aux_ctc_final_scale,
            )
            multi_task_loss.aux_ctc_weights['encoder'] = (
                args.aux_ctc_encoder_weight * current_aux_ctc_scale
            )
            multi_task_loss.aux_ctc_weights['adapter'] = (
                args.aux_ctc_adapter_weight * current_aux_ctc_scale
            )

            with torch.cuda.amp.autocast(enabled=args.fp16):
                outputs = model(joints=joints, bones=bones, motion=motion)
                ctc_logits = outputs["ctc_logits"]
                auxiliary_logits, c2st_loss = compute_training_auxiliary_outputs(
                    outputs,
                    legacy_auxiliary_head=auxiliary_ctc_head,
                    auxiliary_ctc_heads=auxiliary_ctc_heads,
                    c2st_decoder=c2st_decoder,
                    c2st_type=args.c2st_type,
                    student_lengths=student_lengths_debug,
                    gloss_ids=gloss_ids,
                    gloss_lengths=gloss_lengths,
                )
                if args.feature_kd_loss in {
                    'multi_branch_cosine',
                    'multi_branch_mda',
                    'multi_branch_quality_mda',
                }:
                    student_features = outputs["branch_features"]
                elif args.feature_kd_loss == 'wlasl_hint':
                    student_features = outputs["encoder_feat"]
                else:
                    student_features = outputs["adapted_feat"]
                if feature_projector is not None:
                    student_features = feature_projector(student_features)

            ctc_logits_fp32 = ctc_logits.float()
            auxiliary_logits_fp32 = auxiliary_logits_to_float(
                auxiliary_logits
            )
            student_features_fp32 = (
                {
                    name: features.float()
                    for name, features in student_features.items()
                }
                if isinstance(student_features, dict)
                else student_features.float()
            )
            teacher_features_fp32 = (
                teacher_features.float()
                if teacher_features is not None
                else None
            )
            teacher_logits_fp32 = (
                teacher_logits.float() if teacher_logits is not None else None
            )

            with torch.cuda.amp.autocast(enabled=False):
                loss_dict = multi_task_loss(
                    student_logits=ctc_logits_fp32,
                    auxiliary_logits=auxiliary_logits_fp32,
                    teacher_logits=teacher_logits_fp32,
                    student_features=student_features_fp32,
                    teacher_features=teacher_features_fp32,
                    gloss_ids=gloss_ids,
                    student_lengths=student_lengths_debug,
                    teacher_lengths=teacher_lengths,
                    gloss_lengths=gloss_lengths,
                    c2st_loss=c2st_loss,
                    sequence_kd_targets=debug_sequence_kd_targets,
                )
                add_hypersign_collaborative_loss(
                    loss_dict,
                    fused_logits=ctc_logits_fp32,
                    auxiliary_logits=auxiliary_logits_fp32,
                    valid_lengths=student_lengths_debug,
                    weight=args.hypersign_uacd_weight,
                    confidence_temperature=(
                        args.hypersign_confidence_temperature
                    ),
                    distillation_temperature=(
                        args.hypersign_distill_temperature
                    ),
                )
                loss = loss_dict['total']

            if current_feature_kd_weight > 0 and 'feature_kd' in loss_dict:
                gradient_metrics = gradient_alignment_metrics(
                    loss_dict['ctc'],
                    loss_dict['feature_kd'],
                    feature_gradient_parameters,
                    loss_b_scale=current_feature_kd_weight,
                )

            if (
                args.kd_gradient_surgery == 'ctc_primary_pcgrad'
                and current_kd_weight > 0
                and 'kd' in loss_dict
            ):
                kd_gradient_metrics = ctc_primary_pcgrad_backward(
                    loss_dict['ctc'],
                    loss_dict['kd'],
                    trainable_parameters,
                    kd_weight=current_kd_weight,
                    accumulation_divisor=1.0,
                    scaler=scaler,
                )
            else:
                scaler.scale(loss).backward()
            # 梯度裁剪
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=1.0)

            scaler.step(optimizer)
            scaler.update()

            ctc_v = loss_dict['ctc'].item()
            aux_ctc_v = loss_dict.get('aux_ctc', torch.tensor(0.0)).item()
            aux_encoder_v = loss_dict.get(
                'aux_ctc_encoder',
                torch.tensor(0.0),
            ).item()
            aux_adapter_v = loss_dict.get(
                'aux_ctc_adapter',
                torch.tensor(0.0),
            ).item()
            part_ctc_values = [
                loss_dict[f'aux_ctc_part_{part_name}'].item()
                for part_name in HYPERSIGN_PART_NAMES
                if f'aux_ctc_part_{part_name}' in loss_dict
            ]
            part_ctc_v = (
                float(np.mean(part_ctc_values)) if part_ctc_values else 0.0
            )
            hypersign_uacd_v = loss_dict.get(
                'hypersign_uacd',
                torch.tensor(0.0),
            ).item()
            c2st_v = loss_dict.get('c2st', torch.tensor(0.0)).item()
            kd_v = loss_dict.get('kd', torch.tensor(0.0)).item()
            corrnet_detail = ""
            if 'kd_frame' in loss_dict:
                corrnet_detail = (
                    " | CorrNetKD(frame/path/blank/peak/boundary): "
                    + "/".join(
                        f"{loss_dict[f'kd_{name}'].item():.6f}"
                        for name in CORRNET_KD_COMPONENT_NAMES
                    )
                )
            sequence_kd_v = loss_dict.get(
                'sequence_kd', torch.tensor(0.0)
            ).item()
            feature_kd_v = loss_dict.get('feature_kd', torch.tensor(0.0)).item()
            hint_detail = ""
            if 'feature_hint_mse' in loss_dict:
                hint_detail = (
                    f" | HintMSE: {loss_dict['feature_hint_mse'].item():.6f}"
                    f" | HintSP: {loss_dict['feature_hint_sp'].item():.6f}"
                )
            branch_detail = ""
            if 'branch_feature_kd_joint' in loss_dict:
                branch_detail = (
                    f" | BranchKD(j/b/m): "
                    f"{loss_dict['branch_feature_kd_joint'].item():.6f}/"
                    f"{loss_dict['branch_feature_kd_bone'].item():.6f}/"
                    f"{loss_dict['branch_feature_kd_motion'].item():.6f}"
                )
            print(
                f"Epoch [{epoch+1:02d}/{args.epochs:02d}] - CTC: {ctc_v:.6f} "
                f"| AuxCTC: {aux_ctc_v:.6f} (w={args.aux_ctc_weight:.6f}) "
                f"| Aux2(enc/adapt): {aux_encoder_v:.6f}/"
                f"{aux_adapter_v:.6f} "
                f"(w={multi_task_loss.aux_ctc_weights['encoder']:.6f}/"
                f"{multi_task_loss.aux_ctc_weights['adapter']:.6f}) "
                f"| HyperSign(part/UACD): {part_ctc_v:.6f}/"
                f"{hypersign_uacd_v:.6f} "
                f"(w={args.hypersign_part_ctc_weight:.6f}/"
                f"{args.hypersign_uacd_weight:.6f}) "
                f"| C2ST: {c2st_v:.6f} (w={args.c2st_weight:.6f}) "
                f"| LogitsKD: {kd_v:.6f} (w={current_kd_weight:.6f}) "
                f"{corrnet_detail} "
                f"| SequenceKD: {sequence_kd_v:.6f} "
                f"(w={current_sequence_kd_weight:.6f}) "
                f"| FeatureKD: {feature_kd_v:.6f} "
                f"(w={current_feature_kd_weight:.6f})"
                f"{hint_detail}{branch_detail} "
                f"| Total: {loss.item():.6f}"
            )
            if gradient_metrics is not None:
                print(
                    "FeatureKD gradient diagnostics "
                    f"| CTCNorm: {gradient_metrics['ctc_norm']:.6e} "
                    f"| WeightedFeatureNorm: {gradient_metrics['feature_norm']:.6e} "
                    f"| Feature/CTC: "
                    f"{100.0 * gradient_metrics['weighted_feature_to_ctc_ratio']:.4f}% "
                    f"| GradCos: {gradient_metrics['cosine']:.6f}"
                )
            if kd_gradient_metrics is not None:
                print(
                    "CTC-primary PCGrad diagnostics "
                    f"| CTCNorm: {kd_gradient_metrics['ctc_norm']:.6e} "
                    f"| WeightedKDNorm: "
                    f"{kd_gradient_metrics['feature_norm']:.6e} "
                    f"| GradCos(before/after): "
                    f"{kd_gradient_metrics['cosine_before']:.6f}/"
                    f"{kd_gradient_metrics['cosine_after']:.6f}"
                )

        print("Debug 过拟合训练完成！")
        overfit_path = work_dir / "overfit_model.pt"
        torch.save(model.state_dict(), overfit_path)
        print(f"已保存过拟合权重至: {overfit_path}")
        if feature_projector is not None:
            torch.save(
                feature_projector.state_dict(),
                work_dir / "overfit_feature_projector.pt",
            )
        if args.feature_kd_weight > 0:
            torch.save(
                multi_task_loss.feature_kd_loss.state_dict(),
                work_dir / "overfit_feature_kd_module.pt",
            )
        if auxiliary_ctc_head is not None:
            torch.save(
                auxiliary_ctc_head.state_dict(),
                work_dir / "overfit_auxiliary_ctc_head.pt",
            )
        if auxiliary_ctc_heads is not None:
            torch.save(
                auxiliary_ctc_heads.state_dict(),
                work_dir / "overfit_auxiliary_ctc_heads.pt",
            )
        if c2st_decoder is not None:
            torch.save(
                c2st_decoder.state_dict(),
                work_dir / "overfit_c2st_decoder.pt",
            )
    else:
        print(
            f"开始正式训练循环 ({args.epochs} Epochs, "
            f"starting at epoch {start_epoch + 1})..."
        )
        for epoch in range(start_epoch, args.epochs):
            if args.freeze_transferred:
                enforce_holistic77_transfer_freeze(model)
            resuming_current_epoch = (
                epoch == start_epoch and resume_batch_index > 0
            )
            if resuming_current_epoch:
                data_order_generator.set_state(
                    resume_epoch_start_generator_state.cpu()
                )
                saved_epoch_statistics = resume_epoch_statistics
                print(
                    f"Replaying epoch {epoch + 1} data order and skipping "
                    f"{resume_batch_index} completed batches..."
                )
            else:
                saved_epoch_statistics = {}
            epoch_start_generator_state = (
                data_order_generator.get_state().clone()
            )

            epoch_losses = list(saved_epoch_statistics.get('losses', []))
            epoch_ctc_losses = list(
                saved_epoch_statistics.get('ctc_losses', [])
            )
            epoch_aux_ctc_losses = list(
                saved_epoch_statistics.get('aux_ctc_losses', [])
            )
            epoch_aux_ctc_encoder_losses = list(
                saved_epoch_statistics.get('aux_ctc_encoder_losses', [])
            )
            epoch_aux_ctc_adapter_losses = list(
                saved_epoch_statistics.get('aux_ctc_adapter_losses', [])
            )
            epoch_hypersign_part_ctc_losses = list(
                saved_epoch_statistics.get(
                    'hypersign_part_ctc_losses',
                    [],
                )
            )
            epoch_hypersign_uacd_losses = list(
                saved_epoch_statistics.get('hypersign_uacd_losses', [])
            )
            epoch_c2st_losses = list(
                saved_epoch_statistics.get('c2st_losses', [])
            )
            saved_c2st_diagnostics = saved_epoch_statistics.get(
                'c2st_diagnostics',
                {},
            )
            epoch_c2st_diagnostics = {
                name: list(saved_c2st_diagnostics.get(name, []))
                for name in (
                    'chunk_cst',
                    'video_cst',
                    'consistency_kl',
                    'chunk_calibration_risk',
                    'video_calibration_risk',
                )
            }
            epoch_kd_losses = list(
                saved_epoch_statistics.get('kd_losses', [])
            )
            saved_corrnet_kd_losses = saved_epoch_statistics.get(
                'corrnet_kd_losses',
                {},
            )
            epoch_corrnet_kd_losses = {
                name: list(saved_corrnet_kd_losses.get(name, []))
                for name in CORRNET_KD_COMPONENT_NAMES
            }
            epoch_self_kd_losses = list(
                saved_epoch_statistics.get('self_kd_losses', [])
            )
            epoch_sequence_kd_losses = list(
                saved_epoch_statistics.get('sequence_kd_losses', [])
            )
            epoch_sequence_kd_accepted = int(
                saved_epoch_statistics.get('sequence_kd_accepted', 0)
            )
            epoch_sequence_kd_rejected = int(
                saved_epoch_statistics.get('sequence_kd_rejected', 0)
            )
            epoch_feature_kd_losses = list(
                saved_epoch_statistics.get('feature_kd_losses', [])
            )
            epoch_feature_hint_mse_losses = list(
                saved_epoch_statistics.get('feature_hint_mse_losses', [])
            )
            epoch_feature_hint_sp_losses = list(
                saved_epoch_statistics.get('feature_hint_sp_losses', [])
            )
            saved_branch_losses = saved_epoch_statistics.get(
                'branch_feature_kd_losses',
                {},
            )
            epoch_branch_feature_kd_losses = {
                name: list(saved_branch_losses.get(name, []))
                for name in ("joint", "bone", "motion")
            }
            saved_branch_weights = saved_epoch_statistics.get(
                'branch_feature_kd_weights',
                {},
            )
            epoch_branch_feature_kd_weights = {
                name: list(saved_branch_weights.get(name, []))
                for name in ("joint", "bone", "motion")
            }
            epoch_gradient_metrics = saved_epoch_statistics.get(
                'gradient_metrics'
            )
            epoch_kd_gradient_metrics = saved_epoch_statistics.get(
                'kd_gradient_metrics'
            )
            epoch_pcgrad_batches = int(
                saved_epoch_statistics.get('pcgrad_batches', 0)
            )
            epoch_pcgrad_conflicts = int(
                saved_epoch_statistics.get('pcgrad_conflicts', 0)
            )
            epoch_self_kd_gradient_metrics = saved_epoch_statistics.get(
                'self_kd_gradient_metrics'
            )
            epoch_sequence_kd_gradient_metrics = saved_epoch_statistics.get(
                'sequence_kd_gradient_metrics'
            )
            current_kd_weight = kd_weight_for_epoch(
                args.kd_weight,
                epoch_number=epoch + 1,
                total_epochs=args.epochs,
                warmup_epochs=args.kd_warmup_epochs,
                decay_start_epoch=args.kd_decay_start_epoch,
                final_weight=args.kd_final_weight,
            )
            multi_task_loss.kd_weight = current_kd_weight
            current_self_kd_weight = self_kd_weight_for_epoch(
                args.self_kd_weight,
                epoch_number=epoch + 1,
                total_epochs=args.epochs,
                warmup_epochs=args.self_kd_warmup_epochs,
                decay_start_epoch=args.self_kd_decay_start_epoch,
                final_weight=args.self_kd_final_weight,
            )
            multi_task_loss.self_kd_weight = current_self_kd_weight
            current_sequence_kd_weight = sequence_kd_weight_for_epoch(
                args.sequence_kd_weight,
                epoch_number=epoch + 1,
                total_epochs=args.epochs,
                warmup_epochs=args.sequence_kd_warmup_epochs,
                decay_start_epoch=args.sequence_kd_decay_start_epoch,
                final_weight=args.sequence_kd_final_weight,
            )
            multi_task_loss.sequence_kd_weight = current_sequence_kd_weight
            current_feature_kd_weight = feature_kd_weight_for_epoch(
                args.feature_kd_weight,
                epoch,
                args.feature_kd_warmup_epochs,
                total_epochs=args.epochs,
                decay_start_epoch=args.feature_kd_decay_start_epoch,
                final_weight=args.feature_kd_final_weight,
            )
            multi_task_loss.feature_kd_weight = current_feature_kd_weight
            current_aux_ctc_scale = auxiliary_ctc_scale_for_epoch(
                epoch_number=epoch + 1,
                total_epochs=args.epochs,
                decay_start_epoch=args.aux_ctc_decay_start_epoch,
                decay_end_epoch=args.aux_ctc_decay_end_epoch,
                final_scale=args.aux_ctc_final_scale,
            )
            multi_task_loss.aux_ctc_weights['encoder'] = (
                args.aux_ctc_encoder_weight * current_aux_ctc_scale
            )
            multi_task_loss.aux_ctc_weights['adapter'] = (
                args.aux_ctc_adapter_weight * current_aux_ctc_scale
            )
            optimizer.zero_grad()

            for batch_idx, batch in enumerate(dataloader):
                if (
                    resuming_current_epoch
                    and batch_idx < resume_batch_index
                ):
                    continue
                joints, bones, motion, input_lengths, gloss_ids, gloss_lengths, teacher_features, teacher_logits, teacher_lengths = \
                    prepare_input(
                        batch,
                        device,
                        skeleton_layout=args.skeleton_layout,
                        load_teacher_features=load_teacher_features,
                        load_teacher_logits=load_teacher_logits,
                    )

                student_lengths = (input_lengths - 1) // 4 + 1
                sequence_kd_targets = (
                    sequence_kd_cache.get_many(batch['vids'])
                    if sequence_kd_cache is not None
                    else None
                )

                with torch.cuda.amp.autocast(enabled=args.fp16):
                    outputs = model(joints=joints, bones=bones, motion=motion)
                    ctc_logits = outputs["ctc_logits"]
                    auxiliary_logits, c2st_loss = compute_training_auxiliary_outputs(
                        outputs,
                        legacy_auxiliary_head=auxiliary_ctc_head,
                        auxiliary_ctc_heads=auxiliary_ctc_heads,
                        c2st_decoder=c2st_decoder,
                        c2st_type=args.c2st_type,
                        student_lengths=student_lengths,
                        gloss_ids=gloss_ids,
                        gloss_lengths=gloss_lengths,
                    )
                    if args.feature_kd_loss in {
                        'multi_branch_cosine',
                        'multi_branch_mda',
                        'multi_branch_quality_mda',
                    }:
                        student_features = outputs["branch_features"]
                    elif args.feature_kd_loss == 'wlasl_hint':
                        student_features = outputs["encoder_feat"]
                    else:
                        student_features = outputs["adapted_feat"]
                    if feature_projector is not None:
                        student_features = feature_projector(student_features)

                ctc_logits_fp32 = ctc_logits.float()
                auxiliary_logits_fp32 = auxiliary_logits_to_float(
                    auxiliary_logits
                )
                student_features_fp32 = (
                    {
                        name: features.float()
                        for name, features in student_features.items()
                    }
                    if isinstance(student_features, dict)
                    else student_features.float()
                )
                teacher_features_fp32 = (
                    teacher_features.float()
                    if teacher_features is not None
                    else None
                )
                teacher_logits_fp32 = (
                    teacher_logits.float() if teacher_logits is not None else None
                )

                with torch.cuda.amp.autocast(enabled=False):
                    loss_dict = multi_task_loss(
                        student_logits=ctc_logits_fp32,
                        auxiliary_logits=auxiliary_logits_fp32,
                        teacher_logits=teacher_logits_fp32,
                        student_features=student_features_fp32,
                        teacher_features=teacher_features_fp32,
                        gloss_ids=gloss_ids,
                        student_lengths=student_lengths,
                        teacher_lengths=teacher_lengths,
                        gloss_lengths=gloss_lengths,
                        c2st_loss=c2st_loss,
                        sequence_kd_targets=sequence_kd_targets,
                    )
                    add_hypersign_collaborative_loss(
                        loss_dict,
                        fused_logits=ctc_logits_fp32,
                        auxiliary_logits=auxiliary_logits_fp32,
                        valid_lengths=student_lengths,
                        weight=args.hypersign_uacd_weight,
                        confidence_temperature=(
                            args.hypersign_confidence_temperature
                        ),
                        distillation_temperature=(
                            args.hypersign_distill_temperature
                        ),
                    )
                    loss = loss_dict['total']

                if (batch_idx == 0
                        and current_feature_kd_weight > 0
                        and 'feature_kd' in loss_dict):
                    epoch_gradient_metrics = gradient_alignment_metrics(
                        loss_dict['ctc'],
                        loss_dict['feature_kd'],
                        feature_gradient_parameters,
                        loss_b_scale=current_feature_kd_weight,
                    )
                if (batch_idx == 0
                        and current_kd_weight > 0
                        and 'kd' in loss_dict
                        and args.kd_gradient_surgery == 'none'):
                    epoch_kd_gradient_metrics = gradient_alignment_metrics(
                        loss_dict['ctc'],
                        loss_dict['kd'],
                        model.encoder.parameters(),
                        loss_b_scale=current_kd_weight,
                    )
                if (batch_idx == 0
                        and current_self_kd_weight > 0
                        and 'self_kd' in loss_dict):
                    epoch_self_kd_gradient_metrics = gradient_alignment_metrics(
                        loss_dict['ctc'],
                        loss_dict['self_kd'],
                        model.encoder.parameters(),
                        loss_b_scale=current_self_kd_weight,
                    )
                if (batch_idx == 0
                        and current_sequence_kd_weight > 0
                        and 'sequence_kd' in loss_dict):
                    epoch_sequence_kd_gradient_metrics = gradient_alignment_metrics(
                        loss_dict['ctc'],
                        loss_dict['sequence_kd'],
                        model.encoder.parameters(),
                        loss_b_scale=current_sequence_kd_weight,
                    )

                accumulation_window_size = gradient_accumulation_window_size(
                    batch_idx,
                    total_batches=train_batches_per_epoch,
                    steps=args.accumulation_steps,
                )
                if (
                    args.kd_gradient_surgery == 'ctc_primary_pcgrad'
                    and current_kd_weight > 0
                    and 'kd' in loss_dict
                ):
                    pcgrad_metrics = ctc_primary_pcgrad_backward(
                        loss_dict['ctc'],
                        loss_dict['kd'],
                        trainable_parameters,
                        kd_weight=current_kd_weight,
                        accumulation_divisor=accumulation_window_size,
                        scaler=scaler,
                    )
                    epoch_pcgrad_batches += 1
                    epoch_pcgrad_conflicts += int(
                        pcgrad_metrics['conflict']
                    )
                    if epoch_kd_gradient_metrics is None:
                        epoch_kd_gradient_metrics = pcgrad_metrics
                else:
                    scaled_loss = loss / accumulation_window_size
                    scaler.scale(scaled_loss).backward()

                epoch_losses.append(loss.item())
                epoch_ctc_losses.append(loss_dict['ctc'].item())
                aux_ctc_val = loss_dict.get('aux_ctc', torch.tensor(0.0)).item()
                epoch_aux_ctc_losses.append(aux_ctc_val)
                aux_ctc_encoder_val = loss_dict.get(
                    'aux_ctc_encoder',
                    torch.tensor(0.0),
                ).item()
                aux_ctc_adapter_val = loss_dict.get(
                    'aux_ctc_adapter',
                    torch.tensor(0.0),
                ).item()
                c2st_val = loss_dict.get(
                    'c2st',
                    torch.tensor(0.0),
                ).item()
                epoch_aux_ctc_encoder_losses.append(aux_ctc_encoder_val)
                epoch_aux_ctc_adapter_losses.append(aux_ctc_adapter_val)
                part_ctc_values = [
                    loss_dict[f'aux_ctc_part_{part_name}'].item()
                    for part_name in HYPERSIGN_PART_NAMES
                    if f'aux_ctc_part_{part_name}' in loss_dict
                ]
                hypersign_part_ctc_val = (
                    float(np.mean(part_ctc_values))
                    if part_ctc_values
                    else 0.0
                )
                hypersign_uacd_val = loss_dict.get(
                    'hypersign_uacd',
                    torch.tensor(0.0),
                ).item()
                epoch_hypersign_part_ctc_losses.append(
                    hypersign_part_ctc_val
                )
                epoch_hypersign_uacd_losses.append(hypersign_uacd_val)
                epoch_c2st_losses.append(c2st_val)
                if (
                    args.c2st_type == 'full'
                    and c2st_decoder is not None
                ):
                    for name in epoch_c2st_diagnostics:
                        value = c2st_decoder.last_diagnostics.get(name)
                        if value is not None:
                            epoch_c2st_diagnostics[name].append(
                                float(value.item())
                            )
                kd_val = loss_dict.get('kd', torch.tensor(0.0)).item()
                epoch_kd_losses.append(kd_val)
                for name in CORRNET_KD_COMPONENT_NAMES:
                    component = loss_dict.get(f'kd_{name}')
                    if component is not None:
                        epoch_corrnet_kd_losses[name].append(component.item())
                self_kd_val = loss_dict.get(
                    'self_kd',
                    torch.tensor(0.0),
                ).item()
                epoch_self_kd_losses.append(self_kd_val)
                sequence_kd_val = loss_dict.get(
                    'sequence_kd',
                    torch.tensor(0.0),
                ).item()
                epoch_sequence_kd_losses.append(sequence_kd_val)
                if 'sequence_kd' in loss_dict:
                    sequence_diagnostics = (
                        multi_task_loss.sequence_kd_loss.last_diagnostics
                    )
                    epoch_sequence_kd_accepted += int(
                        sequence_diagnostics.get('accepted_samples', 0)
                    )
                    epoch_sequence_kd_rejected += int(
                        sequence_diagnostics.get('rejected_samples', 0)
                    )
                feature_kd_val = loss_dict.get('feature_kd', torch.tensor(0.0)).item()
                epoch_feature_kd_losses.append(feature_kd_val)
                hint_mse_val = loss_dict.get('feature_hint_mse', torch.tensor(0.0)).item()
                hint_sp_val = loss_dict.get('feature_hint_sp', torch.tensor(0.0)).item()
                epoch_feature_hint_mse_losses.append(hint_mse_val)
                epoch_feature_hint_sp_losses.append(hint_sp_val)
                for branch_name in epoch_branch_feature_kd_losses:
                    branch_value = loss_dict.get(
                        f'branch_feature_kd_{branch_name}',
                        torch.tensor(0.0),
                    ).item()
                    epoch_branch_feature_kd_losses[branch_name].append(branch_value)
                    branch_weight = loss_dict.get(
                        f'branch_feature_kd_weight_{branch_name}',
                    )
                    if branch_weight is not None:
                        epoch_branch_feature_kd_weights[branch_name].append(
                            branch_weight.item()
                        )

                reached_batch_limit = (
                    args.max_train_batches is not None
                    and (batch_idx + 1) >= args.max_train_batches
                )
                should_step = (
                    (batch_idx + 1) % args.accumulation_steps == 0
                    or (batch_idx + 1) == len(dataloader)
                    or reached_batch_limit
                )
                if should_step:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

                batch_checkpoint_due = (
                    args.batch_checkpoint_interval > 0
                    and should_step
                    and (batch_idx + 1) % args.batch_checkpoint_interval == 0
                )
                if batch_checkpoint_due:
                    batch_checkpoint_path = work_dir / 'batch_latest.pt'
                    batch_checkpoint_payload = {
                        'checkpoint_version': 4,
                        'checkpoint_scope': 'batch',
                        'epoch': epoch,
                        'epoch_index': epoch,
                        'next_batch_index': batch_idx + 1,
                        'epoch_start_data_order_generator_state': (
                            epoch_start_generator_state
                        ),
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': (
                            scheduler.state_dict()
                            if scheduler is not None
                            else None
                        ),
                        'scaler_state_dict': scaler.state_dict(),
                        'best_loss': best_loss,
                        'best_ctc_loss': best_ctc_loss,
                        'best_dev_wer': best_dev_wer,
                        'early_stopping_state_dict': (
                            early_stopping.state_dict()
                        ),
                        'random_state': capture_random_state(
                            data_order_generator
                        ),
                        'data_order_generator_state': (
                            data_order_generator.get_state()
                        ),
                        'epoch_statistics': {
                            'losses': epoch_losses,
                            'ctc_losses': epoch_ctc_losses,
                            'aux_ctc_losses': epoch_aux_ctc_losses,
                            'aux_ctc_encoder_losses': (
                                epoch_aux_ctc_encoder_losses
                            ),
                            'aux_ctc_adapter_losses': (
                                epoch_aux_ctc_adapter_losses
                            ),
                            'hypersign_part_ctc_losses': (
                                epoch_hypersign_part_ctc_losses
                            ),
                            'hypersign_uacd_losses': (
                                epoch_hypersign_uacd_losses
                            ),
                            'c2st_losses': epoch_c2st_losses,
                            'c2st_diagnostics': epoch_c2st_diagnostics,
                            'kd_losses': epoch_kd_losses,
                            'corrnet_kd_losses': epoch_corrnet_kd_losses,
                            'self_kd_losses': epoch_self_kd_losses,
                            'sequence_kd_losses': epoch_sequence_kd_losses,
                            'sequence_kd_accepted': epoch_sequence_kd_accepted,
                            'sequence_kd_rejected': epoch_sequence_kd_rejected,
                            'feature_kd_losses': epoch_feature_kd_losses,
                            'feature_hint_mse_losses': (
                                epoch_feature_hint_mse_losses
                            ),
                            'feature_hint_sp_losses': (
                                epoch_feature_hint_sp_losses
                            ),
                            'branch_feature_kd_losses': (
                                epoch_branch_feature_kd_losses
                            ),
                            'branch_feature_kd_weights': (
                                epoch_branch_feature_kd_weights
                            ),
                            'gradient_metrics': epoch_gradient_metrics,
                            'kd_gradient_metrics': (
                                epoch_kd_gradient_metrics
                            ),
                            'pcgrad_batches': epoch_pcgrad_batches,
                            'pcgrad_conflicts': epoch_pcgrad_conflicts,
                            'self_kd_gradient_metrics': (
                                epoch_self_kd_gradient_metrics
                            ),
                            'sequence_kd_gradient_metrics': (
                                epoch_sequence_kd_gradient_metrics
                            ),
                        },
                        'auxiliary_ctc_head_state_dict': (
                            auxiliary_ctc_head.state_dict()
                            if auxiliary_ctc_head is not None
                            else None
                        ),
                        'auxiliary_ctc_heads_state_dict': (
                            auxiliary_ctc_heads.state_dict()
                            if auxiliary_ctc_heads is not None
                            else None
                        ),
                        'c2st_decoder_state_dict': (
                            c2st_decoder.state_dict()
                            if c2st_decoder is not None
                            else None
                        ),
                        'c2st_module_state_dict': (
                            c2st_decoder.state_dict()
                            if c2st_decoder is not None
                            else None
                        ),
                        'feature_projector_state_dict': (
                            feature_projector.state_dict()
                            if feature_projector is not None
                            else None
                        ),
                        'feature_kd_module_state_dict': (
                            multi_task_loss.feature_kd_loss.state_dict()
                            if args.feature_kd_weight > 0
                            else None
                        ),
                        'run_metadata': run_metadata,
                    }
                    atomic_save_checkpoint(
                        batch_checkpoint_payload,
                        batch_checkpoint_path,
                    )
                    print(
                        "Updated batch resume checkpoint after "
                        f"epoch {epoch + 1}, batch {batch_idx + 1}: "
                        f"{batch_checkpoint_path}"
                    )

                if ((batch_idx + 1) % 10 == 0
                        or (batch_idx + 1) == len(dataloader)
                        or reached_batch_limit):
                    hint_detail = ""
                    if 'feature_hint_mse' in loss_dict:
                        hint_detail = (
                            f" | HintMSE: {hint_mse_val:.6f}"
                            f" | HintSP: {hint_sp_val:.6f}"
                        )
                    branch_detail = ""
                    if 'branch_feature_kd_joint' in loss_dict:
                        branch_detail = (
                            f" | BranchKD(j/b/m): "
                            f"{loss_dict['branch_feature_kd_joint'].item():.6f}/"
                            f"{loss_dict['branch_feature_kd_bone'].item():.6f}/"
                            f"{loss_dict['branch_feature_kd_motion'].item():.6f}"
                        )
                    if 'branch_feature_kd_weight_joint' in loss_dict:
                        branch_detail += (
                            f" | BranchWeight(j/b/m): "
                            f"{loss_dict['branch_feature_kd_weight_joint'].item():.4f}/"
                            f"{loss_dict['branch_feature_kd_weight_bone'].item():.4f}/"
                            f"{loss_dict['branch_feature_kd_weight_motion'].item():.4f}"
                        )
                    c2st_detail = ""
                    if (
                        args.c2st_type == 'full'
                        and c2st_decoder is not None
                    ):
                        diagnostics = c2st_decoder.last_diagnostics
                        c2st_detail = (
                            " | C2ST(c/v/kl): "
                            f"{diagnostics['chunk_cst'].item():.5f}/"
                            f"{diagnostics['video_cst'].item():.5f}/"
                            f"{diagnostics['consistency_kl'].item():.5f}"
                        )
                    corrnet_detail = ""
                    if 'kd_frame' in loss_dict:
                        corrnet_detail = (
                            " | CorrNetKD(frame/path/blank/peak/boundary): "
                            + "/".join(
                                f"{loss_dict[f'kd_{name}'].item():.6f}"
                                for name in CORRNET_KD_COMPONENT_NAMES
                            )
                        )
                    print(f"Epoch [{epoch+1:02d}/{args.epochs:02d}] "
                          f"Batch [{batch_idx+1:03d}/{len(dataloader):03d}] "
                          f"- CTC: {loss_dict['ctc'].item():.6f} "
                          f"| AuxCTC: {aux_ctc_val:.6f} "
                          f"(w={args.aux_ctc_weight:.6f}) "
                          f"| Aux2(enc/adapt): "
                          f"{aux_ctc_encoder_val:.6f}/"
                          f"{aux_ctc_adapter_val:.6f} "
                          f"(w={multi_task_loss.aux_ctc_weights['encoder']:.6f}/"
                          f"{multi_task_loss.aux_ctc_weights['adapter']:.6f}) "
                          f"| HyperSign(part/UACD): "
                          f"{hypersign_part_ctc_val:.6f}/"
                          f"{hypersign_uacd_val:.6f} "
                          f"(w={args.hypersign_part_ctc_weight:.6f}/"
                          f"{args.hypersign_uacd_weight:.6f}) "
                          f"| C2ST: {c2st_val:.6f} "
                          f"(w={args.c2st_weight:.6f}) "
                          f"| LogitsKD: {kd_val:.6f} "
                          f"(w={current_kd_weight:.6f}) "
                          f"{corrnet_detail} "
                          f"| SelfKD: {self_kd_val:.6f} "
                          f"(w={current_self_kd_weight:.6f}) "
                          f"| SequenceKD: {sequence_kd_val:.6f} "
                          f"(w={current_sequence_kd_weight:.6f}) "
                          f"| FeatureKD: {feature_kd_val:.6f} "
                          f"(w={current_feature_kd_weight:.6f})"
                          f"{hint_detail}{branch_detail}{c2st_detail} "
                          f"| Total: {loss.item():.6f}")
                if reached_batch_limit:
                    print(f"Reached --max_train_batches={args.max_train_batches}; ending epoch early.")
                    break

            mean_loss = np.mean(epoch_losses)
            mean_ctc = np.mean(epoch_ctc_losses)
            mean_aux_ctc = np.mean(epoch_aux_ctc_losses)
            mean_aux_ctc_encoder = np.mean(epoch_aux_ctc_encoder_losses)
            mean_aux_ctc_adapter = np.mean(epoch_aux_ctc_adapter_losses)
            mean_hypersign_part_ctc = np.mean(
                epoch_hypersign_part_ctc_losses
            )
            mean_hypersign_uacd = np.mean(epoch_hypersign_uacd_losses)
            mean_c2st = np.mean(epoch_c2st_losses)
            mean_c2st_diagnostics = {
                name: (float(np.mean(values)) if values else 0.0)
                for name, values in epoch_c2st_diagnostics.items()
            }
            mean_kd = np.mean(epoch_kd_losses)
            mean_corrnet_kd = {
                name: (float(np.mean(values)) if values else 0.0)
                for name, values in epoch_corrnet_kd_losses.items()
            }
            mean_self_kd = np.mean(epoch_self_kd_losses)
            mean_sequence_kd = np.mean(epoch_sequence_kd_losses)
            sequence_kd_total_samples = (
                epoch_sequence_kd_accepted + epoch_sequence_kd_rejected
            )
            sequence_kd_acceptance_rate = (
                epoch_sequence_kd_accepted / sequence_kd_total_samples
                if sequence_kd_total_samples
                else 0.0
            )
            mean_feature_kd = np.mean(epoch_feature_kd_losses)
            mean_feature_hint_mse = np.mean(epoch_feature_hint_mse_losses)
            mean_feature_hint_sp = np.mean(epoch_feature_hint_sp_losses)
            mean_branch_feature_kd = {
                name: np.mean(values)
                for name, values in epoch_branch_feature_kd_losses.items()
            }
            mean_branch_feature_kd_weights = {
                name: (np.mean(values) if values else 0.0)
                for name, values in epoch_branch_feature_kd_weights.items()
            }
            hint_detail = ""
            if args.feature_kd_loss == 'wlasl_hint' and args.feature_kd_weight > 0:
                hint_detail = (
                    f" | Avg HintMSE: {mean_feature_hint_mse:.6f}"
                    f" | Avg HintSP: {mean_feature_hint_sp:.6f}"
                )
            branch_detail = ""
            if args.feature_kd_loss in {
                'multi_branch_cosine',
                'multi_branch_mda',
                'multi_branch_quality_mda',
            }:
                branch_detail = (
                    f" | Avg BranchKD(j/b/m): "
                    f"{mean_branch_feature_kd['joint']:.6f}/"
                    f"{mean_branch_feature_kd['bone']:.6f}/"
                    f"{mean_branch_feature_kd['motion']:.6f}"
                )
                if args.feature_kd_loss == 'multi_branch_quality_mda':
                    branch_detail += (
                        " | Avg BranchWeight(j/b/m): "
                        f"{mean_branch_feature_kd_weights['joint']:.4f}/"
                        f"{mean_branch_feature_kd_weights['bone']:.4f}/"
                        f"{mean_branch_feature_kd_weights['motion']:.4f}"
                    )
            c2st_epoch_detail = ""
            if args.c2st_type == 'full' and args.c2st_weight > 0:
                c2st_epoch_detail = (
                    " | Avg C2ST(c/v/kl): "
                    f"{mean_c2st_diagnostics['chunk_cst']:.5f}/"
                    f"{mean_c2st_diagnostics['video_cst']:.5f}/"
                    f"{mean_c2st_diagnostics['consistency_kl']:.5f}"
                    " | Avg CalRisk(c/v): "
                    f"{mean_c2st_diagnostics['chunk_calibration_risk']:.5f}/"
                    f"{mean_c2st_diagnostics['video_calibration_risk']:.5f}"
                )
            corrnet_epoch_detail = ""
            if args.kd_type == 'corrnet_multilevel' and args.kd_weight > 0:
                corrnet_epoch_detail = (
                    " | Avg CorrNetKD(frame/path/blank/peak/boundary): "
                    + "/".join(
                        f"{mean_corrnet_kd[name]:.6f}"
                        for name in CORRNET_KD_COMPONENT_NAMES
                    )
                )
            print(f"Epoch [{epoch+1:02d}/{args.epochs:02d}] Finished | "
                  f"Avg CTC: {mean_ctc:.6f} "
                  f"| Avg AuxCTC: {mean_aux_ctc:.6f} "
                  f"(w={args.aux_ctc_weight:.6f}) "
                  f"| Avg Aux2(enc/adapt): "
                  f"{mean_aux_ctc_encoder:.6f}/"
                  f"{mean_aux_ctc_adapter:.6f} "
                  f"(w={multi_task_loss.aux_ctc_weights['encoder']:.6f}/"
                  f"{multi_task_loss.aux_ctc_weights['adapter']:.6f}) "
                  f"| Avg HyperSign(part/UACD): "
                  f"{mean_hypersign_part_ctc:.6f}/"
                  f"{mean_hypersign_uacd:.6f} "
                  f"(w={args.hypersign_part_ctc_weight:.6f}/"
                  f"{args.hypersign_uacd_weight:.6f}) "
                  f"| Avg C2ST: {mean_c2st:.6f} "
                  f"(w={args.c2st_weight:.6f}) "
                  f"| Avg LogitsKD: {mean_kd:.6f} "
                  f"(w={current_kd_weight:.6f}) "
                  f"{corrnet_epoch_detail} "
                  f"| Avg SelfKD: {mean_self_kd:.6f} "
                  f"(w={current_self_kd_weight:.6f}) "
                  f"| Avg SequenceKD: {mean_sequence_kd:.6f} "
                  f"(w={current_sequence_kd_weight:.6f}, "
                  f"accepted={sequence_kd_acceptance_rate:.1%}) "
                  f"| Avg FeatureKD: {mean_feature_kd:.6f} "
                  f"(w={current_feature_kd_weight:.6f})"
                  f"{hint_detail}{branch_detail}{c2st_epoch_detail} "
                  f"| Avg Total: {mean_loss:.6f}")
            if epoch_gradient_metrics is not None:
                print(
                    "FeatureKD gradient diagnostics (first batch) "
                    f"| CTCNorm: {epoch_gradient_metrics['ctc_norm']:.6e} "
                    f"| WeightedFeatureNorm: {epoch_gradient_metrics['feature_norm']:.6e} "
                    f"| Feature/CTC: "
                    f"{100.0 * epoch_gradient_metrics['weighted_feature_to_ctc_ratio']:.4f}% "
                    f"| GradCos: {epoch_gradient_metrics['cosine']:.6f}"
                )
            if epoch_kd_gradient_metrics is not None:
                if args.kd_gradient_surgery == 'ctc_primary_pcgrad':
                    conflict_rate = (
                        epoch_pcgrad_conflicts / epoch_pcgrad_batches
                        if epoch_pcgrad_batches
                        else 0.0
                    )
                    print(
                        "CTC-primary PCGrad diagnostics "
                        f"| FirstBatch CTCNorm: "
                        f"{epoch_kd_gradient_metrics['ctc_norm']:.6e} "
                        f"| WeightedKDNorm: "
                        f"{epoch_kd_gradient_metrics['feature_norm']:.6e} "
                        f"| KD/CTC: "
                        f"{100.0 * epoch_kd_gradient_metrics['weighted_feature_to_ctc_ratio']:.4f}% "
                        f"| GradCos(before/after): "
                        f"{epoch_kd_gradient_metrics['cosine_before']:.6f}/"
                        f"{epoch_kd_gradient_metrics['cosine_after']:.6f} "
                        f"| ConflictBatches: {epoch_pcgrad_conflicts}/"
                        f"{epoch_pcgrad_batches} ({conflict_rate:.1%})"
                    )
                else:
                    print(
                        "LogitsKD gradient diagnostics (first batch) "
                        f"| CTCNorm: {epoch_kd_gradient_metrics['ctc_norm']:.6e} "
                        f"| WeightedKDNorm: {epoch_kd_gradient_metrics['feature_norm']:.6e} "
                        f"| KD/CTC: "
                        f"{100.0 * epoch_kd_gradient_metrics['weighted_feature_to_ctc_ratio']:.4f}% "
                        f"| GradCos: {epoch_kd_gradient_metrics['cosine']:.6f}"
                    )
            if epoch_self_kd_gradient_metrics is not None:
                print(
                    "SelfKD gradient diagnostics (first batch) "
                    f"| CTCNorm: {epoch_self_kd_gradient_metrics['ctc_norm']:.6e} "
                    f"| WeightedSelfKDNorm: {epoch_self_kd_gradient_metrics['feature_norm']:.6e} "
                    f"| SelfKD/CTC: "
                    f"{100.0 * epoch_self_kd_gradient_metrics['weighted_feature_to_ctc_ratio']:.4f}% "
                    f"| GradCos: {epoch_self_kd_gradient_metrics['cosine']:.6f}"
                )
            if epoch_sequence_kd_gradient_metrics is not None:
                print(
                    "SequenceKD gradient diagnostics (first batch) "
                    f"| CTCNorm: {epoch_sequence_kd_gradient_metrics['ctc_norm']:.6e} "
                    f"| WeightedSequenceKDNorm: "
                    f"{epoch_sequence_kd_gradient_metrics['feature_norm']:.6e} "
                    f"| SequenceKD/CTC: "
                    f"{100.0 * epoch_sequence_kd_gradient_metrics['weighted_feature_to_ctc_ratio']:.4f}% "
                    f"| GradCos: {epoch_sequence_kd_gradient_metrics['cosine']:.6f}"
                )

            dev_metrics = None
            c2st_dev_metrics = None
            dev_metrics_by_decoder = None
            stop_training = False
            if (dev_dataloader is not None
                    and should_run_dev_evaluation(
                        epoch_number=epoch + 1,
                        total_epochs=args.epochs,
                        interval=args.eval_interval,
                    )):
                print(f"Starting periodic dev evaluation at epoch {epoch + 1}...")
                dual_dev_evaluation = (
                    args.c2st_type == 'full'
                    and c2st_decoder is not None
                )
                dev_evaluation_result = evaluate_model(
                    model=model,
                    dataloader=dev_dataloader,
                    device=device,
                    id_to_gloss=dev_id_to_gloss,
                    fp16=args.fp16,
                    show_progress=True,
                    description=f"Dev epoch {epoch + 1}",
                    skeleton_layout=args.skeleton_layout,
                    decoder=(
                        'dual'
                        if dual_dev_evaluation
                        else 'greedy'
                    ),
                    decoder_options=(
                        {
                            'beam_width': max(
                                1,
                                args.c2st_calibration_beam_width,
                            ),
                            'token_top_k': (
                                args.c2st_calibration_token_top_k
                            ),
                        }
                        if dual_dev_evaluation
                        else None
                    ),
                    c2st_transducer=(
                        c2st_decoder
                        if dual_dev_evaluation
                        else None
                    ),
                )
                dev_metrics, c2st_dev_metrics = select_primary_dev_metrics(
                    dev_evaluation_result
                )
                dev_metrics_by_decoder = {'ctc': dev_metrics}
                if c2st_dev_metrics is not None:
                    dev_metrics_by_decoder['c2st'] = c2st_dev_metrics
                atomic_write_json(
                    work_dir / f'dev_metrics_epoch_{epoch + 1}.json',
                    {
                        'epoch': epoch + 1,
                        **dev_metrics_by_decoder,
                    },
                )
                print(
                    f"Dev epoch {epoch + 1} | CTC greedy WER: "
                    f"{dev_metrics['wer']:.4f}% "
                    f"| BLEU-4: {dev_metrics['bleu_4']:.4f} "
                    f"| ROUGE-L: {dev_metrics['rouge_l']:.4f}%"
                )
                if c2st_dev_metrics is not None:
                    print(
                        f"Dev epoch {epoch + 1} | C2ST beam WER: "
                        f"{c2st_dev_metrics['wer']:.4f}% "
                        f"| BLEU-4: {c2st_dev_metrics['bleu_4']:.4f} "
                        f"| ROUGE-L: "
                        f"{c2st_dev_metrics['rouge_l']:.4f}%"
                    )
                best_dev_wer, dev_best_updated = update_best_dev_checkpoint(
                    model=model,
                    metrics=dev_metrics,
                    best_wer=best_dev_wer,
                    work_dir=work_dir,
                    epoch_number=epoch + 1,
                    c2st_module=(
                        c2st_decoder
                        if args.c2st_type == 'full'
                        else None
                    ),
                )
                if dev_best_updated:
                    print(
                        "Updated dev-WER best model "
                        f"(WER: {best_dev_wer:.4f}%) at: "
                        f"{work_dir / 'best_model_by_dev_wer.pt'}"
                    )
                if scheduler is not None:
                    previous_lrs = [group['lr'] for group in optimizer.param_groups]
                    scheduler.step(dev_metrics['wer'])
                    current_lrs = [group['lr'] for group in optimizer.param_groups]
                    if current_lrs != previous_lrs:
                        print(
                            "Reduced learning rates after dev plateau: "
                            + ", ".join(
                                f"{group['name']}={group['lr']:.3e}"
                                for group in optimizer.param_groups
                            )
                        )
                stop_training = early_stopping.step(
                    dev_metrics['wer'],
                    epoch_number=epoch + 1,
                )
                if stop_training:
                    print(
                        "Early stopping requested: dev WER did not improve by "
                        f"{args.early_stopping_min_delta:g} for "
                        f"{early_stopping.bad_evaluations} evaluations."
                    )

            checkpoint_path = work_dir / f"epoch_{epoch+1}_loss_{mean_loss:.4f}.pt"
            checkpoint_best_loss = min(best_loss, float(mean_loss))
            checkpoint_best_ctc_loss = min(best_ctc_loss, float(mean_ctc))
            checkpoint_payload = make_weights_only_safe({
                'checkpoint_version': 3,
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': (
                    scheduler.state_dict() if scheduler is not None else None
                ),
                'scaler_state_dict': scaler.state_dict(),
                'best_loss': checkpoint_best_loss,
                'best_ctc_loss': checkpoint_best_ctc_loss,
                'best_dev_wer': best_dev_wer,
                'early_stopping_state_dict': early_stopping.state_dict(),
                'random_state': capture_random_state(data_order_generator),
                'data_order_generator_state': data_order_generator.get_state(),
                'loss': mean_loss,
                'ctc_loss': mean_ctc,
                'aux_ctc_loss': mean_aux_ctc,
                'aux_ctc_encoder_loss': mean_aux_ctc_encoder,
                'aux_ctc_adapter_loss': mean_aux_ctc_adapter,
                'hypersign_part_ctc_loss': mean_hypersign_part_ctc,
                'hypersign_uacd_loss': mean_hypersign_uacd,
                'aux_ctc_scale': current_aux_ctc_scale,
                'c2st_loss': mean_c2st,
                'c2st_diagnostics': mean_c2st_diagnostics,
                'kd_loss': mean_kd,
                'corrnet_kd_losses': mean_corrnet_kd,
                'kd_weight': current_kd_weight,
                'kd_gradient_surgery': args.kd_gradient_surgery,
                'pcgrad_batches': epoch_pcgrad_batches,
                'pcgrad_conflicts': epoch_pcgrad_conflicts,
                'self_kd_loss': mean_self_kd,
                'self_kd_weight': current_self_kd_weight,
                'sequence_kd_loss': mean_sequence_kd,
                'sequence_kd_weight': current_sequence_kd_weight,
                'sequence_kd_accepted': epoch_sequence_kd_accepted,
                'sequence_kd_rejected': epoch_sequence_kd_rejected,
                'feature_kd_loss': mean_feature_kd,
                'feature_hint_mse_loss': mean_feature_hint_mse,
                'feature_hint_sp_loss': mean_feature_hint_sp,
                'branch_feature_kd_losses': mean_branch_feature_kd,
                'branch_feature_kd_weights': mean_branch_feature_kd_weights,
                'feature_kd_weight': current_feature_kd_weight,
                'auxiliary_ctc_head_state_dict': (
                    auxiliary_ctc_head.state_dict()
                    if auxiliary_ctc_head is not None
                    else None
                ),
                'auxiliary_ctc_heads_state_dict': (
                    auxiliary_ctc_heads.state_dict()
                    if auxiliary_ctc_heads is not None
                    else None
                ),
                'c2st_decoder_state_dict': (
                    c2st_decoder.state_dict()
                    if c2st_decoder is not None
                    else None
                ),
                'c2st_module_state_dict': (
                    c2st_decoder.state_dict()
                    if c2st_decoder is not None
                    else None
                ),
                'feature_projector_state_dict': (
                    feature_projector.state_dict()
                    if feature_projector is not None
                    else None
                ),
                'feature_kd_module_state_dict': (
                    multi_task_loss.feature_kd_loss.state_dict()
                    if args.feature_kd_weight > 0
                    else None
                ),
                'feature_gradient_metrics': epoch_gradient_metrics,
                'kd_gradient_metrics': epoch_kd_gradient_metrics,
                'self_kd_gradient_metrics': epoch_self_kd_gradient_metrics,
                'sequence_kd_gradient_metrics': (
                    epoch_sequence_kd_gradient_metrics
                ),
                'dev_metrics': dev_metrics,
                'dev_metrics_by_decoder': dev_metrics_by_decoder,
                'run_metadata': run_metadata,
            })
            torch.save(checkpoint_payload, checkpoint_path)
            print(f"已保存 Checkpoint 至: {checkpoint_path}")

            best_loss = checkpoint_best_loss
            best_ctc_loss, ctc_loss_improved = update_best_ctc_loss(
                current_ctc_loss=mean_ctc,
                best_ctc_loss=best_ctc_loss,
            )
            if ctc_loss_improved:
                best_path = work_dir / "best_model.pt"
                torch.save(model.state_dict(), best_path)
                if feature_projector is not None:
                    torch.save(
                        feature_projector.state_dict(),
                        work_dir / "best_feature_projector.pt",
                    )
                if args.feature_kd_weight > 0:
                    torch.save(
                        multi_task_loss.feature_kd_loss.state_dict(),
                        work_dir / "best_feature_kd_module.pt",
                    )
                if auxiliary_ctc_head is not None:
                    torch.save(
                        auxiliary_ctc_head.state_dict(),
                        work_dir / "best_auxiliary_ctc_head.pt",
                    )
                if auxiliary_ctc_heads is not None:
                    torch.save(
                        auxiliary_ctc_heads.state_dict(),
                        work_dir / "best_auxiliary_ctc_heads.pt",
                    )
                if c2st_decoder is not None:
                    torch.save(
                        c2st_decoder.state_dict(),
                        work_dir / "best_c2st_decoder.pt",
                    )
                print(
                    "更新回退最佳模型 "
                    f"(Best CTC Loss: {best_ctc_loss:.6f}) 并保存至: {best_path}"
                )
            if stop_training:
                print(
                    f"Stopped training at epoch {epoch + 1}; "
                    f"best dev WER: {best_dev_wer:.4f}%."
                )
                break


if __name__ == '__main__':
    main()
