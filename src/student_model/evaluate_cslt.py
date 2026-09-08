#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import argparse
import copy
from datetime import datetime
import numpy as np
from pathlib import Path

# 路径修复
CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import torch

import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.architecture.four_part_stgcn import (
    FourPartMultiStreamSTGCN,
    FourPartStreamSTGCN,
)
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.c2st import C2STContextualTransducer
from src.student_model.evaluation.ctc_decoder import (
    NGramLanguageModel,
    ctc_prefix_beam_decode,
)


import json
from src.student_model.evaluation import cslt_metrics


def resolve_checkpoint_path(work_dir, checkpoint_name=None):
    """Resolve an explicit checkpoint or prefer the best dev-WER model."""
    work_dir = Path(work_dir)
    if checkpoint_name:
        explicit_path = Path(checkpoint_name)
        return (
            explicit_path
            if explicit_path.is_absolute()
            else work_dir / explicit_path
        )
    candidates = (
        work_dir / 'best_model_by_dev_wer.pt',
        work_dir / 'best_model.pt',
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def resolve_skeleton_config(
    requested_layout,
    requested_dir=None,
    requested_hand42_dir=None,
    run_metadata=None,
):
    """Resolve input layout and data root with run metadata as auto fallback."""
    run_metadata = run_metadata or {}
    valid_layouts = {'auto', 'hand42', 'holistic77'}
    if requested_layout not in valid_layouts:
        raise ValueError(f"Unsupported skeleton layout: {requested_layout}")
    if requested_layout == 'auto':
        layout = run_metadata.get('skeleton_layout', 'hand42')
    else:
        layout = requested_layout
    if layout not in {'hand42', 'holistic77'}:
        raise ValueError(f"Invalid skeleton layout in run metadata: {layout}")
    skeleton_dir = (
        requested_dir
        if requested_dir is not None
        else run_metadata.get('skeleton_dir')
    )
    hand42_skeleton_dir = (
        requested_hand42_dir
        if requested_hand42_dir is not None
        else run_metadata.get('hand42_skeleton_dir')
    )
    if hand42_skeleton_dir is not None and layout != 'holistic77':
        raise ValueError('hand42 skeleton overlay requires holistic77 layout')
    return {
        'layout': layout,
        'skeleton_dir': skeleton_dir,
        'hand42_skeleton_dir': hand42_skeleton_dir,
        'expected_num_points': 77 if layout == 'holistic77' else 42,
    }


def set_holistic77_residual_scale(model, scale):
    """Apply one inference-time residual scale to every four-part stream."""
    scale = float(scale)
    if not np.isfinite(scale) or scale < 0:
        raise ValueError('residual scale must be finite and non-negative')
    matched = 0
    for module in model.modules():
        if isinstance(module, FourPartStreamSTGCN):
            module.residual_scale = scale
            matched += 1
    return matched


def resolve_temporal_adapter_config(
    requested_type,
    checkpoint_state=None,
    run_metadata=None,
    requested_dropout=None,
    requested_bottleneck=None,
):
    """Resolve adapter shape from checkpoint keys, with metadata as fallback."""
    valid_types = {'auto', 'legacy', 'residual_multiscale'}
    if requested_type not in valid_types:
        raise ValueError(f"Unsupported temporal adapter: {requested_type}")

    checkpoint_state = checkpoint_state or {}
    run_metadata = run_metadata or {}
    checkpoint_is_residual = any(
        key.startswith('temporal_adapter.blocks.')
        or key.startswith('temporal_adapter.input_projection.')
        for key in checkpoint_state
    )
    metadata_type = run_metadata.get('temporal_adapter_type')
    if requested_type == 'auto':
        if checkpoint_state:
            adapter_type = (
                'residual_multiscale' if checkpoint_is_residual else 'legacy'
            )
        elif metadata_type in valid_types - {'auto'}:
            adapter_type = metadata_type
        else:
            adapter_type = 'legacy'
    else:
        adapter_type = requested_type

    bottleneck_channels = requested_bottleneck
    if bottleneck_channels is None and adapter_type == 'residual_multiscale':
        bottleneck_key = 'temporal_adapter.blocks.0.pointwise_in.weight'
        if bottleneck_key in checkpoint_state:
            bottleneck_channels = int(checkpoint_state[bottleneck_key].shape[0])
    if bottleneck_channels is None:
        bottleneck_channels = int(
            run_metadata.get('temporal_adapter_bottleneck_channels', 256)
        )

    dropout = requested_dropout
    if dropout is None:
        dropout = float(run_metadata.get('temporal_adapter_dropout', 0.1))

    if bottleneck_channels <= 0:
        raise ValueError('temporal adapter bottleneck must be positive')
    if not 0 <= dropout < 1:
        raise ValueError('temporal adapter dropout must be in [0, 1)')
    return {
        'type': adapter_type,
        'bottleneck_channels': bottleneck_channels,
        'dropout': dropout,
    }


def resolve_mphf_lite_config(checkpoint_state=None, run_metadata=None):
    """Auto-detect MPHF-Lite shape from model weights and metadata."""
    checkpoint_state = checkpoint_state or {}
    run_metadata = run_metadata or {}
    projection_key = 'mphf_lite.input_projection.weight'
    checkpoint_enabled = projection_key in checkpoint_state
    metadata_enabled = bool(run_metadata.get('mphf_lite_enabled', False))
    enabled = checkpoint_enabled or metadata_enabled
    if checkpoint_enabled:
        bottleneck_dim = int(checkpoint_state[projection_key].shape[0])
    else:
        bottleneck_dim = int(run_metadata.get('mphf_lite_bottleneck_dim', 96))
    part_dropout = float(run_metadata.get('mphf_lite_part_dropout', 0.1))
    if bottleneck_dim <= 0:
        raise ValueError('MPHF-Lite bottleneck must be positive')
    if not 0 <= part_dropout < 1:
        raise ValueError('MPHF-Lite part dropout must be in [0, 1)')
    return {
        'enabled': enabled,
        'bottleneck_dim': bottleneck_dim,
        'part_dropout': part_dropout,
    }


def extract_c2st_state_dict(checkpoint):
    """Extract a full-C2ST sidecar state from new, legacy, or raw payloads."""
    if not isinstance(checkpoint, dict):
        raise ValueError("C2ST checkpoint must contain a state dictionary")
    for key in (
        'c2st_module_state_dict',
        'c2st_decoder_state_dict',
        'state_dict',
    ):
        state_dict = checkpoint.get(key)
        if isinstance(state_dict, dict):
            return state_dict
    if checkpoint and all(
        isinstance(key, str) and torch.is_tensor(value)
        for key, value in checkpoint.items()
    ):
        return checkpoint
    raise ValueError("checkpoint does not contain a C2ST state dictionary")


def build_c2st_transducer(*, run_metadata, state_dict, device):
    """Reconstruct the full C2ST module exactly from run metadata."""
    run_metadata = dict(run_metadata or {})
    if run_metadata.get('c2st_type') != 'full':
        raise ValueError(
            "run metadata does not describe a full C2ST transducer"
        )
    transducer = C2STContextualTransducer(
        local_visual_dim=768,
        global_visual_dim=1024,
        num_classes=2005,
        blank_id=2004,
        d_model=int(run_metadata.get('c2st_d_model', 256)),
        language_num_layers=int(
            run_metadata.get('c2st_language_num_layers', 2)
        ),
        dropout=float(run_metadata.get('c2st_dropout', 0.1)),
        consistency_weight=float(
            run_metadata.get('c2st_consistency_weight', 1.0)
        ),
        sequence_calibration_weight=float(
            run_metadata.get('c2st_sequence_calibration_weight', 1.0)
        ),
        calibration_beam_width=int(
            run_metadata.get('c2st_calibration_beam_width', 4)
        ),
        calibration_token_top_k=int(
            run_metadata.get('c2st_calibration_token_top_k', 4)
        ),
        max_target_length=int(
            run_metadata.get('c2st_max_target_length', 64)
        ),
        gloss_token_min_id=int(
            run_metadata.get('c2st_gloss_token_min_id', 4)
        ),
    )
    transducer.load_state_dict(state_dict, strict=True)
    return transducer.to(device).eval()


def prepare_evaluation_input(batch, device, skeleton_layout="hand42"):
    """Prepare student inputs without depending on training-only teacher data."""
    joints = batch["joints"]
    bones = batch["bones"]
    motion = batch["motion"]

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

    return (
        joints_split,
        bones_split,
        motion_split,
        batch["input_lengths"].to(device),
        batch["gloss_ids"].to(device),
        batch["gloss_lengths"].to(device),
    )


class FrameLogitEnsemble(nn.Module):
    """Combine compatible CTC models using weighted frame log-probabilities."""

    def __init__(self, models, weights=None):
        super().__init__()
        models = list(models)
        if len(models) < 2:
            raise ValueError("frame-logit ensemble requires at least two models")
        if weights is None:
            weights = [1.0] * len(models)
        if len(weights) != len(models):
            raise ValueError("frame-logit ensemble requires one weight per model")

        weight_tensor = torch.as_tensor(weights, dtype=torch.float32)
        if weight_tensor.ndim != 1:
            raise ValueError("ensemble weights must be a one-dimensional list")
        if not torch.isfinite(weight_tensor).all():
            raise ValueError("ensemble weights must be finite")
        if (weight_tensor < 0).any():
            raise ValueError("ensemble weights must be non-negative")
        if float(weight_tensor.sum()) <= 0:
            raise ValueError("at least one ensemble weight must be positive")

        self.models = nn.ModuleList(models)
        self.register_buffer(
            "weights",
            weight_tensor / weight_tensor.sum(),
        )

    def forward(self, joints, bones, motion):
        combined = None
        expected_shape = None
        for index, member in enumerate(self.models):
            outputs = member(joints=joints, bones=bones, motion=motion)
            if "ctc_logits" not in outputs:
                raise ValueError(
                    f"ensemble member {index} did not return ctc_logits"
                )
            logits = outputs["ctc_logits"]
            if expected_shape is None:
                expected_shape = tuple(logits.shape)
            elif tuple(logits.shape) != expected_shape:
                raise ValueError(
                    "ensemble member CTC logit shapes do not match: "
                    f"{tuple(logits.shape)} != {expected_shape}"
                )
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            weighted = self.weights[index] * log_probs
            combined = weighted if combined is None else combined + weighted
        return {"ctc_logits": combined}


def calibrate_ctc_logits(
    logits,
    *,
    blank_id=2004,
    temperature=1.0,
    blank_bias=0.0,
):
    """Apply decode-time temperature scaling and a blank-class bias."""
    temperature = float(temperature)
    blank_bias = float(blank_bias)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("CTC temperature must be finite and positive")
    if not np.isfinite(blank_bias):
        raise ValueError("CTC blank bias must be finite")
    if not 0 <= int(blank_id) < logits.size(-1):
        raise ValueError("CTC blank ID is outside the class dimension")
    calibrated = logits.float() / temperature
    calibrated[..., int(blank_id)] += blank_bias
    return calibrated


def ctc_greedy_decode(ctc_logits, input_lengths, blank_id=2004):
    """
    CTC 贪婪解码算法。
    ctc_logits: [B, T_out, num_classes] 的 Tensor。
    input_lengths: [B] 的 Tensor，下采样之前的时序长度。
    """
    # 按照 CTC Argmax 原理，直接取每个时间步概率最大的类别
    predictions = torch.argmax(ctc_logits, dim=-1)  # [B, T_out]
    
    decoded_sentences = []
    
    for i in range(predictions.size(0)):
        seq_len = (input_lengths[i].item() - 1) // 4 + 1
        pred_seq = predictions[i, :seq_len].tolist()
        
        # 去除连续重复的元素并去除 blank
        decoded = []
        prev = None
        for val in pred_seq:
            if val != prev:
                if val != blank_id:
                    decoded.append(val)
                prev = val
        decoded_sentences.append(decoded)
        
    return decoded_sentences


def evaluate_model(model, dataloader, device, id_to_gloss, fp16=False,
                   show_progress=True, description="Evaluating",
                   decoder="greedy", decoder_options=None,
                   skeleton_layout="hand42", c2st_transducer=None,
                   ctc_temperature=1.0, ctc_blank_bias=0.0):
    """Evaluate an in-memory CSLT model and restore its previous mode."""
    was_training = model.training
    model.eval()
    all_references_ids = []
    all_references_words = []
    hypothesis_keys = ("ctc", "c2st") if decoder == "dual" else ("primary",)
    all_hypotheses_ids = {key: [] for key in hypothesis_keys}
    all_hypotheses_words = {key: [] for key in hypothesis_keys}
    iterator = tqdm(dataloader, desc=description) if show_progress else dataloader
    decoder_options = dict(decoder_options or {})
    if decoder not in {"greedy", "beam", "c2st", "dual"}:
        raise ValueError(f"Unsupported decoder: {decoder}")
    if decoder in {"c2st", "dual"} and c2st_transducer is None:
        raise ValueError(
            "c2st_transducer is required for C2ST/dual decoding"
        )
    c2st_was_training = (
        c2st_transducer.training
        if c2st_transducer is not None
        else None
    )
    if c2st_transducer is not None:
        c2st_transducer.eval()

    try:
        with torch.no_grad():
            for batch in iterator:
                joints, bones, motion, input_lengths, gloss_ids, gloss_lengths = (
                    prepare_evaluation_input(
                        batch,
                        device,
                        skeleton_layout=skeleton_layout,
                    )
                )
                with torch.amp.autocast(device_type="cuda", enabled=fp16):
                    outputs = model(joints=joints, bones=bones, motion=motion)
                    ctc_logits = outputs["ctc_logits"]
                    if decoder in {"greedy", "beam", "dual"}:
                        ctc_logits = calibrate_ctc_logits(
                            ctc_logits,
                            blank_id=2004,
                            temperature=ctc_temperature,
                            blank_bias=ctc_blank_bias,
                        )

                decoded_by_key = {}
                if decoder in {"c2st", "dual"}:
                    student_lengths = (input_lengths - 1) // 4 + 1
                    with torch.amp.autocast(
                        device_type="cuda",
                        enabled=fp16,
                    ):
                        c2st_predictions = c2st_transducer.decode(
                            local_features=outputs["encoder_feat"],
                            global_features=outputs["adapted_feat"],
                            visual_lengths=student_lengths,
                            **decoder_options,
                        )
                    decoded_by_key[
                        "c2st" if decoder == "dual" else "primary"
                    ] = c2st_predictions
                if decoder in {"greedy", "dual"}:
                    ctc_predictions = ctc_greedy_decode(
                        ctc_logits,
                        input_lengths,
                        blank_id=2004,
                    )
                    decoded_by_key[
                        "ctc" if decoder == "dual" else "primary"
                    ] = ctc_predictions
                elif decoder == "beam":
                    beam_predictions = []
                    logits_cpu = ctc_logits.detach().float().cpu()
                    for sample_index in range(logits_cpu.size(0)):
                        valid_steps = (int(input_lengths[sample_index].item()) - 1) // 4 + 1
                        beam_predictions.append(
                            ctc_prefix_beam_decode(
                                logits_cpu[sample_index, :valid_steps],
                                blank_id=2004,
                                **decoder_options,
                            )
                        )
                    decoded_by_key["primary"] = beam_predictions

                for index in range(gloss_ids.size(0)):
                    true_len = gloss_lengths[index].item()
                    true_seq = gloss_ids[index, :true_len].tolist()
                    true_words = [id_to_gloss.get(value, "<UNK>") for value in true_seq]
                    all_references_ids.append(true_seq)
                    all_references_words.append(true_words)
                    for key, predictions in decoded_by_key.items():
                        pred_seq = predictions[index]
                        pred_words = [
                            id_to_gloss.get(value, "<UNK>")
                            for value in pred_seq
                        ]
                        all_hypotheses_ids[key].append(pred_seq)
                        all_hypotheses_words[key].append(pred_words)
    finally:
        model.train(was_training)
        if c2st_transducer is not None:
            c2st_transducer.train(c2st_was_training)

    def metrics_for(key):
        return {
            "wer": cslt_metrics.calculate_wer(
                all_references_ids,
                all_hypotheses_ids[key],
            ),
            "bleu_4": cslt_metrics.calculate_corpus_bleu(
                all_references_words,
                all_hypotheses_words[key],
            ),
            "rouge_l": cslt_metrics.calculate_corpus_rouge_l(
                all_references_words,
                all_hypotheses_words[key],
            ),
            "num_sentences": len(all_references_ids),
        }

    if decoder == "dual":
        return {
            "ctc": metrics_for("ctc"),
            "c2st": metrics_for("c2st"),
        }
    return metrics_for("primary")


def main():
    # Windows 编码修复，防止在 GBK 控制台打印 UTF-8 时报错，并开启行缓冲确保实时输出
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', line_buffering=True)

    parser = argparse.ArgumentParser(description="CSLT Model Evaluation Script (WER, BLEU, ROUGE)")

    
    # 路径与控制参数
    parser.add_argument('--global_index_path', type=str, default='data/csl_daily/vocabularies/global_index.json',
                        help='Data global index path')
    parser.add_argument(
        '--skeleton_layout',
        choices=('auto', 'hand42', 'holistic77'),
        default='auto',
        help='Skeleton layout; auto reads run metadata (default: auto)',
    )
    parser.add_argument(
        '--skeleton_dir',
        type=str,
        default=None,
        help='Optional skeleton directory overriding run metadata/index paths',
    )
    parser.add_argument(
        '--hand42_skeleton_dir',
        type=str,
        default=None,
        help='For holistic77, overlay nodes 9:51 from matching hand42 files',
    )
    parser.add_argument('--gloss_vocab_path', type=str, default='data/csl_daily/vocabularies/gloss_vocab.json',
                        help='Gloss vocabulary JSON path')
    parser.add_argument('--work_dir', type=str, default='work_dir/CSL',
                        help='Directory where the best model and logs are saved')
    parser.add_argument(
        '--checkpoint_name',
        type=str,
        default=None,
        help=(
            'Checkpoint inside work_dir; default prefers '
            'best_model_by_dev_wer.pt then best_model.pt'
        ),
    )
    parser.add_argument(
        '--ensemble_checkpoint',
        action='append',
        default=[],
        help=(
            'Checkpoint path to include in a frame-logit ensemble. Repeat '
            'the option for each model; requires at least two checkpoints.'
        ),
    )
    parser.add_argument(
        '--ensemble_weight',
        action='append',
        type=float,
        default=None,
        help=(
            'Optional non-negative ensemble weight. Repeat once per '
            '--ensemble_checkpoint; defaults to uniform weights.'
        ),
    )
    parser.add_argument('--subset', type=str, default='dev', choices=['train', 'dev', 'test'],
                        help='Dataset subset to evaluate on (default: dev)')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for evaluation (default: 8)')
    parser.add_argument('--num_workers', type=int, default=2,
                        help='Number of workers for data loading')
    parser.add_argument('--fp16', action='store_true', default=False,
                        help='Enable mixed precision inference (AMP)')
    parser.add_argument('--random_init', action='store_true', default=False,
                        help='Evaluate on randomly initialized model weights (no pretrained or trained weights)')
    parser.add_argument(
        '--temporal_adapter',
        choices=('auto', 'legacy', 'residual_multiscale'),
        default='auto',
        help='Temporal adapter; auto detects it from the checkpoint (default: auto)',
    )
    parser.add_argument(
        '--temporal_adapter_dropout',
        type=float,
        default=None,
        help='Override residual adapter dropout stored in run metadata',
    )
    parser.add_argument(
        '--temporal_adapter_bottleneck',
        type=int,
        default=None,
        help='Override residual adapter bottleneck channels',
    )
    parser.add_argument('--decoder', choices=('greedy', 'beam', 'c2st'), default='greedy',
                        help='Decoding strategy: CTC greedy/beam or full C2ST')
    parser.add_argument('--beam_width', type=int, default=10,
                        help='Prefix beam width when --decoder beam (default: 10)')
    parser.add_argument('--beam_token_top_k', type=int, default=25,
                        help='Candidate classes per frame for beam decoding (default: 25)')
    parser.add_argument('--lm_order', type=int, default=2,
                        help='Gloss n-gram order trained from the train split (default: 2)')
    parser.add_argument('--lm_alpha', type=float, default=0.1,
                        help='Additive smoothing for the gloss n-gram LM (default: 0.1)')
    parser.add_argument('--lm_weight', type=float, default=0.0,
                        help='Language-model score weight; 0 disables LM (default: 0)')
    parser.add_argument('--word_bonus', type=float, default=0.0,
                        help='Score added for each emitted gloss during beam search')
    parser.add_argument(
        '--ctc_temperature',
        type=float,
        default=1.0,
        help='Decode-time CTC temperature scaling (default: 1.0)',
    )
    parser.add_argument(
        '--ctc_blank_bias',
        type=float,
        default=0.0,
        help='Bias added to the CTC blank score before decoding',
    )
    parser.add_argument(
        '--residual_scale',
        type=float,
        default=1.0,
        help='Inference-time body/face residual multiplier (default: 1.0)',
    )
    parser.add_argument(
        '--c2st_checkpoint',
        type=str,
        default=None,
        help=(
            'Full C2ST sidecar checkpoint; default uses the embedded epoch '
            'state or the matching best sidecar in work_dir'
        ),
    )
    parser.add_argument(
        '--c2st_max_output_length',
        type=int,
        default=None,
        help='Optional maximum emitted glosses for --decoder c2st',
    )
    
    args = parser.parse_args()
    if args.beam_width <= 0:
        raise ValueError('--beam_width must be positive')
    if args.beam_token_top_k <= 0:
        raise ValueError('--beam_token_top_k must be positive')
    if args.lm_order <= 0:
        raise ValueError('--lm_order must be positive')
    if args.lm_alpha <= 0:
        raise ValueError('--lm_alpha must be positive')
    if args.lm_weight < 0:
        raise ValueError('--lm_weight must be non-negative')
    if not np.isfinite(args.ctc_temperature) or args.ctc_temperature <= 0:
        raise ValueError('--ctc_temperature must be finite and positive')
    if not np.isfinite(args.ctc_blank_bias):
        raise ValueError('--ctc_blank_bias must be finite')
    if not np.isfinite(args.residual_scale) or args.residual_scale < 0:
        raise ValueError('--residual_scale must be finite and non-negative')
    if (
        args.c2st_max_output_length is not None
        and args.c2st_max_output_length <= 0
    ):
        raise ValueError('--c2st_max_output_length must be positive')
    if (args.temporal_adapter_dropout is not None
            and not 0 <= args.temporal_adapter_dropout < 1):
        raise ValueError('--temporal_adapter_dropout must be in [0, 1)')
    if (args.temporal_adapter_bottleneck is not None
            and args.temporal_adapter_bottleneck <= 0):
        raise ValueError('--temporal_adapter_bottleneck must be positive')
    if args.ensemble_checkpoint:
        if len(args.ensemble_checkpoint) < 2:
            raise ValueError(
                '--ensemble_checkpoint must be provided at least twice'
            )
        if args.random_init:
            raise ValueError(
                '--random_init cannot be combined with --ensemble_checkpoint'
            )
        if args.checkpoint_name is not None:
            raise ValueError(
                '--checkpoint_name cannot be combined with '
                '--ensemble_checkpoint'
            )
        if (
            args.ensemble_weight is not None
            and len(args.ensemble_weight) != len(args.ensemble_checkpoint)
        ):
            raise ValueError(
                '--ensemble_weight must be repeated once per '
                '--ensemble_checkpoint'
            )
    elif args.ensemble_weight is not None:
        raise ValueError(
            '--ensemble_weight requires --ensemble_checkpoint'
        )
    if args.decoder == 'c2st' and args.ensemble_checkpoint:
        raise ValueError(
            '--decoder c2st cannot be combined with frame-logit ensembles'
        )
    if args.decoder == 'c2st' and args.random_init:
        raise ValueError('--decoder c2st requires trained paired checkpoints')
    
    # 1. 载入 Gloss 词表用于将 IDs 还原为文本列表（以便计算 BLEU-4 与 ROUGE-L）
    if not os.path.exists(args.gloss_vocab_path):
        raise FileNotFoundError(f"未找到 Gloss 词表文件: {args.gloss_vocab_path}")
    with open(args.gloss_vocab_path, "r", encoding="utf-8") as f:
        gloss_vocab = json.load(f)["vocab"]
    id_to_gloss = {v: k for k, v in gloss_vocab.items()}
    decoder_options = {}
    if args.decoder == 'beam':
        allowed_token_ids = {
            token_id for token_id in id_to_gloss
            if token_id >= 4
        }
        language_model = None
        if args.lm_weight > 0:
            with open(args.global_index_path, 'r', encoding='utf-8') as file:
                global_index = json.load(file)
            train_sequences = [
                metadata['gloss_ids']
                for metadata in global_index.values()
                if metadata.get('subset') == 'train'
            ]
            language_model = NGramLanguageModel.from_sequences(
                train_sequences,
                order=args.lm_order,
                alpha=args.lm_alpha,
            )
            print(
                f"Loaded {args.lm_order}-gram gloss LM from "
                f"{len(train_sequences)} training sentences"
            )
        decoder_options = {
            'beam_width': args.beam_width,
            'token_top_k': args.beam_token_top_k,
            'allowed_token_ids': allowed_token_ids,
            'language_model': language_model,
            'lm_weight': args.lm_weight,
            'word_bonus': args.word_bonus,
        }
    elif args.decoder == 'c2st':
        decoder_options = {
            'beam_width': args.beam_width,
            'token_top_k': args.beam_token_top_k,
        }
        if args.c2st_max_output_length is not None:
            decoder_options['max_output_length'] = (
                args.c2st_max_output_length
            )
    
    # 2. 实例化评估集
    metadata_path = Path(args.work_dir) / 'run_metadata.json'
    run_metadata = None
    if metadata_path.is_file():
        with metadata_path.open('r', encoding='utf-8') as file:
            run_metadata = json.load(file)
    skeleton_config = resolve_skeleton_config(
        requested_layout=args.skeleton_layout,
        requested_dir=args.skeleton_dir,
        requested_hand42_dir=args.hand42_skeleton_dir,
        run_metadata=run_metadata,
    )

    dataset = CSLTDataset(
        global_index_path=args.global_index_path,
        subset=args.subset,
        in_channels=3,
        skeleton_dir=skeleton_config['skeleton_dir'],
        hand42_skeleton_dir=skeleton_config['hand42_skeleton_dir'],
        expected_num_points=skeleton_config['expected_num_points'],
        load_teacher=False,
    )
    print(f"成功加载评估集 '{args.subset}'，共有 {len(dataset)} 个样本")
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=cslt_collate_fn,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # 3. 构建模型
    print("正在构建 CSLTModel 与 MultiStreamSTGCN encoder...")
    checkpoint_state = None
    ensemble_paths = [
        Path(path).expanduser().resolve()
        for path in args.ensemble_checkpoint
    ]
    checkpoint_states = []
    checkpoint_payloads = []
    best_path = (
        ensemble_paths[0]
        if ensemble_paths
        else resolve_checkpoint_path(
            args.work_dir,
            checkpoint_name=args.checkpoint_name,
        )
    )
    if not args.random_init:
        paths_to_load = ensemble_paths or [best_path]
        for checkpoint_path in paths_to_load:
            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found: {checkpoint_path}. Use "
                    "--random_init to evaluate random weights."
                )
            payload = torch.load(checkpoint_path, map_location='cpu')
            checkpoint_payloads.append(payload)
            state = payload
            if isinstance(payload, dict) and 'model_state_dict' in payload:
                state = payload['model_state_dict']
            checkpoint_states.append(state)
        checkpoint_state = checkpoint_states[0]

    run_metadata = None
    metadata_path = Path(args.work_dir) / 'run_metadata.json'
    if metadata_path.is_file():
        with metadata_path.open('r', encoding='utf-8') as file:
            run_metadata = json.load(file)
    adapter_config = resolve_temporal_adapter_config(
        requested_type=args.temporal_adapter,
        checkpoint_state=checkpoint_state,
        run_metadata=run_metadata,
        requested_dropout=args.temporal_adapter_dropout,
        requested_bottleneck=args.temporal_adapter_bottleneck,
    )
    mphf_lite_config = resolve_mphf_lite_config(
        checkpoint_state=checkpoint_state,
        run_metadata=run_metadata,
    )

    if skeleton_config['layout'] == 'holistic77':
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
        temporal_adapter_type=adapter_config['type'],
        temporal_adapter_bottleneck_channels=adapter_config['bottleneck_channels'],
        temporal_adapter_dropout=adapter_config['dropout'],
        mphf_lite_enabled=mphf_lite_config['enabled'],
        mphf_lite_bottleneck_dim=mphf_lite_config['bottleneck_dim'],
        mphf_lite_part_dropout=mphf_lite_config['part_dropout'],
    )
    print(
        f"Skeleton layout: {skeleton_config['layout']} "
        f"(points={skeleton_config['expected_num_points']})"
    )
    print(
        f"Temporal adapter: {adapter_config['type']} "
        f"(bottleneck={adapter_config['bottleneck_channels']}, "
        f"dropout={adapter_config['dropout']:g})"
    )
    if mphf_lite_config['enabled']:
        print(
            "MPHF-Lite: enabled "
            f"(bottleneck={mphf_lite_config['bottleneck_dim']}, "
            f"part_dropout={mphf_lite_config['part_dropout']:g})"
        )
    
    # 加载权重
    if args.random_init:
        print("警告：已开启 --random_init 模式！模型将使用随机初始化的权重进行评估，不加载任何训练过的参数。")
    else:
        if ensemble_paths:
            ensemble_models = []
            for index, (checkpoint_path, state_dict) in enumerate(
                zip(ensemble_paths, checkpoint_states)
            ):
                member = model if index == 0 else copy.deepcopy(model)
                member.load_state_dict(state_dict, strict=True)
                ensemble_models.append(member)
                print(f"Loaded ensemble checkpoint: {checkpoint_path}")
            model = FrameLogitEnsemble(
                ensemble_models,
                weights=args.ensemble_weight,
            )
            print(
                "Frame-logit ensemble normalized weights: "
                + ", ".join(f"{value:g}" for value in model.weights.tolist())
            )
        else:
            state_dict = checkpoint_state
            model.load_state_dict(state_dict, strict=True)
            print(f"成功加载最优权重: {best_path}")
    
    # 4. 设置设备
    residual_stream_count = set_holistic77_residual_scale(
        model,
        args.residual_scale,
    )
    if residual_stream_count == 0 and args.residual_scale != 1.0:
        raise ValueError(
            '--residual_scale requires a holistic77 residual model'
        )
    if residual_stream_count:
        print(
            f'Holistic77 residual scale: {args.residual_scale:g} '
            f'({residual_stream_count} streams)'
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    model.to(device)
    model.eval()
    c2st_transducer = None
    if args.decoder == 'c2st':
        c2st_state = None
        c2st_source = None
        if args.c2st_checkpoint:
            c2st_source = Path(args.c2st_checkpoint)
            if not c2st_source.is_absolute():
                c2st_source = Path(args.work_dir) / c2st_source
            if not c2st_source.is_file():
                raise FileNotFoundError(
                    f"C2ST checkpoint not found: {c2st_source}"
                )
            c2st_payload = torch.load(c2st_source, map_location='cpu')
            c2st_state = extract_c2st_state_dict(c2st_payload)
        elif checkpoint_payloads:
            try:
                c2st_state = extract_c2st_state_dict(
                    checkpoint_payloads[0]
                )
                c2st_source = best_path
            except ValueError:
                paired_name = (
                    'best_c2st_by_dev_wer.pt'
                    if best_path.name == 'best_model_by_dev_wer.pt'
                    else 'best_c2st_decoder.pt'
                )
                paired_path = Path(args.work_dir) / paired_name
                if paired_path.is_file():
                    c2st_source = paired_path
                    c2st_state = extract_c2st_state_dict(
                        torch.load(paired_path, map_location='cpu')
                    )
        if c2st_state is None:
            raise FileNotFoundError(
                "No C2ST sidecar matched the selected model checkpoint; "
                "provide --c2st_checkpoint explicitly"
            )
        c2st_transducer = build_c2st_transducer(
            run_metadata=run_metadata,
            state_dict=c2st_state,
            device=device,
        )
        print(f"Loaded full C2ST sidecar: {c2st_source}")
    print(
        f"Decoder: {args.decoder}"
        + (
            f" (beam_width={args.beam_width}, token_top_k={args.beam_token_top_k}, "
            f"lm_weight={args.lm_weight}, word_bonus={args.word_bonus})"
            if args.decoder == 'beam'
            else (
                f" (beam_width={args.beam_width}, "
                f"token_top_k={args.beam_token_top_k})"
                if args.decoder == 'c2st'
                else ""
            )
        )
        + f"; ctc_temperature={args.ctc_temperature:g}"
        + f"; ctc_blank_bias={args.ctc_blank_bias:g}"
    )
    
    all_references_ids = []
    all_hypotheses_ids = []
    
    all_references_words = []
    all_hypotheses_words = []
    
    # 5. 开始评估循环
    print(f"开始遍历 '{args.subset}' 进行测试计算...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # 数据送入设备并转换形状
            joints, bones, motion, input_lengths, gloss_ids, gloss_lengths = (
                prepare_evaluation_input(
                    batch,
                    device,
                    skeleton_layout=skeleton_config['layout'],
                )
            )
            
            # 前向计算
            with torch.amp.autocast(device_type="cuda", enabled=args.fp16):
                outputs = model(joints=joints, bones=bones, motion=motion)
                ctc_logits = outputs["ctc_logits"]
                if args.decoder in {"greedy", "beam"}:
                    ctc_logits = calibrate_ctc_logits(
                        ctc_logits,
                        blank_id=2004,
                        temperature=args.ctc_temperature,
                        blank_bias=args.ctc_blank_bias,
                    )
            
            # 解码
            # blank_id 为词表大小 2004
            if args.decoder == 'c2st':
                student_lengths = (input_lengths - 1) // 4 + 1
                with torch.amp.autocast(
                    device_type="cuda",
                    enabled=args.fp16,
                ):
                    decoded_preds = c2st_transducer.decode(
                        local_features=outputs["encoder_feat"],
                        global_features=outputs["adapted_feat"],
                        visual_lengths=student_lengths,
                        **decoder_options,
                    )
            elif args.decoder == 'greedy':
                decoded_preds = ctc_greedy_decode(
                    ctc_logits,
                    input_lengths,
                    blank_id=2004,
                )
            else:
                decoded_preds = []
                logits_cpu = ctc_logits.detach().float().cpu()
                for sample_index in range(logits_cpu.size(0)):
                    valid_steps = (int(input_lengths[sample_index].item()) - 1) // 4 + 1
                    decoded_preds.append(
                        ctc_prefix_beam_decode(
                            logits_cpu[sample_index, :valid_steps],
                            blank_id=2004,
                            **decoder_options,
                        )
                    )
            
            # 整理数据并转化格式
            for idx in range(len(decoded_preds)):
                pred_seq = decoded_preds[idx]
                
                # 获取 True Sequence，并去除 padding
                true_len = gloss_lengths[idx].item()
                true_seq = gloss_ids[idx, :true_len].tolist()
                
                # 将 IDs 转化为汉字 Gloss 词序列，用于 BLEU / ROUGE 计算
                pred_words = [id_to_gloss.get(val, "<UNK>") for val in pred_seq]
                true_words = [id_to_gloss.get(val, "<UNK>") for val in true_seq]
                
                all_references_ids.append(true_seq)
                all_hypotheses_ids.append(pred_seq)
                
                all_references_words.append(true_words)
                all_hypotheses_words.append(pred_words)
                
    # 6. 计算科学指标
    wer = cslt_metrics.calculate_wer(all_references_ids, all_hypotheses_ids)
    bleu_4 = cslt_metrics.calculate_corpus_bleu(all_references_words, all_hypotheses_words)
    rouge_l = cslt_metrics.calculate_corpus_rouge_l(all_references_words, all_hypotheses_words)
    
    print("=" * 60)
    print(f"评估完成！评估子集: {args.subset}")
    print(f"总参考句子数 (N): {len(all_references_ids)}")
    print(f"模型错词率 (WER): {wer:.4f} %")
    print(f"语料库 BLEU-4 得分: {bleu_4:.4f}")
    print(f"语料库 ROUGE-L 平均分: {rouge_l:.4f} %")
    print("=" * 60)
    
    # 7. 将测试结果追加写入工作目录下的 train.log
    log_path = Path(args.work_dir) / "train.log"
    if log_path.parent.exists():
        with open(log_path, "a", encoding="utf-8") as f:
            f.write("\n" + "=" * 50 + "\n")
            f.write(f"连续手语评估报告 (WER / BLEU-4 / ROUGE-L)\n")
            f.write(f"评估时间: {datetime.now().astimezone().isoformat()}\n")
            f.write(f"评估子集: {args.subset}\n")
            f.write(
                f"Decoder: {args.decoder}; beam_width={args.beam_width}; "
                f"token_top_k={args.beam_token_top_k}; lm_order={args.lm_order}; "
                f"lm_alpha={args.lm_alpha}; lm_weight={args.lm_weight}; "
                f"word_bonus={args.word_bonus}; "
                f"ctc_temperature={args.ctc_temperature}; "
                f"ctc_blank_bias={args.ctc_blank_bias}\n"
            )
            if args.random_init:
                f.write(f"权重模式: 随机初始化 (无训练)\n")
            elif ensemble_paths:
                f.write(
                    "Frame-logit ensemble checkpoints: "
                    + json.dumps(
                        [str(path) for path in ensemble_paths],
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                f.write(
                    "Frame-logit ensemble normalized weights: "
                    + json.dumps(model.weights.detach().cpu().tolist())
                    + "\n"
                )
            else:
                f.write(f"最优权重路径: {best_path}\n")
            f.write(f"总参考句子数 (N): {len(all_references_ids)}\n")
            f.write(f"错词率 (WER): {wer:.4f} %\n")
            f.write(f"语料库 BLEU-4: {bleu_4:.4f}\n")
            f.write(f"语料库 ROUGE-L F1: {rouge_l:.4f} %\n")
            f.write("=" * 50 + "\n")
        print(f"已将多维度评估报告追加写入至: {log_path}")
 
 
if __name__ == '__main__':
    main()
