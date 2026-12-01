#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train the retained CSL-Daily student with CTC and optional native-frame KD."""

import argparse
import copy
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.common.teacher_cache import atomic_write_json, validate_cache_for_training
from src.common.transforms.cslt_augment import (
    SkeletonSpatialAugment,
    SkeletonTemporalAugment,
    SkeletonTimeMask,
    SkeletonJointDrop,
    ComposeSkeletonTransforms,
)
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.four_part_stgcn import FourPartMultiStreamSTGCN
from src.student_model.architecture.holistic_early_fusion import HolisticEarlyFusionEncoder
from src.student_model.architecture.logit_loss import MultiTaskLoss
from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.ema import ModelEMA
from src.student_model.evaluate_cslt import evaluate_model


class DualLogger:
    """Mirror console output to a UTF-8 training log."""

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


def make_kd_reference(model):
    """Independent FP32 snapshot, outside the student optimizer and train mode."""
    return copy.deepcopy(model).float().eval().requires_grad_(False)


def training_activation_context(enabled, device):
    """Offload saved activations without recomputing BN/dropout forwards.

    Pageable host memory is intentional: pinned allocations failed on long
    sequences under Windows even with ample free device memory.
    """
    return torch.autograd.graph.save_on_cpu(pin_memory=False) if enabled else nullcontext()


def step_optimizer_with_grad_scaler(optimizer, scaler, parameters):
    """Let AMP back off on elementwise overflow before attempting gradient clipping."""
    parameters = list(parameters)
    scaler.unscale_(optimizer)
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        raise RuntimeError('Optimizer step has no gradients')
    invalid = int(torch.stack([~torch.isfinite(g).all() for g in grads]).sum().item())
    scale_before = float(scaler.get_scale())
    norm = None
    if invalid:
        if not scaler.is_enabled():
            raise RuntimeError('Non-finite gradients without AMP; refusing parameter update')
        # unscale_ has already recorded inf/NaN. The public scaler API skips the
        # complete accumulated update and reduces its scale; never clip NaNs.
        scaler.step(optimizer)
        scaler.update()
        if not scaler.get_scale() < scale_before:
            raise RuntimeError('AMP overflow did not reduce the loss scale')
    else:
        # Finite elements but an overflowing norm remain a hard error.
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
        scaler.step(optimizer)
        scaler.update()
    return dict(skipped=bool(invalid), nonfinite_gradient_tensors=invalid,
                gradient_norm=norm, scale_before=scale_before, scale_after=float(scaler.get_scale()))


def training_memory_snapshot(device):
    if device.type != 'cuda':
        return {'device': str(device)}
    try:
        free, total = torch.cuda.mem_get_info(device)
        return dict(device=str(device), allocated_bytes=torch.cuda.memory_allocated(device),
                    reserved_bytes=torch.cuda.memory_reserved(device),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    free_bytes=free, total_bytes=total)
    except RuntimeError as error:
        return {'device': str(device), 'snapshot_error': str(error)}


@contextmanager
def training_batch_diagnostics(work_dir, epoch, batch_number, batch, device):
    """Persist exact batch identity before CUDA work; fail without retrying."""
    lengths = batch.get('input_lengths')
    record = dict(epoch=epoch, batch=batch_number, sample_ids=list(batch.get('vids', [])),
                  input_lengths=lengths.tolist() if lengths is not None else None,
                  started_at_utc=datetime.now(timezone.utc).isoformat(),
                  memory_before=training_memory_snapshot(device))
    atomic_write_json(Path(work_dir) / 'current_batch.json', record)
    try:
        yield
    except RuntimeError as error:
        record.update(error=str(error), failed_at_utc=datetime.now(timezone.utc).isoformat(),
                      memory_after=training_memory_snapshot(device))
        atomic_write_json(Path(work_dir) / 'failed_batch.json', record)
        raise


def model_state_sha256(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode('utf-8'))
        digest.update(str((value.dtype, tuple(value.shape))).encode('ascii'))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


class DevWEREarlyStopping:
    def __init__(self, patience=0, min_delta=0.0, start_epoch=1):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.start_epoch = int(start_epoch)
        self.best_wer = float("inf")
        self.bad_evaluations = 0

    @property
    def enabled(self):
        return self.patience > 0

    def step(self, wer, epoch_number):
        wer = float(wer)
        if wer < self.best_wer - self.min_delta:
            self.best_wer = wer
            self.bad_evaluations = 0
            return False
        if epoch_number >= self.start_epoch:
            self.bad_evaluations += 1
        return self.enabled and self.bad_evaluations >= self.patience

    def state_dict(self):
        return {
            "best_wer": self.best_wer,
            "bad_evaluations": self.bad_evaluations,
        }

    def load_state_dict(self, state):
        self.best_wer = float(state.get("best_wer", float("inf")))
        self.bad_evaluations = int(state.get("bad_evaluations", 0))


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_weights_only_checkpoint(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def freeze_batchnorm_statistics(model):
    """Use stored BN statistics while retaining affine parameter gradients."""
    modules = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if any(not m.track_running_stats for m in modules):
        raise ValueError('Fixed BN requires tracked running statistics')
    for module in modules:
        module.eval()
    return len(modules)


def capture_batchnorm_statistics(model):
    reference = {}
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            for field in ('running_mean', 'running_var', 'num_batches_tracked'):
                value = getattr(module, field)
                if value is not None:
                    key = f'{name}.{field}' if name else field
                    reference[key] = value.detach().cpu().clone()
    return reference


def batchnorm_statistics_diagnostics(model, reference):
    current = capture_batchnorm_statistics(model)
    if current.keys() != reference.keys():
        raise ValueError('BN buffer structure changed')
    digest = hashlib.sha256()
    for key in sorted(current):
        value = current[key]
        digest.update(f'{key}:{value.dtype}:{tuple(value.shape)}'.encode())
        digest.update(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return {
        'num_buffers': len(current),
        'changed_buffers': sum(not torch.equal(v, reference[k]) for k, v in current.items()),
        'sha256': digest.hexdigest(),
        'all_bn_eval': all(not m.training for m in model.modules()
                           if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)),
    }


def checkpoint_state_dict(checkpoint, path):
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict"):
            if key in checkpoint:
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict) or not checkpoint:
        raise ValueError(f"Checkpoint has no model state: {path}")
    return {
        key.removeprefix("module."): value
        for key, value in checkpoint.items()
    }


def load_model_checkpoint(model, checkpoint_path):
    state = checkpoint_state_dict(
        load_weights_only_checkpoint(checkpoint_path),
        checkpoint_path,
    )
    has_seq_head = getattr(model, "sequence_head_type", "none") != "none"
    ckpt_has_seq = any(
        key.startswith(("sequence_head.", "seq_ctc_head.")) for key in state
    )
    if has_seq_head and not ckpt_has_seq:
        incompatible = model.load_state_dict(state, strict=False)
        if incompatible.unexpected_keys:
            raise RuntimeError(
                "Unexpected keys when loading checkpoint into sequence-head model: "
                + ", ".join(incompatible.unexpected_keys)
            )
        invalid_missing = [
            key
            for key in incompatible.missing_keys
            if not key.startswith(("sequence_head.", "seq_ctc_head."))
        ]
        if invalid_missing:
            raise RuntimeError(
                "Missing non-sequence-head keys when loading checkpoint: "
                + ", ".join(invalid_missing)
            )
        print(
            f"Loaded CSL-Daily backbone checkpoint ({len(state)} tensors) into "
            f"sequence-head model; freshly initialized keys ({len(incompatible.missing_keys)}): "
            + ", ".join(incompatible.missing_keys)
        )
        return model
    model.load_state_dict(state, strict=True)
    print(f"Loaded complete CSL-Daily checkpoint ({len(state)} tensors): {checkpoint_path}")
    return model


def load_pretrained_weights(model, weights_path):
    """Load a WLASL encoder and discard its isolated-word classifier."""
    state = checkpoint_state_dict(load_weights_only_checkpoint(weights_path), weights_path)
    target = model.state_dict()
    mapped = {}
    for key, value in state.items():
        if "fcn" in key or key == "fusion_weights":
            continue
        candidates = [f"encoder.{key}"]
        if "." in key:
            stream, suffix = key.split(".", 1)
            if stream in {"joint_net", "bone_net", "motion_net"}:
                candidates.insert(0, f"encoder.{stream}.hand_net.{suffix}")
        for candidate in candidates:
            if candidate in target and target[candidate].shape == value.shape:
                mapped[candidate] = value
                break
    if not mapped:
        raise ValueError(f"No compatible WLASL encoder tensors found: {weights_path}")
    model.load_state_dict(mapped, strict=False)
    print(f"Loaded {len(mapped)} WLASL encoder tensors: {weights_path}")
    return model


def load_hand42_checkpoint_into_holistic77(model, checkpoint_path):
    """Transfer a complete hand42 model into the holistic77 hand path."""
    state = checkpoint_state_dict(
        load_weights_only_checkpoint(checkpoint_path),
        checkpoint_path,
    )
    target = model.state_dict()
    mapped = {}
    group_counts = {
        "joint_net": 0,
        "bone_net": 0,
        "motion_net": 0,
        "temporal_adapter": 0,
        "ctc_head": 0,
    }
    for source_key, value in state.items():
        target_key = None
        for stream in ("joint_net", "bone_net", "motion_net"):
            prefix = f"encoder.{stream}."
            if source_key.startswith(prefix):
                target_key = f"{prefix}hand_net.{source_key[len(prefix):]}"
                group_counts[stream] += 1
                break
        if source_key.startswith(("temporal_adapter.", "ctc_head.", "sequence_head.", "seq_ctc_head.")):
            target_key = source_key
            top_group = source_key.split(".", 1)[0]
            if top_group in group_counts:
                group_counts[top_group] += 1
        if (
            target_key in target
            and target[target_key].shape == value.shape
        ):
            mapped[target_key] = value
    missing = [name for name, count in group_counts.items() if count == 0]
    if missing:
        raise ValueError(
            "hand42 checkpoint is missing transfer groups: " + ", ".join(missing)
        )
    model.load_state_dict(mapped, strict=False)
    print(f"Transferred {len(mapped)} hand42 tensors into holistic77: {checkpoint_path}")
    return model


def prepare_input(
    batch,
    device,
    skeleton_layout="hand42",
    load_teacher_logits=False,
    load_hand_teacher_logits=False,
):
    joints = batch["joints"]
    bones = batch["bones"]
    motion = batch["motion"]
    expected_points = {"hand42": 42, "holistic77": 77}
    if skeleton_layout not in expected_points:
        raise ValueError(f"Unsupported skeleton layout: {skeleton_layout}")
    if joints.shape[-2] != expected_points[skeleton_layout]:
        raise ValueError(
            f"{skeleton_layout} expects {expected_points[skeleton_layout]} points, "
            f"got {joints.shape[-2]}"
        )
    if joints.shape != bones.shape or joints.shape != motion.shape:
        raise ValueError("joint, bone, and motion input shapes must match")

    if skeleton_layout == "hand42":
        def split_hands(value):
            return torch.cat([value[..., :21, :], value[..., 21:, :]], dim=-1)
        joints, bones, motion = map(split_hands, (joints, bones, motion))

    teacher_logits = (
        batch["teacher_logits"].to(device)
        if load_teacher_logits
        else None
    )
    hand_teacher_logits = (
        batch["hand_teacher_logits"].to(device)
        if load_hand_teacher_logits
        else None
    )
    hand_teacher_lengths = batch.get("hand_teacher_lengths")
    if hand_teacher_lengths is None:
        hand_teacher_lengths = torch.zeros_like(batch["teacher_lengths"])
    return (
        joints.to(device),
        bones.to(device),
        motion.to(device),
        batch["input_lengths"].to(device),
        batch["gloss_ids"].to(device),
        batch["gloss_lengths"].to(device),
        teacher_logits,
        batch["teacher_lengths"].to(device),
        hand_teacher_logits,
        hand_teacher_lengths.to(device),
    )


def kd_weight_for_epoch(
    base_weight,
    epoch_number,
    total_epochs,
    warmup_epochs=0,
    decay_start_epoch=0,
    final_weight=None,
):
    base_weight = float(base_weight)
    if base_weight == 0:
        return 0.0
    if warmup_epochs > 0 and epoch_number <= warmup_epochs:
        return base_weight * epoch_number / warmup_epochs
    if final_weight is None or decay_start_epoch <= 0 or epoch_number < decay_start_epoch:
        return base_weight
    if total_epochs <= decay_start_epoch:
        return float(final_weight)
    progress = (epoch_number - decay_start_epoch) / (total_epochs - decay_start_epoch)
    progress = min(max(progress, 0.0), 1.0)
    return base_weight + (float(final_weight) - base_weight) * progress


def _hand42_anchor_modules(model):
    streams = []
    encoder = getattr(model, "encoder", None)
    for stream_name in ("joint_net", "bone_net", "motion_net"):
        stream = getattr(encoder, stream_name, None)
        hand_net = getattr(stream, "hand_net", None)
        if hand_net is None:
            return []
        streams.append((f"encoder.{stream_name}.hand_net", hand_net))
    streams.extend(
        [
            ("temporal_adapter", model.temporal_adapter),
            ("ctc_head", model.ctc_head),
        ]
    )
    return streams


def iter_hand42_anchor_parameters(model):
    """Yield the transferred hand encoders and their retained CTC heads."""
    seen = set()
    for module_name, module in _hand42_anchor_modules(model):
        for parameter_name, parameter in module.named_parameters():
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            yield f"{module_name}.{parameter_name}", parameter


def set_hand42_anchor_trainable(model, trainable):
    """Freeze both anchor parameters and BatchNorm state during aux warm-up."""
    modules = _hand42_anchor_modules(model)
    for _, module in modules:
        module.requires_grad_(bool(trainable))
        module.train(bool(trainable))
    return sum(1 for _ in iter_hand42_anchor_parameters(model))


def capture_parameter_reference(named_parameters):
    """Take an immutable CPU snapshot for later relative-drift measurement."""
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in named_parameters
    }


def relative_parameter_drift(named_parameters, reference):
    """Return aggregate relative L2 drift against a named snapshot."""
    named_parameters = dict(named_parameters)
    if set(named_parameters) != set(reference):
        raise ValueError("parameter reference does not match current parameters")
    delta_squared = 0.0
    reference_squared = 0.0
    for name, parameter in named_parameters.items():
        current = parameter.detach().cpu().float()
        baseline = reference[name].float()
        delta_squared += float(((current - baseline) ** 2).sum())
        reference_squared += float((baseline ** 2).sum())
    if reference_squared == 0.0:
        return 0.0 if delta_squared == 0.0 else float("inf")
    return (delta_squared / reference_squared) ** 0.5


HOLISTIC_PART_MODES = {
    "hands": (0.0, 0.0),
    "hands_body": (1.0, 0.0),
    "hands_face": (0.0, 1.0),
    "all": (1.0, 1.0),
}


def _holistic_streams(model):
    encoder = getattr(model, "encoder", model)
    streams = []
    for short_name, stream_name in (
        ("joint", "joint_net"),
        ("bone", "bone_net"),
        ("motion", "motion_net"),
    ):
        stream = getattr(encoder, stream_name, None)
        if stream is None or not hasattr(stream, "residual_gates"):
            return []
        streams.append((short_name, stream))
    return streams


def set_holistic_part_mode(model, mode):
    """Enable an explicit body/face combination on every modality stream."""
    if mode not in HOLISTIC_PART_MODES:
        raise ValueError(
            "holistic part mode must be one of "
            + ", ".join(HOLISTIC_PART_MODES)
        )
    body_scale, face_scale = HOLISTIC_PART_MODES[mode]
    streams = _holistic_streams(model)
    for _, stream in streams:
        stream.body_scale = body_scale
        stream.face_scale = face_scale
    return len(streams)


def collect_holistic_gate_diagnostics(model):
    """Expose raw and effective body/face gates for reproducible ablations."""
    diagnostics = {}
    for name, stream in _holistic_streams(model):
        raw = stream.residual_gates.detach().float().cpu()
        activated = torch.tanh(raw)
        residual_scale = float(getattr(stream, "residual_scale", 1.0))
        body_scale = float(getattr(stream, "body_scale", 1.0))
        face_scale = float(getattr(stream, "face_scale", 1.0))
        diagnostics[name] = {
            "raw": raw.tolist(),
            "tanh": activated.tolist(),
            "residual_scale": residual_scale,
            "scales": {"body": body_scale, "face": face_scale},
            "effective": {
                "body": residual_scale * body_scale * float(activated[0]),
                "face": residual_scale * face_scale * float(activated[1]),
            },
        }
    return diagnostics


def evaluate_holistic_part_ablations(model, evaluator):
    """Evaluate every body/face combination and restore the prior scales."""
    streams = _holistic_streams(model)
    previous_scales = [
        (
            stream,
            float(getattr(stream, "body_scale", 1.0)),
            float(getattr(stream, "face_scale", 1.0)),
        )
        for _, stream in streams
    ]
    if not streams:
        raise ValueError("part ablations require a holistic77 model")

    results = {}
    try:
        for mode in HOLISTIC_PART_MODES:
            set_holistic_part_mode(model, mode)
            results[mode] = evaluator()
    finally:
        for stream, body_scale, face_scale in previous_scales:
            stream.body_scale = body_scale
            stream.face_scale = face_scale
    return results


def build_optimizer(
    model,
    optimizer_name,
    lr,
    encoder_lr_scale,
    weight_decay,
    anchor_lr_scale=1.0,
    extra_parameters=(),
    adapter_lr_scale=1.0,
    sequence_head_lr_scale=1.0,
):
    encoder_parameters = list(model.encoder.parameters())
    encoder_ids = {id(parameter) for parameter in encoder_parameters}
    head_parameters = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in encoder_ids
    ]
    anchor_parameters = list(iter_hand42_anchor_parameters(model))
    if anchor_parameters:
        anchor_encoder = [
            parameter
            for name, parameter in anchor_parameters
            if name.startswith("encoder.")
        ]
        anchor_head = [
            parameter
            for name, parameter in anchor_parameters
            if not name.startswith("encoder.")
        ]
        anchor_ids = {
            id(parameter) for _, parameter in anchor_parameters
        }
        seq_parameters = []
        if getattr(model, "sequence_head", None) is not None:
            seq_parameters.extend(model.sequence_head.parameters())
        if getattr(model, "seq_ctc_head", None) is not None:
            seq_parameters.extend(model.seq_ctc_head.parameters())
        seq_ids = {id(parameter) for parameter in seq_parameters}
        ctx_parameters = (
            list(model.holistic_context_head.parameters())
            if getattr(model, "holistic_context_head", None) is not None
            else []
        )
        ctx_ids = {id(parameter) for parameter in ctx_parameters}
        auxiliary = [
            parameter
            for parameter in model.parameters()
            if id(parameter) not in anchor_ids
            and id(parameter) not in seq_ids
            and id(parameter) not in ctx_ids
        ]
        groups = [
            {
                "name": "anchor_encoder",
                "params": anchor_encoder,
                "lr": lr * encoder_lr_scale * anchor_lr_scale,
            },
            {
                "name": "anchor_head",
                "params": anchor_head,
                "lr": lr * adapter_lr_scale * anchor_lr_scale,
            },
            {
                "name": "auxiliary",
                "params": auxiliary,
                "lr": lr * encoder_lr_scale,
            },
        ]
        if ctx_parameters:
            groups.append(
                {
                    "name": "holistic_context_head",
                    "params": ctx_parameters,
                    "lr": lr,
                }
            )
        if seq_parameters:
            groups.append(
                {
                    "name": "sequence_head",
                    "params": seq_parameters,
                    "lr": lr * sequence_head_lr_scale,
                }
            )
    elif (
        getattr(model, "sequence_head", None) is not None
        or adapter_lr_scale != 1.0
        or sequence_head_lr_scale != 1.0
    ):
        seq_parameters = []
        if getattr(model, "sequence_head", None) is not None:
            seq_parameters.extend(model.sequence_head.parameters())
        if getattr(model, "seq_ctc_head", None) is not None:
            seq_parameters.extend(model.seq_ctc_head.parameters())
        seq_ids = {id(parameter) for parameter in seq_parameters}
        adapter_parameters = [
            parameter
            for parameter in head_parameters
            if id(parameter) not in seq_ids
        ]
        groups = [
            {
                "name": "encoder",
                "params": encoder_parameters,
                "lr": lr * encoder_lr_scale,
            },
            {
                "name": "adapter_head",
                "params": adapter_parameters,
                "lr": lr * adapter_lr_scale,
            },
        ]
        if seq_parameters:
            groups.append(
                {
                    "name": "sequence_head",
                    "params": seq_parameters,
                    "lr": lr * sequence_head_lr_scale,
                }
            )
    else:
        groups = [
            {
                "name": "encoder",
                "params": encoder_parameters,
                "lr": lr * encoder_lr_scale,
            },
            {"name": "head", "params": head_parameters, "lr": lr},
        ]
    extras = list(extra_parameters)
    if extras:
        owned = {id(p) for group in groups for p in group['params']}
        if any(id(p) in owned for p in extras) or len({id(p) for p in extras}) != len(extras):
            raise ValueError('Auxiliary optimizer parameters must be unique and external to the student')
        groups.append({'name': 'training_aux_ctc', 'params': extras, 'lr': lr})
    optimizer_class = optim.AdamW if optimizer_name == "adamw" else optim.Adam
    return optimizer_class(groups, lr=lr, weight_decay=weight_decay)


def make_cosine_warmup_lambda(epochs, warmup_epochs=0, min_lr_ratio=0.0):
    """Epoch-indexed linear warmup followed by cosine decay down to min_lr_ratio."""
    epochs = int(epochs)
    warmup_epochs = int(warmup_epochs)
    min_lr_ratio = float(min_lr_ratio)

    def lr_lambda(epoch_index):
        if warmup_epochs > 0 and epoch_index < warmup_epochs:
            return float(epoch_index + 1) / float(warmup_epochs)
        start = max(warmup_epochs - 1, 0)
        decay_steps = max(epochs - 1 - start, 1)
        progress = min(max(float(epoch_index - start) / float(decay_steps), 0.0), 1.0)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def build_training_transform(args):
    transforms = []
    if args.spatial_augment_probability > 0:
        transforms.append(SkeletonSpatialAugment(
            probability=args.spatial_augment_probability,
            rotation_degrees=args.spatial_augment_rotation_deg,
            scale_min=args.spatial_augment_scale_min, scale_max=args.spatial_augment_scale_max,
            translation=args.spatial_augment_translation))
    if args.temporal_augment_probability > 0:
        allow_cond_teacher = bool(
            getattr(args, "feat_kd_weight", 0.0) > 0
            or getattr(args, "hybrid_window_kd_weight", 0.0) > 0
        )
        transforms.append(SkeletonTemporalAugment(
            probability=args.temporal_augment_probability,
            length_min=args.temporal_length_min, length_max=args.temporal_length_max,
            layout=args.skeleton_layout, infeasible_policy=args.temporal_infeasible_policy,
            allow_conditional_frame_teacher=allow_cond_teacher))
    if getattr(args, "time_mask_probability", 0.0) > 0:
        transforms.append(SkeletonTimeMask(
            probability=args.time_mask_probability,
            max_masks=getattr(args, "time_mask_max_masks", 2),
            max_mask_ratio=getattr(args, "time_mask_max_ratio", 0.1),
            layout=args.skeleton_layout))
    if getattr(args, "joint_drop_probability", 0.0) > 0:
        transforms.append(SkeletonJointDrop(
            probability=args.joint_drop_probability,
            min_fingers=getattr(args, "joint_drop_min_fingers", 1),
            max_fingers=getattr(args, "joint_drop_max_fingers", 3),
            hand_frame_drop_ratio=getattr(args, "joint_drop_hand_frame_ratio", 0.05),
            layout=args.skeleton_layout))
    return ComposeSkeletonTransforms(transforms) if transforms else None


def task2_training_config(args):
    names = ('temporal_augment_probability', 'temporal_length_min', 'temporal_length_max',
             'temporal_infeasible_policy', 'aux_ctc_weight', 'aux_ctc_warmup_steps',
             'aux_ctc_warmup_lr', 'aux_ctc_infeasible_policy')
    return {key: getattr(args, key) for key in names}


def validate_initial_dev_wer(metrics, expected):
    if expected is not None and abs(float(metrics['wer']) - expected) > 1e-6:
        raise ValueError(f"initial Dev WER {metrics['wer']} differs from expected {expected}")


def auxiliary_gradient_diagnostics(losses, branch_features, weight):
    """Measure supervision at shared branch outputs before gradient accumulation."""
    features = tuple(branch_features.values())
    main = torch.autograd.grad(losses['ctc'], features, retain_graph=True)
    auxiliary = torch.autograd.grad(losses['aux_ctc'], features, retain_graph=True)
    norms = lambda gradients: {key: float(g.detach().float().norm())
                              for key, g in zip(branch_features, gradients)}
    main_norms, aux_norms = norms(main), norms(auxiliary)
    main_total = sum(v * v for v in main_norms.values()) ** .5
    auxiliary_total = weight * sum(v * v for v in aux_norms.values()) ** .5
    if not np.isfinite(main_total + auxiliary_total):
        raise RuntimeError('Non-finite auxiliary gradient diagnostics')
    return dict(main_norm_by_branch=main_norms, auxiliary_norm_by_branch=aux_norms,
                auxiliary_weight=weight,
                weighted_aux_to_main_ratio=auxiliary_total / main_total if main_total else None)


def warmup_auxiliary_ctc(model, loss_function, dataloader, device, args):
    """Train external heads while keeping every student parameter and BN buffer fixed."""
    if args.aux_ctc_warmup_steps == 0:
        return None
    heads = loss_function.auxiliary_ctc
    if heads is None or len(dataloader) == 0:
        raise ValueError('Auxiliary warmup requires heads and nonempty train data')
    before = model_state_sha256(model)
    modes = {module: module.training for module in model.modules()}
    generator = getattr(dataloader, 'generator', None)
    generator_state = generator.get_state() if generator is not None else None
    random_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if device.type == 'cuda' else None
    optimizer = optim.AdamW(heads.parameters(), lr=args.aux_ctc_warmup_lr, weight_decay=args.weight_decay)
    # Do not start or reset the persistent workers of the formal training loader.
    # Restoring only its generator would not restore worker/base-seed consumption.
    warmup_generator = torch.Generator()
    if generator_state is not None:
        warmup_generator.set_state(generator_state)
    else:
        warmup_generator.manual_seed(args.seed)
    warmup_loader = DataLoader(dataloader.dataset, batch_size=dataloader.batch_size,
                               shuffle=True, collate_fn=dataloader.collate_fn,
                               num_workers=0, pin_memory=device.type == 'cuda',
                               generator=warmup_generator)
    values, invalid_ids = [], []
    model.eval()
    heads.train()
    try:
        iterator = iter(warmup_loader)
        for step in range(args.aux_ctc_warmup_steps):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(warmup_loader)
                batch = next(iterator)
            joints, bones, motion, lengths, gloss, gloss_lengths, *_ = prepare_input(
                batch, device, args.skeleton_layout, load_teacher_logits=False,
                load_hand_teacher_logits=False)
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=args.fp16):
                features = model(joints=joints, bones=bones, motion=motion)['branch_features']
            optimizer.zero_grad(set_to_none=True)
            losses = heads(features, lengths, gloss, gloss_lengths)
            value = losses['mean']
            if not torch.isfinite(value):
                raise RuntimeError('Non-finite auxiliary warmup loss')
            value.backward()
            torch.nn.utils.clip_grad_norm_(heads.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            values.append(float(value.detach()))
            invalid_ids.extend(batch['vids'][i] for i in heads.last_diagnostics['infeasible_indices'])
            if (step + 1) % 25 == 0:
                print(f'Auxiliary warmup {step + 1}/{args.aux_ctc_warmup_steps}: CTC={values[-1]:.6f}', flush=True)
    finally:
        for module, mode in modes.items():
            module.training = mode
        if generator_state is not None:
            generator.set_state(generator_state)
        random.setstate(random_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        optimizer.zero_grad(set_to_none=True)
    unchanged = model_state_sha256(model) == before
    if not unchanged:
        raise RuntimeError('Student state changed during auxiliary-only warmup')
    return dict(steps=len(values), first_loss=values[0], last_loss=values[-1],
                mean_loss=float(np.mean(values)), student_unchanged=unchanged,
                student_state_sha256=before, infeasible_sample_ids=invalid_ids,
                lr=args.aux_ctc_warmup_lr, rng_and_loader_generator_restored=True)


def select_primary_dev_metrics(result):
    if "wer" in result:
        return result
    if "ctc" in result:
        return result["ctc"]
    raise ValueError("Dev evaluation did not return CTC metrics")


def update_best_dev_checkpoint(
    model, metrics, best_wer, work_dir, epoch_number, *, run_metadata=None,
):
    wer = float(metrics["wer"])
    if not np.isfinite(wer) or wer < 0:
        raise ValueError("Dev WER must be finite and non-negative")
    if wer >= best_wer:
        return best_wer, False
    metadata = dict(run_metadata or {})
    evaluation_config = metadata.get("evaluation_config")
    checkpoint_path = work_dir / "best_model_by_dev_wer.pt"
    torch.save(
        {
            "epoch": int(epoch_number),
            "model_state_dict": model.state_dict(),
            "dev_metrics": metrics,
            "evaluation_config": evaluation_config,
            "run_metadata": metadata,
        },
        checkpoint_path,
    )
    atomic_write_json(
        work_dir / "best_dev_metrics.json",
        {"epoch": int(epoch_number), **metrics,
         "evaluation_config": evaluation_config},
    )
    return wer, True


def build_dev_evaluation_config(args):
    """One explicit protocol for selection, scheduling, and early stopping."""
    return {
        "subset": "dev",
        "precision": "fp32",
        "decoder": args.eval_decoder,
        "beam_width": args.eval_beam_width,
        "token_top_k": args.eval_beam_token_top_k,
        "ctc_temperature": args.eval_ctc_temperature,
        "ctc_blank_bias": args.eval_ctc_blank_bias,
        "blank_id": 2004,
        "lm_weight": 0.0,
        "word_bonus": 0.0,
        "batch_size": args.eval_batch_size,
        "skeleton_layout": args.skeleton_layout,
        "holistic_parts": args.holistic_parts,
    }


def evaluate_training_dev(model, dataloader, device, id_to_gloss, args, epoch_number):
    """Evaluate the primary mode and optional ablations using the same protocol."""
    rows = [] if getattr(args, 'save_dev_predictions', False) else None
    def evaluate_current_parts(show_progress=False):
        return evaluate_model(
            model=model, dataloader=dataloader, device=device,
            id_to_gloss=id_to_gloss, fp16=False,
            show_progress=show_progress, description=f"Dev epoch {epoch_number}",
            skeleton_layout=args.skeleton_layout, decoder=args.eval_decoder,
            decoder_options=(
                {"beam_width": args.eval_beam_width,
                 "token_top_k": args.eval_beam_token_top_k}
                if args.eval_decoder == "beam" else {}
            ),
            ctc_temperature=args.eval_ctc_temperature,
            ctc_blank_bias=args.eval_ctc_blank_bias,
            **({'prediction_records': rows} if rows is not None else {}),
        )

    ablations = None
    if args.evaluate_part_ablations:
        ablations = evaluate_holistic_part_ablations(model, evaluate_current_parts)
        metrics = select_primary_dev_metrics(ablations[args.holistic_parts])
        print("Part ablations: " + json.dumps(ablations, ensure_ascii=False))
    else:
        metrics = select_primary_dev_metrics(evaluate_current_parts(show_progress=True))
    if not np.isfinite(float(metrics["wer"])) or float(metrics["wer"]) < 0:
        raise ValueError("Dev WER must be finite and non-negative")
    if int(metrics["num_sentences"]) != len(dataloader.dataset) or not len(dataloader.dataset):
        raise ValueError("Dev evaluation must cover the entire non-empty Dev dataset")
    if rows is not None:
        from src.student_model.evaluation.error_analysis import summarize_errors
        ids = [r['sample_id'] for r in rows]
        if len(ids) != len(set(ids)) or len(ids) != len(dataloader.dataset):
            raise ValueError('Dev prediction coverage is incomplete or duplicated')
        dataset = dataloader.dataset
        if hasattr(dataset, 'sample_ids'):
            if set(ids) != set(dataset.sample_ids):
                raise ValueError('Dev prediction sample IDs do not match the dataset')
            for row in rows:
                if row['reference_ids'] != dataset.global_index[row['sample_id']]['gloss_ids']:
                    raise ValueError('Dev prediction reference mismatch')
        summary = summarize_errors(rows)
        if abs(summary['wer'] - metrics['wer']) > 1e-8:
            raise ValueError('Dev corpus WER differs from per-sentence edits')
        predictions = Path(args.work_dir) / f'dev_predictions_epoch_{epoch_number}.json'
        atomic_write_json(predictions, rows)
        metrics = {**metrics, **{k: summary[k] for k in ('substitutions', 'deletions', 'insertions')},
                   'reference_tokens': summary['reference_length'],
                   'prediction_sha256': hashlib.sha256(predictions.read_bytes()).hexdigest()}
    return metrics, ablations


def load_resume_selection(checkpoint, checkpoint_path, evaluation_config):
    """Never compare old greedy scores with a new calibrated beam history."""
    if checkpoint.get("evaluation_config") != evaluation_config:
        raise ValueError(
            "Resume evaluation protocol is missing or incompatible; use "
            "--load_model_checkpoint with a new --work_dir to rebaseline."
        )
    if evaluation_config is None:
        return None
    best_path = Path(checkpoint_path).parent / "best_model_by_dev_wer.pt"
    if not best_path.is_file():
        raise ValueError(
            "Resume requires the original best_model_by_dev_wer.pt; use "
            "--load_model_checkpoint with a new --work_dir to rebaseline."
        )
    best = load_weights_only_checkpoint(best_path)
    best_wer = float(best.get("dev_metrics", {}).get("wer", float("nan")))
    if (
        best.get("evaluation_config") != evaluation_config
        or not np.isfinite(best_wer) or best_wer < 0
        or best_wer != checkpoint.get("best_dev_wer")
        or int(best.get("epoch", -1)) > int(checkpoint["epoch"])
    ):
        raise ValueError(
            "Resume best checkpoint does not match its evaluation history; use "
            "--load_model_checkpoint with a new --work_dir to rebaseline."
        )
    return best


def sequence_kd_training_config(args):
    """Freeze the effective sequence objective, including its schedule horizon."""
    if getattr(args, 'kd_type', 'native_frame') != 'ctc_sequence':
        return None
    fused = getattr(args, 'fused_kd_weight', None)
    final = getattr(args, 'kd_final_weight', None)
    decay_start = getattr(args, 'kd_decay_start_epoch', 0)
    return {
        'kd_type': 'ctc_sequence',
        'fused_kd_weight': getattr(args, 'kd_weight', 0.0) if fused is None else fused,
        'kd_warmup_epochs': getattr(args, 'kd_warmup_epochs', 0),
        'kd_decay_start_epoch': decay_start,
        'kd_final_weight': final,
        'schedule_total_epochs': getattr(args, 'epochs', None) if final is not None and decay_start > 0 else None,
    }


def build_train_gloss_counts(global_index):
    """Count gloss occurrences strictly over subset == 'train' (zero dev/test leakage)."""
    counts = {}
    for metadata in global_index.values():
        if metadata.get("subset") != "train":
            continue
        for token_id in metadata.get("gloss_ids", ()):
            tid = int(token_id)
            counts[tid] = counts.get(tid, 0) + 1
    return counts


def local_gloss_training_config(args):
    """Record the training-only head objective; zero weight has no head."""
    weight = float(getattr(args, 'local_gloss_weight', 0.0))
    if weight == 0:
        return None
    config = dict(weight=weight,
                  min_confidence=float(getattr(args, 'local_gloss_min_confidence', .3)),
                  min_frames=int(getattr(args, 'local_gloss_min_frames', 1)),
                  in_channels=768, num_classes=2005, blank=2004,
                  alignment='detached_student_gt_ctc_viterbi_stride4',
                  normalization='all_gt_tokens')
    freq_power = float(getattr(args, 'local_gloss_freq_power', 0.0))
    if freq_power > 0.0:
        config['freq_power'] = freq_power
    return config


def validate_local_gloss_checkpoint_args(args):
    if not getattr(args, 'load_local_gloss_checkpoint', None):
        return
    if (not getattr(args, 'load_model_checkpoint', None)
            or any(getattr(args, name, None) for name in
                   ('resume_checkpoint', 'load_weights', 'load_hand42_model_checkpoint'))):
        raise ValueError('--load_local_gloss_checkpoint requires fresh --load_model_checkpoint initialization')
    if getattr(args, 'local_gloss_weight', 0.0) <= 0:
        raise ValueError('--load_local_gloss_checkpoint requires positive --local_gloss_weight')


def load_local_gloss_checkpoint(model, loss_function, args, *, resume_checkpoint=None):
    """Initialize only the trained local head, without importing optimizer state.

    The complete student, including BN buffers and tensor bytes, must already
    match the source. Resume carries the original provenance without reopening
    its source; normal resume loading restores the current trained head later.
    """
    validate_local_gloss_checkpoint_args(args)
    path = getattr(args, 'load_local_gloss_checkpoint', None)
    if not path:
        return copy.deepcopy((resume_checkpoint or {}).get('run_metadata', {}).get('local_gloss_warmstart'))
    if resume_checkpoint is not None:
        raise ValueError('--load_local_gloss_checkpoint cannot be used with a resume checkpoint')
    if loss_function.local_gloss is None:
        raise ValueError('--load_local_gloss_checkpoint requires an enabled local gloss head')
    path = Path(path).resolve()
    def file_sha256():
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        return digest.hexdigest()
    before = file_sha256()
    source = load_weights_only_checkpoint(path)
    if file_sha256() != before:
        raise ValueError('Local gloss source checkpoint changed during loading')
    if not isinstance(source, dict) or not isinstance(source.get('model_state_dict'), dict):
        raise ValueError('Local gloss source requires a full checkpoint model_state_dict')
    state = source['model_state_dict']
    current = model.state_dict()
    if state.keys() != current.keys():
        raise ValueError('Local gloss source student does not match the loaded student keys')
    for key, target in current.items():
        value = state[key]
        if (not isinstance(value, torch.Tensor) or value.dtype != target.dtype
                or value.shape != target.shape or value.layout != target.layout
                or value.detach().cpu().contiguous().numpy().tobytes()
                != target.detach().cpu().contiguous().numpy().tobytes()):
            raise ValueError(f'Local gloss source student does not match the loaded student: {key}')
    metadata = source.get('run_metadata', {})
    if (not isinstance(metadata, dict)
            or metadata.get('local_gloss_training_config') != local_gloss_training_config(args)):
        raise ValueError('Local gloss source local gloss training config differs from the current configuration')
    epoch = source.get('epoch')
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
        raise ValueError('Local gloss source requires a nonnegative integer epoch')
    trained = source.get('loss_state_dict')
    expected = loss_function.state_dict()
    if (not isinstance(trained, dict) or not expected or trained.keys() != expected.keys()
            or any(not key.startswith('local_gloss.') for key in expected)):
        raise ValueError('Local gloss source loss_state_dict must contain exactly the local gloss head')
    for key, target in expected.items():
        value = trained[key]
        if (not isinstance(value, torch.Tensor) or value.shape != target.shape
                or value.dtype != target.dtype or value.layout != target.layout):
            raise ValueError(f'Local gloss source loss_state_dict tensor differs: {key}')
        if not torch.isfinite(value).all():
            raise ValueError(f'Local gloss source loss_state_dict must be finite: {key}')
    loss_function.load_state_dict(trained, strict=True)
    return dict(source_path=str(path), source_sha256=before, source_epoch=epoch,
                loaded_head_sha256=model_state_sha256(loss_function.local_gloss))


def mwer_training_config(args):
    """Persist candidate search settings as part of the training objective."""
    return dict(weight=float(getattr(args, 'mwer_weight', 0.0)),
                beam_width=int(getattr(args, 'mwer_beam_width', 8)),
                token_top_k=int(getattr(args, 'mwer_token_top_k', 12)),
                blank=2004, num_classes=2005,
                candidates='detached_current_student_stride4')


def build_mwer_criterion(args):
    """Keep the default training path free of MWER imports and initialization."""
    if getattr(args, 'mwer_weight', 0.0) == 0:
        return None
    from src.student_model.architecture.ctc_mwer import CTCMWERLoss
    return CTCMWERLoss(blank=2004, num_classes=2005)


def compute_mwer_training_loss(logits, input_lengths, gloss_ids, gloss_lengths, *,
                               weight, criterion=None, beam_width=8, token_top_k=12,
                               blank=2004, candidate_generator=None):
    """Decode a detached view, then score candidates on the same live logits."""
    if weight == 0:
        return None, {}
    if criterion is None:
        raise ValueError('Enabled MWER requires its training criterion')
    if candidate_generator is None:
        from src.student_model.architecture.ctc_mwer import generate_student_candidates
        candidate_generator = generate_student_candidates
    output_lengths = (input_lengths - 1) // 4 + 1
    with torch.no_grad():
        rows = candidate_generator(logits.detach(), output_lengths, blank=blank,
                                   beam_width=beam_width, token_top_k=token_top_k)
    loss = criterion(logits, output_lengths, rows, gloss_ids, gloss_lengths)
    if not torch.isfinite(loss).all():
        raise RuntimeError('Non-finite MWER training loss')
    diagnostics = dict(criterion.last_diagnostics)
    for key, value in diagnostics.items():
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            raise RuntimeError(f'Non-finite MWER training diagnostic: {key}')
    return loss, diagnostics


def validate_resume_objective(checkpoint, ctc_normalization, sequence_cache_sha256, args=None):
    """An optimizer resume must retain its main-loss scale and teacher identity."""
    previous = checkpoint.get('run_metadata', {})
    if args is not None:
        saved_mwer = previous.get('mwer_training_config', checkpoint.get('mwer_training_config'))
        current_mwer = mwer_training_config(args)
        if (saved_mwer is None and current_mwer['weight'] > 0
                or saved_mwer is not None and saved_mwer != current_mwer):
            raise ValueError('Resume MWER objective differs; start a new experiment with weights-only initialization')
    if args is not None and previous.get('local_gloss_training_config') != local_gloss_training_config(args):
        raise ValueError('Resume local gloss objective differs; start a new experiment with weights-only initialization')
    if previous.get('ctc_normalization', 'legacy') != ctc_normalization:
        raise ValueError('Resume CTC normalization differs; start a new experiment')
    if previous.get('sequence_kd_cache_sha256') != sequence_cache_sha256:
        raise ValueError('Resume sequence KD cache identity differs; start a new experiment')
    if args is not None and (previous.get('kd_type') == 'ctc_sequence'
                             or getattr(args, 'kd_type', 'native_frame') == 'ctc_sequence'):
        saved_config = previous.get('sequence_kd_training_config')
        if saved_config is None:
            saved_config = sequence_kd_training_config(argparse.Namespace(**previous))
        if saved_config != sequence_kd_training_config(args):
            raise ValueError('Resume sequence KD coefficient or schedule differs; start a new experiment')


def load_training_sequence_cache(args, global_index_path):
    """Load verified train candidates without opening any raw teacher arrays."""
    if getattr(args, 'kd_type', 'native_frame') != 'ctc_sequence':
        return None
    from src.common.sequence_kd_cache import load_sequence_kd_cache
    path = Path(args.sequence_kd_cache)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    cache = load_sequence_kd_cache(path, global_index_path, args.student_gloss_vocab_path,
                                   require_complete=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != before:
        raise ValueError('Sequence KD cache changed while it was being validated')
    return dict(cache, source_sha256=before, source_path=str(path.resolve()))


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="CSL-Daily CTC/alignment-tolerant-KD student trainer"
    )
    parser.add_argument(
        "--global_index_path",
        default="data/csl_daily/vocabularies/global_index.json",
    )
    parser.add_argument(
        "--student_gloss_vocab_path",
        default="data/csl_daily/vocabularies/gloss_vocab.json",
    )
    parser.add_argument(
        "--skeleton_layout",
        choices=("hand42", "holistic77"),
        default="hand42",
    )
    parser.add_argument("--skeleton_dir")
    parser.add_argument("--hand42_skeleton_dir")
    parser.add_argument(
        "--teacher_cache_root",
        help="Legacy alias for --fused_teacher_cache_root",
    )
    parser.add_argument(
        "--fused_teacher_cache_root",
        help="Validated MSKA fused cache (directory containing manifest.json)",
    )
    parser.add_argument(
        "--hand_teacher_cache_root",
        help="Validated MSKA hand cache (directory containing manifest.json)",
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--cache_limit", type=int, default=2048,
                        help="Max in-RAM dataset cache entries per dataset (0 disables Python cache)")
    parser.add_argument('--torch_threads', type=int)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--accumulation_steps", type=int, default=8)
    parser.add_argument("--max_train_batches", type=int)
    parser.add_argument("--work_dir", default="work_dir/CSL")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument('--amp_init_scale', type=float, default=65536.0,
                        help='Initial AMP loss scale for a new scaler; saved scaler state takes precedence on resume')
    parser.add_argument('--require_cuda', action='store_true', help='Fail if a CUDA GPU is unavailable')
    parser.add_argument('--cuda_memory_fraction', type=float,
                        help='Optional per-process CUDA allocator fraction in (0,1]')
    parser.add_argument('--activation_offload', action='store_true',
                        help='Save autograd intermediates in pageable CPU RAM to reduce CUDA peak memory')
    parser.add_argument("--freeze_bn_stats", action="store_true",
                        help="Keep BN running statistics fixed; affine parameters remain trainable")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--optimizer", choices=("adam", "adamw"), default="adam")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--encoder_lr_scale", type=float, default=1.0)
    parser.add_argument("--adapter_lr_scale", type=float, default=1.0)
    parser.add_argument("--sequence_head_lr_scale", type=float, default=1.0)
    parser.add_argument("--lr_scheduler", choices=("none", "plateau", "cosine"), default="none")
    parser.add_argument("--warmup_epochs", type=int, default=0)
    parser.add_argument("--lr_scheduler_factor", type=float, default=0.5)
    parser.add_argument("--lr_scheduler_patience", type=int, default=1)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--ema_decay", type=float, default=0.0)
    parser.add_argument("--ema_bn_decay", type=float, default=0.0,
                        help="Optional exponential smoothing factor in (0,1) for EMA BatchNorm running stats")
    parser.add_argument("--no_ema_warmup", action="store_true",
                        help="Disable timm-style low-decay EMA warmup when fine-tuning a converged checkpoint")
    parser.add_argument("--early_stopping_patience", type=int, default=0)
    parser.add_argument("--early_stopping_min_delta", type=float, default=0.0)
    parser.add_argument("--early_stopping_start_epoch", type=int, default=1)
    parser.add_argument("--eval_interval", type=int, default=0)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--eval_decoder", choices=("beam", "greedy"), default="beam",
                        help="Dev selection decoder (always FP32; default: calibrated beam)")
    parser.add_argument("--eval_beam_width", type=int, default=10)
    parser.add_argument("--eval_beam_token_top_k", type=int, default=12)
    parser.add_argument("--eval_ctc_temperature", type=float, default=1.9)
    parser.add_argument("--eval_ctc_blank_bias", type=float, default=-0.12)
    parser.add_argument('--save_dev_predictions', action='store_true')
    parser.add_argument('--expected_initial_dev_wer', type=float)
    parser.add_argument(
        "--temporal_adapter",
        choices=("legacy", "residual_multiscale"),
        default="legacy",
    )
    parser.add_argument("--temporal_adapter_bottleneck", type=int, default=256)
    parser.add_argument("--temporal_adapter_dropout", type=float, default=0.1)
    parser.add_argument("--encoder_dropout", type=float, default=0.0)
    parser.add_argument("--encoder_arch", choices=("stgcn", "holistic_early_fusion"), default="stgcn")
    parser.add_argument("--encoder_drop_path", type=float, default=0.1)
    parser.add_argument(
        "--sequence_head",
        choices=("none", "bilstm", "transformer", "conformer_v2"),
        default="none",
    )
    parser.add_argument("--seq_hidden", type=int, default=256)
    parser.add_argument("--seq_layers", type=int, default=2)
    parser.add_argument("--seq_dropout", type=float, default=0.2)
    parser.add_argument(
        "--holistic_context_head",
        choices=("none", "geom_asym", "geom_asym_gated"),
        default="none",
    )
    parser.add_argument("--holistic_context_dropout", type=float, default=0.15)
    parser.add_argument("--aux_aed_weight", type=float, default=0.0)
    parser.add_argument("--aux_aed_layers", type=int, default=2)
    parser.add_argument("--aux_aed_label_smoothing", type=float, default=0.1)
    parser.add_argument("--aux_aed_r2l_weight", type=float, default=0.3)
    parser.add_argument("--conv_ctc_weight", type=float, default=0.0)
    parser.add_argument("--va_weight", type=float, default=0.0)
    parser.add_argument("--va_final_weight", type=float, default=None)
    parser.add_argument("--va_temperature", type=float, default=8.0)
    parser.add_argument("--feat_kd_weight", type=float, default=0.0)
    parser.add_argument("--feat_kd_cache_root", type=str, default=None,
                        help="Validated MSKA fused cache supplying [T_4, D] features / optional window logits")
    parser.add_argument("--teacher_feature_dim", type=int, default=512)
    parser.add_argument("--hybrid_window_kd_weight", type=float, default=0.0)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--load_weights")
    initialization.add_argument("--load_model_checkpoint")
    initialization.add_argument("--load_hand42_model_checkpoint")
    initialization.add_argument("--resume_checkpoint")
    parser.add_argument('--load_local_gloss_checkpoint',
                        help='Full checkpoint supplying only a trained local head for matching weights-only student initialization')
    parser.add_argument(
        "--kd_type",
        choices=("native_frame", "ctc_window", "ctc_gloss", "ctc_selective", "ctc_sequence"),
        default="native_frame",
    )
    parser.add_argument("--kd_weight", type=float, default=0.0)
    parser.add_argument('--sequence_kd_cache', help='Validated train-only n-best sequence candidate JSON')
    parser.add_argument('--ctc_normalization', choices=('token', 'legacy'), default='legacy',
                        help='Main CTC denominator: total GT tokens or legacy mean of per-sample token averages')
    parser.add_argument("--kd_preserve_weight", type=float, default=0.1,
                        help="Reference-correct word preservation weight for ctc_selective only")
    parser.add_argument(
        "--fused_kd_weight",
        type=float,
        help="Fused-head KD weight; defaults to legacy --kd_weight",
    )
    parser.add_argument("--hand_kd_weight", type=float, default=0.0)
    parser.add_argument("--kd_temperature", type=float, default=2.0)
    parser.add_argument("--kd_window_radius", type=int, default=2)
    parser.add_argument("--kd_blank_frame_weight", type=float, default=0.1)
    parser.add_argument("--kd_gloss_min_confidence", type=float, default=0.1,
                        help="Minimum raw teacher confidence for GT-aligned word KD")
    parser.add_argument("--kd_warmup_epochs", type=int, default=0)
    parser.add_argument("--kd_decay_start_epoch", type=int, default=0)
    parser.add_argument("--kd_final_weight", type=float)
    parser.add_argument("--hand_kd_final_weight", type=float)
    parser.add_argument("--ce_weight", type=float, default=0.0)
    parser.add_argument("--spatial_augment_probability", type=float, default=0.0)
    parser.add_argument("--spatial_augment_rotation_deg", type=float, default=5.0)
    parser.add_argument("--spatial_augment_scale_min", type=float, default=0.9)
    parser.add_argument("--spatial_augment_scale_max", type=float, default=1.1)
    parser.add_argument("--spatial_augment_translation", type=float, default=0.02)
    parser.add_argument('--temporal_augment_probability', type=float, default=0.0)
    parser.add_argument('--temporal_length_min', type=float, default=0.8)
    parser.add_argument('--temporal_length_max', type=float, default=1.2)
    parser.add_argument('--temporal_infeasible_policy', choices=('error', 'preserve'), default='error')
    parser.add_argument('--time_mask_probability', type=float, default=0.0)
    parser.add_argument('--time_mask_max_masks', type=int, default=2)
    parser.add_argument('--time_mask_max_ratio', type=float, default=0.1)
    parser.add_argument('--joint_drop_probability', type=float, default=0.0)
    parser.add_argument('--joint_drop_min_fingers', type=int, default=1)
    parser.add_argument('--joint_drop_max_fingers', type=int, default=3)
    parser.add_argument('--joint_drop_hand_frame_ratio', type=float, default=0.05)
    parser.add_argument('--aux_ctc_weight', type=float, default=0.0)
    parser.add_argument('--local_gloss_weight', type=float, default=0.0)
    parser.add_argument('--local_gloss_min_confidence', type=float, default=0.3)
    parser.add_argument('--local_gloss_min_frames', type=int, default=1)
    parser.add_argument('--local_gloss_freq_power', type=float, default=0.0)
    parser.add_argument('--concat_augment_probability', type=float, default=0.0)
    parser.add_argument('--concat_bridge_frames', type=int, default=4)
    parser.add_argument('--concat_max_frames', type=int, default=320)
    parser.add_argument('--mwer_weight', type=float, default=0.0)
    parser.add_argument('--mwer_beam_width', type=int, default=8)
    parser.add_argument('--mwer_token_top_k', type=int, default=12)
    parser.add_argument('--aux_ctc_warmup_steps', type=int, default=0)
    parser.add_argument('--aux_ctc_warmup_lr', type=float, default=1e-3)
    parser.add_argument('--aux_ctc_infeasible_policy', choices=('error', 'zero_with_diagnostics'), default='error')
    parser.add_argument("--anchor_freeze_epochs", type=int, default=0)
    parser.add_argument("--anchor_lr_scale", type=float, default=1.0)
    parser.add_argument(
        "--holistic_parts",
        choices=tuple(HOLISTIC_PART_MODES),
        default="all",
    )
    parser.add_argument("--evaluate_part_ablations", action="store_true")
    return parser


def validate_args(args):
    amp_init_scale = getattr(args, 'amp_init_scale', 65536.0)
    if not np.isfinite(amp_init_scale) or amp_init_scale <= 0:
        raise ValueError('amp_init_scale must be finite and positive')
    validate_local_gloss_checkpoint_args(args)
    mwer_weight = getattr(args, 'mwer_weight', 0.0)
    if not np.isfinite(mwer_weight) or mwer_weight < 0:
        raise ValueError('mwer_weight must be finite and nonnegative')
    for field, default in [('mwer_beam_width', 8), ('mwer_token_top_k', 12)]:
        value = getattr(args, field, default)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f'{field} must be a positive integer')
    if mwer_weight > 0:
        if args.skeleton_layout != 'hand42':
            raise ValueError('MWER currently requires the hand42 CTC student')
        if args.ce_weight != 0:
            raise ValueError('MWER does not support translation CE')
    local_weight = getattr(args, 'local_gloss_weight', 0.0)
    local_confidence = getattr(args, 'local_gloss_min_confidence', .3)
    local_frames = getattr(args, 'local_gloss_min_frames', 1)
    if not np.isfinite(local_weight) or local_weight < 0:
        raise ValueError('local_gloss_weight must be finite and nonnegative')
    if not np.isfinite(local_confidence) or not 0 <= local_confidence <= 1:
        raise ValueError('local_gloss_min_confidence must be finite in [0,1]')
    if isinstance(local_frames, bool) or not isinstance(local_frames, (int, np.integer)) or local_frames < 1:
        raise ValueError('local_gloss_min_frames must be a positive integer')
    if local_weight > 0 and getattr(args, 'aux_ctc_weight', 0.0) > 0:
        raise ValueError('local gloss classification cannot be combined with auxiliary CTC')
    fused_kd_weight = (
        args.kd_weight
        if args.fused_kd_weight is None
        else args.fused_kd_weight
    )
    sequence_mode = getattr(args, 'kd_type', 'native_frame') == 'ctc_sequence'
    sequence_cache = getattr(args, 'sequence_kd_cache', None)
    normalization = getattr(args, 'ctc_normalization', 'legacy')
    memory_fraction = getattr(args, 'cuda_memory_fraction', None)
    if memory_fraction is not None and (not np.isfinite(memory_fraction) or not 0 < memory_fraction <= 1):
        raise ValueError('cuda_memory_fraction must be finite in (0,1]')
    if normalization not in {'legacy', 'token'}:
        raise ValueError('invalid ctc_normalization')
    if sequence_mode:
        if not sequence_cache:
            raise ValueError('--sequence_kd_cache is required for ctc_sequence')
        if not np.isfinite(fused_kd_weight) or fused_kd_weight <= 0:
            raise ValueError('sequence KD requires finite positive KD weight')
        if normalization != 'token':
            raise ValueError('sequence KD requires --ctc_normalization token')
        if args.hand_kd_weight != 0:
            raise ValueError('sequence KD does not support hand KD')
        if args.teacher_cache_root or args.fused_teacher_cache_root or args.hand_teacher_cache_root:
            raise ValueError('sequence KD cannot use frame teacher cache paths')
        if getattr(args, 'aux_ctc_weight', 0.0) != 0 or getattr(args, 'aux_ctc_warmup_steps', 0) != 0:
            raise ValueError('sequence KD does not support auxiliary CTC')
        if args.ce_weight != 0:
            raise ValueError('sequence KD does not support translation CE')
    elif sequence_cache:
        raise ValueError('--sequence_kd_cache is only supported by --kd_type ctc_sequence')
    probability = getattr(args, 'temporal_augment_probability', 0.0)
    lower, upper = getattr(args, 'temporal_length_min', .8), getattr(args, 'temporal_length_max', 1.2)
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError('temporal_augment_probability must be finite in [0,1]')
    if not np.isfinite(lower + upper) or not 0 < lower <= upper:
        raise ValueError('temporal length range must be finite with 0 < min <= max')
    if probability > 0 and not sequence_mode and (fused_kd_weight > 0 or args.hand_kd_weight > 0):
        raise ValueError('temporal augmentation cannot use unsynchronized teacher caches')
    aux_weight = getattr(args, 'aux_ctc_weight', 0.0)
    warmup = getattr(args, 'aux_ctc_warmup_steps', 0)
    warmup_lr = getattr(args, 'aux_ctc_warmup_lr', 1e-3)
    if not np.isfinite(aux_weight) or aux_weight < 0:
        raise ValueError('aux_ctc_weight must be finite and nonnegative')
    if warmup < 0 or (warmup > 0 and aux_weight == 0):
        raise ValueError('aux_ctc_warmup_steps requires enabled auxiliary heads')
    if not np.isfinite(warmup_lr) or warmup_lr <= 0:
        raise ValueError('aux_ctc_warmup_lr must be finite and positive')
    expected = getattr(args, 'expected_initial_dev_wer', None)
    if expected is not None and (not np.isfinite(expected) or expected < 0 or args.eval_interval <= 0):
        raise ValueError('expected_initial_dev_wer requires finite WER and Dev evaluation')
    if getattr(args, 'torch_threads', None) is not None and args.torch_threads < 1:
        raise ValueError('torch_threads must be positive')
    cache_limit = getattr(args, 'cache_limit', 2048)
    if isinstance(cache_limit, bool) or not isinstance(cache_limit, (int, np.integer)) or cache_limit < 0:
        raise ValueError('--cache_limit must be a non-negative integer')
    if getattr(args, 'save_dev_predictions', False) and (args.eval_interval <= 0 or args.evaluate_part_ablations):
        raise ValueError('save_dev_predictions requires a single primary Dev evaluation')
    if getattr(args, 'kd_type', None) == 'ctc_selective':
        if args.resume_checkpoint or not args.load_model_checkpoint:
            raise ValueError('selective KD requires fresh --load_model_checkpoint; resume is unsupported')
        if args.skeleton_layout != 'hand42' or args.hand_kd_weight != 0:
            raise ValueError('selective KD currently requires hand42 with fused teacher only')
        if not np.isfinite(fused_kd_weight) or fused_kd_weight <= 0:
            raise ValueError('selective KD requires finite positive fused KD weight')
        if not np.isfinite(args.kd_preserve_weight) or args.kd_preserve_weight < 0:
            raise ValueError('kd_preserve_weight must be finite and non-negative')
        if not np.isfinite(args.kd_temperature):
            raise ValueError('kd_temperature must be finite')
        if args.spatial_augment_probability != 0:
            raise ValueError('selective KD requires unaugmented input matching cached teacher logits')
    if min(args.kd_weight, fused_kd_weight, args.hand_kd_weight, args.ce_weight) < 0:
        raise ValueError("loss weights must be non-negative")
    if args.fused_kd_weight is not None and args.kd_weight != 0:
        raise ValueError("use either --kd_weight or --fused_kd_weight, not both")
    if args.teacher_cache_root and args.fused_teacher_cache_root:
        raise ValueError(
            "use either --teacher_cache_root or --fused_teacher_cache_root, not both"
        )
    if args.kd_temperature <= 0:
        raise ValueError("--kd_temperature must be positive")
    if args.kd_window_radius < 0:
        raise ValueError("--kd_window_radius must be non-negative")
    if not 0 <= args.kd_blank_frame_weight <= 1:
        raise ValueError("--kd_blank_frame_weight must be in [0, 1]")
    if not np.isfinite(args.kd_gloss_min_confidence) or not 0 <= args.kd_gloss_min_confidence <= 1:
        raise ValueError("--kd_gloss_min_confidence must be finite and in [0, 1]")
    if fused_kd_weight > 0 and not sequence_mode and not (
        args.fused_teacher_cache_root or args.teacher_cache_root
    ):
        raise ValueError(
            "--teacher_cache_root or --fused_teacher_cache_root is required "
            "when fused KD is enabled"
        )
    if args.hand_kd_weight > 0 and not args.hand_teacher_cache_root:
        raise ValueError(
            "--hand_teacher_cache_root is required when hand KD is enabled"
        )
    if args.kd_final_weight is not None and args.kd_final_weight < 0:
        raise ValueError("--kd_final_weight must be non-negative")
    if args.hand_kd_final_weight is not None and args.hand_kd_final_weight < 0:
        raise ValueError("--hand_kd_final_weight must be non-negative")
    if args.accumulation_steps <= 0 or args.batch_size <= 0:
        raise ValueError("batch and accumulation sizes must be positive")
    if args.epochs <= 0 or args.lr <= 0:
        raise ValueError("epochs and learning rate must be positive")
    if not 0 < args.encoder_lr_scale <= 1:
        raise ValueError("--encoder_lr_scale must be in (0, 1]")
    if not 0 < args.anchor_lr_scale <= 1:
        raise ValueError("--anchor_lr_scale must be in (0, 1]")
    if args.anchor_freeze_epochs < 0:
        raise ValueError("--anchor_freeze_epochs must be non-negative")
    if args.anchor_freeze_epochs > 0:
        if args.skeleton_layout != "holistic77":
            raise ValueError("anchor freezing requires holistic77")
        if not args.load_hand42_model_checkpoint and not getattr(args, "resume_checkpoint", None):
            raise ValueError(
                "anchor freezing requires --load_hand42_model_checkpoint"
            )
    if args.weight_decay < 0:
        raise ValueError("--weight_decay must be non-negative")
    if args.eval_interval < 0 or args.eval_batch_size <= 0:
        raise ValueError("evaluation controls are invalid")
    if args.eval_beam_width <= 0 or args.eval_beam_token_top_k <= 0:
        raise ValueError("eval_beam_width and eval_beam_token_top_k must be positive")
    if not np.isfinite(args.eval_ctc_temperature) or args.eval_ctc_temperature <= 0:
        raise ValueError("eval_ctc_temperature must be finite and positive")
    if not np.isfinite(args.eval_ctc_blank_bias):
        raise ValueError("eval_ctc_blank_bias must be finite")
    if args.evaluate_part_ablations and args.eval_interval <= 0:
        raise ValueError(
            "--evaluate_part_ablations requires --eval_interval > 0"
        )
    if (
        args.lr_scheduler == "plateau" or args.early_stopping_patience > 0
    ) and args.eval_interval <= 0:
        raise ValueError("scheduler/early stopping requires --eval_interval > 0")
    warmup_epochs = getattr(args, "warmup_epochs", 0)
    if isinstance(warmup_epochs, bool) or not isinstance(warmup_epochs, (int, np.integer)) or warmup_epochs < 0:
        raise ValueError("--warmup_epochs must be a non-negative integer")
    if warmup_epochs > 0 and args.lr_scheduler != "cosine":
        raise ValueError("--warmup_epochs requires --lr_scheduler cosine")
    ema_decay = float(getattr(args, "ema_decay", 0.0))
    if not np.isfinite(ema_decay) or (ema_decay != 0.0 and not (0.0 < ema_decay < 1.0)):
        raise ValueError("--ema_decay must be 0 or in (0, 1)")
    ema_bn_decay = float(getattr(args, "ema_bn_decay", 0.0))
    if not np.isfinite(ema_bn_decay) or (ema_bn_decay != 0.0 and not (0.0 < ema_bn_decay < 1.0)):
        raise ValueError("--ema_bn_decay must be 0 or in (0, 1)")
    if ema_bn_decay > 0.0 and ema_decay == 0.0:
        raise ValueError("--ema_bn_decay requires positive --ema_decay")
    for scale_field in ("adapter_lr_scale", "sequence_head_lr_scale"):
        scale_val = float(getattr(args, scale_field, 1.0))
        if not np.isfinite(scale_val) or scale_val <= 0:
            raise ValueError(f"--{scale_field} must be finite and positive")
    encoder_dropout = float(getattr(args, "encoder_dropout", 0.0))
    if not np.isfinite(encoder_dropout) or not 0.0 <= encoder_dropout < 1.0:
        raise ValueError("--encoder_dropout must be finite and in [0, 1)")
    encoder_arch = getattr(args, "encoder_arch", "stgcn")
    if encoder_arch not in {"stgcn", "holistic_early_fusion"}:
        raise ValueError("--encoder_arch must be 'stgcn' or 'holistic_early_fusion'")
    if encoder_arch == "holistic_early_fusion" and args.skeleton_layout != "holistic77":
        raise ValueError("--encoder_arch holistic_early_fusion requires --skeleton_layout holistic77")
    sequence_head = getattr(args, "sequence_head", "none")
    if sequence_head not in {"none", "bilstm", "transformer", "conformer_v2"}:
        raise ValueError("--sequence_head must be 'none', 'bilstm', 'transformer', or 'conformer_v2'")
    seq_hidden = getattr(args, "seq_hidden", 256)
    seq_layers = getattr(args, "seq_layers", 2)
    seq_dropout = float(getattr(args, "seq_dropout", 0.2))
    if isinstance(seq_hidden, bool) or not isinstance(seq_hidden, (int, np.integer)) or seq_hidden <= 0:
        raise ValueError("--seq_hidden must be a positive integer")
    if isinstance(seq_layers, bool) or not isinstance(seq_layers, (int, np.integer)) or seq_layers <= 0:
        raise ValueError("--seq_layers must be a positive integer")
    if not np.isfinite(seq_dropout) or not 0.0 <= seq_dropout < 1.0:
        raise ValueError("--seq_dropout must be finite and in [0, 1)")
    conv_ctc_weight = float(getattr(args, "conv_ctc_weight", 0.0))
    va_weight = float(getattr(args, "va_weight", 0.0))
    va_temperature = float(getattr(args, "va_temperature", 8.0))
    if not np.isfinite(conv_ctc_weight) or conv_ctc_weight < 0:
        raise ValueError("--conv_ctc_weight must be finite and non-negative")
    if not np.isfinite(va_weight) or va_weight < 0:
        raise ValueError("--va_weight must be finite and non-negative")
    if not np.isfinite(va_temperature) or va_temperature <= 0:
        raise ValueError("--va_temperature must be finite and positive")
    if (conv_ctc_weight > 0 or va_weight > 0) and sequence_head == "none":
        raise ValueError("--conv_ctc_weight and --va_weight require --sequence_head bilstm, transformer, or conformer_v2")
    va_final_weight = getattr(args, "va_final_weight", None)
    if va_final_weight is not None and (not np.isfinite(va_final_weight) or va_final_weight < 0):
        raise ValueError("--va_final_weight must be finite and non-negative")
    hol_ctx = getattr(args, "holistic_context_head", "none")
    hol_ctx_drop = float(getattr(args, "holistic_context_dropout", 0.15))
    if hol_ctx not in {"none", "geom_asym", "geom_asym_gated"}:
        raise ValueError("--holistic_context_head must be 'none', 'geom_asym', or 'geom_asym_gated'")
    if hol_ctx != "none" and args.skeleton_layout != "holistic77":
        raise ValueError("--holistic_context_head requires --skeleton_layout holistic77")
    if not np.isfinite(hol_ctx_drop) or not 0.0 <= hol_ctx_drop < 1.0:
        raise ValueError("--holistic_context_dropout must be finite and in [0, 1)")
    aux_aed_weight = float(getattr(args, "aux_aed_weight", 0.0))
    aux_aed_layers = getattr(args, "aux_aed_layers", 2)
    aux_aed_ls = float(getattr(args, "aux_aed_label_smoothing", 0.1))
    aux_aed_r2l = float(getattr(args, "aux_aed_r2l_weight", 0.3))
    if not np.isfinite(aux_aed_weight) or aux_aed_weight < 0:
        raise ValueError("--aux_aed_weight must be finite and non-negative")
    if isinstance(aux_aed_layers, bool) or not isinstance(aux_aed_layers, (int, np.integer)) or aux_aed_layers < 1:
        raise ValueError("--aux_aed_layers must be a positive integer")
    if not np.isfinite(aux_aed_ls) or not 0.0 <= aux_aed_ls < 1.0:
        raise ValueError("--aux_aed_label_smoothing must be finite and in [0, 1)")
    if not np.isfinite(aux_aed_r2l) or not 0.0 <= aux_aed_r2l <= 1.0:
        raise ValueError("--aux_aed_r2l_weight must be finite and in [0, 1]")
    if aux_aed_weight > 0 and sequence_head == "none":
        raise ValueError("--aux_aed_weight requires a non-'none' --sequence_head")
    local_freq_power = float(getattr(args, "local_gloss_freq_power", 0.0))
    if not np.isfinite(local_freq_power) or local_freq_power < 0:
        raise ValueError("--local_gloss_freq_power must be finite and non-negative")
    if local_freq_power > 0 and local_weight <= 0:
        raise ValueError("--local_gloss_freq_power requires positive --local_gloss_weight")
    concat_prob = float(getattr(args, "concat_augment_probability", 0.0))
    concat_bridge = getattr(args, "concat_bridge_frames", 4)
    concat_max_frames = getattr(args, "concat_max_frames", 320)
    if not np.isfinite(concat_prob) or not 0.0 <= concat_prob <= 1.0:
        raise ValueError("--concat_augment_probability must be finite and in [0, 1]")
    if isinstance(concat_bridge, bool) or not isinstance(concat_bridge, (int, np.integer)) or concat_bridge < 0:
        raise ValueError("--concat_bridge_frames must be a non-negative integer")
    if isinstance(concat_max_frames, bool) or not isinstance(concat_max_frames, (int, np.integer)) or concat_max_frames < 1:
        raise ValueError("--concat_max_frames must be a positive integer")
    feat_kd_weight = float(getattr(args, "feat_kd_weight", 0.0))
    hybrid_win_weight = float(getattr(args, "hybrid_window_kd_weight", 0.0))
    if not np.isfinite(feat_kd_weight) or feat_kd_weight < 0:
        raise ValueError("--feat_kd_weight must be finite and non-negative")
    if not np.isfinite(hybrid_win_weight) or hybrid_win_weight < 0:
        raise ValueError("--hybrid_window_kd_weight must be finite and non-negative")
    if feat_kd_weight > 0 and sequence_head == "none":
        raise ValueError("--feat_kd_weight requires --sequence_head bilstm, transformer, or conformer_v2")
    if (feat_kd_weight > 0 or hybrid_win_weight > 0) and not getattr(args, "feat_kd_cache_root", None):
        raise ValueError("--feat_kd_cache_root is required when --feat_kd_weight or --hybrid_window_kd_weight > 0")
    tm_prob = float(getattr(args, "time_mask_probability", 0.0))
    tm_masks = getattr(args, "time_mask_max_masks", 2)
    tm_ratio = float(getattr(args, "time_mask_max_ratio", 0.1))
    if not np.isfinite(tm_prob) or not 0.0 <= tm_prob <= 1.0:
        raise ValueError("--time_mask_probability must be finite and in [0, 1]")
    if isinstance(tm_masks, bool) or not isinstance(tm_masks, (int, np.integer)) or tm_masks < 1:
        raise ValueError("--time_mask_max_masks must be a positive integer")
    if not np.isfinite(tm_ratio) or not 0.0 < tm_ratio <= 0.5:
        raise ValueError("--time_mask_max_ratio must be finite and in (0, 0.5]")
    jd_prob = float(getattr(args, "joint_drop_probability", 0.0))
    jd_min = getattr(args, "joint_drop_min_fingers", 1)
    jd_max = getattr(args, "joint_drop_max_fingers", 3)
    jd_ratio = float(getattr(args, "joint_drop_hand_frame_ratio", 0.05))
    if not np.isfinite(jd_prob) or not 0.0 <= jd_prob <= 1.0:
        raise ValueError("--joint_drop_probability must be finite and in [0, 1]")
    if (
        isinstance(jd_min, bool)
        or isinstance(jd_max, bool)
        or not isinstance(jd_min, (int, np.integer))
        or not isinstance(jd_max, (int, np.integer))
        or jd_min < 1
        or jd_max < jd_min
        or jd_max > 10
    ):
        raise ValueError("--joint_drop_min_fingers/--joint_drop_max_fingers must satisfy 1 <= min <= max <= 10")
    if not np.isfinite(jd_ratio) or not 0.0 < jd_ratio <= 0.5:
        raise ValueError("--joint_drop_hand_frame_ratio must be finite and in (0, 0.5]")
    if args.skeleton_layout != "holistic77" and (
        args.hand42_skeleton_dir or args.load_hand42_model_checkpoint
    ):
        raise ValueError("hand42 overlay/transfer requires holistic77")
    if args.skeleton_layout != "holistic77" and (
        args.holistic_parts != "all" or args.evaluate_part_ablations
    ):
        raise ValueError("holistic part controls require holistic77")
    if not 0 <= args.temporal_adapter_dropout < 1:
        raise ValueError("--temporal_adapter_dropout must be in [0,1)")
    if args.temporal_adapter_bottleneck <= 0:
        raise ValueError("--temporal_adapter_bottleneck must be positive")


def build_model(args):
    encoder_dropout = float(getattr(args, "encoder_dropout", 0.0))
    encoder_arch = getattr(args, "encoder_arch", "stgcn")
    encoder_extra = {"dropout": encoder_dropout} if encoder_dropout > 0.0 else {}
    if encoder_arch == "holistic_early_fusion":
        encoder = HolisticEarlyFusionEncoder(
            in_channels=3,
            out_channels=768,
            dropout=encoder_dropout if encoder_dropout > 0.0 else 0.2,
            drop_path=float(getattr(args, "encoder_drop_path", 0.1)),
        )
    elif args.skeleton_layout == "holistic77":
        encoder = FourPartMultiStreamSTGCN(
            num_class=10,
            in_channels=3,
            edge_importance_weighting=True,
            **encoder_extra,
        )
    else:
        encoder = MultiStreamSTGCN(
            num_class=10,
            in_channels=3,
            graph_args={"layout": "openpose", "strategy": "spatial"},
            edge_importance_weighting=True,
            **encoder_extra,
        )
    return CSLTModel(
        encoder=encoder,
        in_channels=768,
        out_channels=1024,
        num_classes=2005,
        temporal_adapter_type=args.temporal_adapter,
        temporal_adapter_bottleneck_channels=args.temporal_adapter_bottleneck,
        temporal_adapter_dropout=args.temporal_adapter_dropout,
        sequence_head=getattr(args, "sequence_head", "none"),
        seq_hidden=getattr(args, "seq_hidden", 256),
        seq_layers=getattr(args, "seq_layers", 2),
        seq_dropout=getattr(args, "seq_dropout", 0.2),
        holistic_context_head=getattr(args, "holistic_context_head", "none"),
        holistic_context_dropout=getattr(args, "holistic_context_dropout", 0.15),
    )


def main(argv=None):
    if sys.platform == "win32" and argv is None:
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer,
            encoding="utf-8",
            line_buffering=True,
        )
        sys.stderr = io.TextIOWrapper(
            sys.stderr.buffer,
            encoding="utf-8",
            line_buffering=True,
        )
    args = build_arg_parser().parse_args(argv)
    validate_args(args)
    if (args.require_cuda or args.cuda_memory_fraction is not None) and not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this run but is unavailable')
    if args.cuda_memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    set_random_seed(args.seed)

    fused_kd_weight = (
        args.kd_weight
        if args.fused_kd_weight is None
        else args.fused_kd_weight
    )
    fused_teacher_cache_root = (
        args.fused_teacher_cache_root or args.teacher_cache_root
    )
    kd_enabled = fused_kd_weight > 0 or args.hand_kd_weight > 0
    sequence_mode = args.kd_type == 'ctc_sequence'
    frame_kd_enabled = fused_kd_weight > 0 and not sequence_mode

    global_index_path = Path(args.global_index_path)
    if not global_index_path.is_absolute():
        global_index_path = PROJECT_ROOT / global_index_path
    with global_index_path.open("r", encoding="utf-8") as file:
        global_index = json.load(file)
    validated_sequence_cache = load_training_sequence_cache(args, global_index_path)
    sequence_cache_sha256 = validated_sequence_cache['source_sha256'] if validated_sequence_cache else None
    evaluation_config = None
    if args.eval_interval > 0:
        evaluation_config = build_dev_evaluation_config(args)
        evaluation_config.update({
            "global_index_sha256": hashlib.sha256(global_index_path.read_bytes()).hexdigest(),
            "gloss_vocab_sha256": hashlib.sha256(
                Path(args.student_gloss_vocab_path).read_bytes()
            ).hexdigest(),
            "skeleton_dir": str(Path(args.skeleton_dir).resolve()) if args.skeleton_dir else None,
            "hand42_skeleton_dir": (
                str(Path(args.hand42_skeleton_dir).resolve()) if args.hand42_skeleton_dir else None
            ),
        })
    resume_checkpoint = None
    resume_best = None
    if args.resume_checkpoint:
        resume_checkpoint = load_weights_only_checkpoint(args.resume_checkpoint)
        validate_resume_objective(resume_checkpoint, args.ctc_normalization, sequence_cache_sha256, args=args)
        previous_bn_policy = resume_checkpoint.get('run_metadata', {}).get('freeze_bn_stats', False)
        if args.freeze_bn_stats != previous_bn_policy:
            raise ValueError('Resume must preserve freeze_bn_stats; use a fresh initialization to change it')
        if "optimizer_state_dict" not in resume_checkpoint:
            raise ValueError(
                "--resume_checkpoint requires a full epoch checkpoint; "
                "use --load_model_checkpoint for selection-only checkpoints."
            )
        resume_best = load_resume_selection(
            resume_checkpoint, args.resume_checkpoint, evaluation_config,
        )
    train_sample_ids = [
        sample_id
        for sample_id, metadata in global_index.items()
        if metadata.get("subset") == "train"
    ]
    validated_fused_cache = None
    if frame_kd_enabled:
        validated_fused_cache = validate_cache_for_training(
            fused_teacher_cache_root,
            train_sample_ids,
            require_features=False,
            require_logits=True,
        )
    validated_hand_cache = None
    if args.hand_kd_weight > 0:
        validated_hand_cache = validate_cache_for_training(
            args.hand_teacher_cache_root,
            train_sample_ids,
            require_features=False,
            require_logits=True,
        )
    feat_kd_weight = float(getattr(args, "feat_kd_weight", 0.0))
    hybrid_win_weight = float(getattr(args, "hybrid_window_kd_weight", 0.0))
    hybrid_frame_enabled = bool(feat_kd_weight > 0 or hybrid_win_weight > 0)
    validated_feat_cache = None
    if hybrid_frame_enabled:
        validated_feat_cache = validate_cache_for_training(
            args.feat_kd_cache_root,
            train_sample_ids,
            require_features=feat_kd_weight > 0,
            require_logits=hybrid_win_weight > 0,
        )

    work_dir = Path(args.work_dir)
    continuing_in_place = bool(
        args.resume_checkpoint
        and Path(args.resume_checkpoint).resolve().parent == work_dir.resolve()
    )
    if not continuing_in_place and (
        (work_dir / "run_metadata.json").exists()
        or (work_dir / "best_model_by_dev_wer.pt").exists()
        or any(work_dir.glob("epoch_*_loss_*.pt"))
    ):
        raise ValueError("Training output already exists; choose a new --work_dir or resume it.")
    work_dir.mkdir(parents=True, exist_ok=True)
    if argv is None:
        sys.stdout = DualLogger(sys.stdout, work_dir / "train.log")
        sys.stderr = DualLogger(sys.stderr, work_dir / "train.log")

    transform = build_training_transform(args)
    dataset_kwargs = {
        "global_index_path": str(global_index_path),
        "in_channels": 3,
        "skeleton_dir": args.skeleton_dir,
        "hand42_skeleton_dir": args.hand42_skeleton_dir,
        "expected_num_points": 77 if args.skeleton_layout == "holistic77" else 42,
        "load_teacher": False,
        "cache_limit": int(getattr(args, "cache_limit", 2048)),
    }
    train_dataset = CSLTDataset(
        subset="train",
        teacher_features_dir=(
            validated_feat_cache["features"]
            if (validated_feat_cache and feat_kd_weight > 0)
            else None
        ),
        teacher_logits_dir=(
            validated_fused_cache["logits"]
            if validated_fused_cache
            else (
                validated_feat_cache["logits"]
                if (validated_feat_cache and hybrid_win_weight > 0)
                else None
            )
        ),
        load_teacher_logits=bool(frame_kd_enabled or hybrid_win_weight > 0),
        sequence_candidates=validated_sequence_cache['records'] if validated_sequence_cache else None,
        hand_teacher_logits_dir=(
            validated_hand_cache["logits"]
            if validated_hand_cache
            else None
        ),
        load_hand_teacher_logits=args.hand_kd_weight > 0,
        load_teacher_features=bool(feat_kd_weight > 0),
        teacher_num_classes=2005,
        teacher_feature_dim=int(getattr(args, "teacher_feature_dim", 512)),
        allow_conditional_frame_teacher=hybrid_frame_enabled,
        transform=transform,
        **dataset_kwargs,
    )
    concat_prob = float(getattr(args, "concat_augment_probability", 0.0))
    if concat_prob > 0.0:
        from src.common.transforms.cslt_concat_augment import ConcatAugmentDataset
        train_dataset = ConcatAugmentDataset(
            train_dataset,
            probability=concat_prob,
            bridge_frames=int(getattr(args, "concat_bridge_frames", 4)),
            max_total_frames=int(getattr(args, "concat_max_frames", 320)),
            skeleton_layout=args.skeleton_layout,
        )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=cslt_collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        generator=generator,
    )
    dev_loader = None
    id_to_gloss = None
    if args.eval_interval > 0:
        dev_dataset = CSLTDataset(subset="dev", **dataset_kwargs)
        dev_loader = DataLoader(
            dev_dataset,
            batch_size=args.eval_batch_size,
            shuffle=False,
            collate_fn=cslt_collate_fn,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
            generator=torch.Generator().manual_seed(args.seed),
        )
        with Path(args.student_gloss_vocab_path).open("r", encoding="utf-8") as file:
            vocab = json.load(file)["vocab"]
        id_to_gloss = {value: key for key, value in vocab.items()}

    model = build_model(args)
    reference_checkpoint_hash = None
    if args.kd_type == 'ctc_selective':
        reference_checkpoint_hash = hashlib.sha256(Path(args.load_model_checkpoint).read_bytes()).hexdigest()
    if args.load_model_checkpoint:
        load_model_checkpoint(model, args.load_model_checkpoint)
    elif args.load_hand42_model_checkpoint:
        load_hand42_checkpoint_into_holistic77(
            model,
            args.load_hand42_model_checkpoint,
        )
    elif args.load_weights:
        load_pretrained_weights(model, args.load_weights)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if args.skeleton_layout == "holistic77":
        set_holistic_part_mode(model, args.holistic_parts)
    kd_reference = make_kd_reference(model) if args.kd_type == 'ctc_selective' else None
    reference_state_hash = model_state_sha256(kd_reference) if kd_reference is not None else None
    if kd_reference is not None and reference_checkpoint_hash != hashlib.sha256(
        Path(args.load_model_checkpoint).read_bytes()
    ).hexdigest():
        raise RuntimeError('Reference checkpoint changed during loading')
    teacher_map = torch.arange(2005) if kd_enabled and not sequence_mode else None
    local_gloss_freq_power = float(getattr(args, "local_gloss_freq_power", 0.0))
    local_gloss_class_weights = None
    if getattr(args, "local_gloss_weight", 0.0) > 0 and local_gloss_freq_power > 0.0:
        from src.student_model.architecture.local_gloss_classification import (
            build_smoothed_inverse_freq_weights,
        )
        train_gloss_counts = build_train_gloss_counts(global_index)
        local_gloss_class_weights = build_smoothed_inverse_freq_weights(
            train_gloss_counts,
            num_classes=2005,
            blank_id=2004,
            power=local_gloss_freq_power,
        )
    aux_aed_weight = float(getattr(args, "aux_aed_weight", 0.0))
    aux_aed_layers = int(getattr(args, "aux_aed_layers", 2))
    aux_aed_label_smoothing = float(getattr(args, "aux_aed_label_smoothing", 0.1))
    aux_aed_r2l_weight = float(getattr(args, "aux_aed_r2l_weight", 0.3))
    seq_feat_dim = 2 * int(getattr(args, 'seq_hidden', 256))
    aux_aed_nhead = 8
    for candidate_heads in (8, 4, 2, 1):
        if seq_feat_dim % candidate_heads == 0:
            aux_aed_nhead = candidate_heads
            break
    # Auxiliary initialization must not change the main model's dropout RNG stream.
    with torch.random.fork_rng(devices=[]):
        loss_function = MultiTaskLoss(
            ctc_weight=1.0,
            kd_weight=fused_kd_weight,
            hand_kd_weight=args.hand_kd_weight,
            ce_weight=args.ce_weight,
            kd_temperature=args.kd_temperature,
            ctc_blank=2004,
            teacher_to_student_map=teacher_map,
            student_num_classes=2005,
            teacher_blank=2004,
            kd_exclude_blank=False,
            kd_type=args.kd_type,
            ctc_normalization=args.ctc_normalization,
            kd_window_radius=args.kd_window_radius,
            kd_blank_frame_weight=args.kd_blank_frame_weight,
            kd_gloss_min_confidence=args.kd_gloss_min_confidence,
            kd_preserve_weight=args.kd_preserve_weight,
            aux_ctc_weight=args.aux_ctc_weight,
            aux_ctc_infeasible_policy=args.aux_ctc_infeasible_policy,
            local_gloss_weight=getattr(args, 'local_gloss_weight', 0.0),
            local_gloss_min_confidence=getattr(args, 'local_gloss_min_confidence', .3),
            local_gloss_min_frames=getattr(args, 'local_gloss_min_frames', 1),
            local_gloss_class_weights=local_gloss_class_weights,
            conv_ctc_weight=getattr(args, 'conv_ctc_weight', 0.0),
            va_weight=getattr(args, 'va_weight', 0.0),
            va_temperature=getattr(args, 'va_temperature', 8.0),
            feat_kd_weight=feat_kd_weight,
            student_feat_dim=seq_feat_dim,
            teacher_feat_dim=int(getattr(args, 'teacher_feature_dim', 512)),
            hybrid_window_kd_weight=hybrid_win_weight,
            hybrid_window_radius=args.kd_window_radius,
            hybrid_blank_weight=args.kd_blank_frame_weight,
            aux_aed_weight=aux_aed_weight,
            aux_aed_d_model=seq_feat_dim,
            aux_aed_layers=aux_aed_layers,
            aux_aed_nhead=aux_aed_nhead,
            aux_aed_dropout=float(getattr(args, 'seq_dropout', 0.2)),
            aux_aed_label_smoothing=aux_aed_label_smoothing,
            aux_aed_r2l_weight=aux_aed_r2l_weight,
        ).to(device)
    local_gloss_warmstart = load_local_gloss_checkpoint(
        model, loss_function, args, resume_checkpoint=resume_checkpoint,
    )
    mwer_criterion = build_mwer_criterion(args)
    if mwer_criterion is not None:
        mwer_criterion = mwer_criterion.to(device)
    optimizer = build_optimizer(
        model,
        args.optimizer,
        args.lr,
        args.encoder_lr_scale,
        args.weight_decay,
        anchor_lr_scale=args.anchor_lr_scale,
        extra_parameters=loss_function.parameters(),
        adapter_lr_scale=getattr(args, "adapter_lr_scale", 1.0),
        sequence_head_lr_scale=getattr(args, "sequence_head_lr_scale", 1.0),
    )
    scheduler = None
    if args.lr_scheduler == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=args.lr_scheduler_factor,
            patience=args.lr_scheduler_patience,
            min_lr=args.min_lr,
        )
    elif args.lr_scheduler == "cosine":
        min_lr_ratio = min(args.min_lr / args.lr, 1.0)
        scheduler = optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=make_cosine_warmup_lambda(
                epochs=args.epochs,
                warmup_epochs=getattr(args, "warmup_epochs", 0),
                min_lr_ratio=min_lr_ratio,
            ),
        )
    ema_decay = float(getattr(args, "ema_decay", 0.0))
    ema_bn_decay = float(getattr(args, "ema_bn_decay", 0.0))
    ema_warmup = not bool(getattr(args, "no_ema_warmup", False))
    ema = (
        ModelEMA(model, decay=ema_decay, warmup=ema_warmup, bn_buffer_decay=ema_bn_decay)
        if ema_decay > 0.0
        else None
    )
    amp_init_scale = getattr(args, 'amp_init_scale', 65536.0)
    scaler_kwargs = {'init_scale': amp_init_scale} if amp_init_scale != 65536.0 else {}
    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16, **scaler_kwargs)
    early_stopping = DevWEREarlyStopping(
        args.early_stopping_patience,
        args.early_stopping_min_delta,
        args.early_stopping_start_epoch,
    )
    start_epoch = 0
    best_ctc_loss = float("inf")
    best_dev_wer = float("inf")
    if resume_checkpoint is not None:
        checkpoint = resume_checkpoint
        saved_recipe = checkpoint.get('run_metadata', {}).get('task2_training_config')
        current_recipe = task2_training_config(args)
        if saved_recipe is not None and saved_recipe != current_recipe:
            raise ValueError('Resume training augmentation/auxiliary recipe differs; start a new experiment')
        if saved_recipe is None and (args.aux_ctc_weight > 0 or args.temporal_augment_probability > 0):
            raise ValueError('Resume is missing the training augmentation/auxiliary recipe')
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if (
            args.aux_ctc_weight > 0
            or getattr(args, 'local_gloss_weight', 0.0) > 0
            or hybrid_frame_enabled
            or aux_aed_weight > 0
        ):
            if 'loss_state_dict' not in checkpoint:
                raise ValueError('Resume is missing trained auxiliary head weights')
            loss_function.load_state_dict(checkpoint['loss_state_dict'], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and checkpoint.get("scheduler_state_dict"):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if checkpoint.get("scaler_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        if ema is not None:
            if not checkpoint.get("ema_state_dict"):
                raise ValueError("Resume checkpoint is missing ema_state_dict")
            ema.load_state_dict(checkpoint["ema_state_dict"])
        elif checkpoint.get("ema_state_dict"):
            raise ValueError("Resume checkpoint has EMA state; pass matching --ema_decay")
        early_stopping.load_state_dict(checkpoint.get("early_stopping_state_dict", {}))
        start_epoch = int(checkpoint["epoch"])
        best_ctc_loss = float(checkpoint.get("best_ctc_loss", float("inf")))
        best_dev_wer = float(checkpoint.get("best_dev_wer", float("inf")))
        if resume_best is not None:
            if not continuing_in_place:
                torch.save(resume_best, work_dir / "best_model_by_dev_wer.pt")
            atomic_write_json(work_dir / "best_dev_metrics.json", {
                "epoch": resume_best["epoch"], **resume_best["dev_metrics"],
                "evaluation_config": evaluation_config,
            })

    anchor_parameters = list(iter_hand42_anchor_parameters(model))
    anchor_reference = (
        capture_parameter_reference(anchor_parameters)
        if anchor_parameters
        else None
    )

    bn_reference = None
    bn_initial = None
    if args.freeze_bn_stats:
        freeze_batchnorm_statistics(model)
        bn_reference = capture_batchnorm_statistics(model)
        bn_initial = batchnorm_statistics_diagnostics(model, bn_reference)
        if resume_checkpoint is not None and (
            resume_checkpoint.get('run_metadata', {}).get('bn_reference_sha256') != bn_initial['sha256']
        ):
            raise ValueError('Frozen BN statistics differ from the original resume reference')

    prev_run_metadata = (resume_checkpoint or {}).get("run_metadata", {})
    effective_load_model_checkpoint = (
        args.load_model_checkpoint
        if args.load_model_checkpoint is not None
        else prev_run_metadata.get("load_model_checkpoint")
    )
    effective_load_hand42_model_checkpoint = (
        args.load_hand42_model_checkpoint
        if args.load_hand42_model_checkpoint is not None
        else prev_run_metadata.get("load_hand42_model_checkpoint")
    )

    run_metadata = {
        'mwer_training_config': mwer_training_config(args),
        'ctc_normalization': args.ctc_normalization,
        'sequence_kd_cache': validated_sequence_cache['source_path'] if validated_sequence_cache else None,
        'sequence_kd_cache_sha256': sequence_cache_sha256,
        'sequence_kd_training_config': sequence_kd_training_config(args),
        'cuda_memory_fraction': args.cuda_memory_fraction,
        'require_cuda': args.require_cuda,
        "seed": args.seed,
        "method": f"ctc_dual_{args.kd_type}_kd" if kd_enabled else "ctc_only",
        "skeleton_layout": args.skeleton_layout,
        "skeleton_dir": args.skeleton_dir,
        "hand42_skeleton_dir": args.hand42_skeleton_dir,
        "kd_type": args.kd_type,
        "kd_weight": fused_kd_weight,
        "fused_kd_weight": fused_kd_weight,
        "hand_kd_weight": args.hand_kd_weight,
        "kd_temperature": args.kd_temperature,
        "kd_window_radius": args.kd_window_radius,
        "kd_blank_frame_weight": args.kd_blank_frame_weight,
        "kd_gloss_min_confidence": args.kd_gloss_min_confidence,
        "kd_alignment": "gt_occurrence_viterbi" if args.kd_type in {"ctc_gloss", "ctc_selective"} else None,
        "kd_preserve_weight": args.kd_preserve_weight if kd_reference is not None else 0.0,
        "kd_reference_checkpoint": str(Path(args.load_model_checkpoint).resolve()) if kd_reference is not None else None,
        "kd_reference_sha256": reference_checkpoint_hash,
        "kd_reference_state_sha256": reference_state_hash,
        "kd_reference_precision": "fp32_eval_no_grad" if kd_reference is not None else None,
        "kd_gate_decoder": "uncalibrated_greedy_edit_matches" if kd_reference is not None else None,
        "kd_gate_policy": "teacher_correct_reference_wrong;preserve_reference_correct" if kd_reference is not None else None,
        "kd_gate_tie_break": "diagonal_deletion_insertion" if kd_reference is not None else None,
        "kd_warmup_epochs": args.kd_warmup_epochs,
        "kd_decay_start_epoch": args.kd_decay_start_epoch,
        "kd_final_weight": args.kd_final_weight,
        "hand_kd_final_weight": args.hand_kd_final_weight,
        "teacher_cache_root": (
            str(validated_fused_cache["root"])
            if validated_fused_cache
            else None
        ),
        "teacher_cache_manifest_sha256": (
            validated_fused_cache["manifest_sha256"]
            if validated_fused_cache
            else None
        ),
        "fused_teacher_cache_root": (
            str(validated_fused_cache["root"])
            if validated_fused_cache
            else None
        ),
        "fused_teacher_cache_manifest_sha256": (
            validated_fused_cache["manifest_sha256"]
            if validated_fused_cache
            else None
        ),
        "hand_teacher_cache_root": (
            str(validated_hand_cache["root"])
            if validated_hand_cache
            else None
        ),
        "hand_teacher_cache_manifest_sha256": (
            validated_hand_cache["manifest_sha256"]
            if validated_hand_cache
            else None
        ),
        "optimizer": args.optimizer,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "encoder_lr_scale": args.encoder_lr_scale,
        "adapter_lr_scale": getattr(args, "adapter_lr_scale", 1.0),
        "sequence_head_lr_scale": getattr(args, "sequence_head_lr_scale", 1.0),
        "encoder_dropout": getattr(args, "encoder_dropout", 0.0),
        "encoder_arch": getattr(args, "encoder_arch", "stgcn"),
        "encoder_drop_path": getattr(args, "encoder_drop_path", 0.1),
        "sequence_head": getattr(args, "sequence_head", "none"),
        "seq_hidden": getattr(args, "seq_hidden", 256),
        "seq_layers": getattr(args, "seq_layers", 2),
        "seq_dropout": getattr(args, "seq_dropout", 0.2),
        "conv_ctc_weight": getattr(args, "conv_ctc_weight", 0.0),
        "va_weight": getattr(args, "va_weight", 0.0),
        "va_final_weight": getattr(args, "va_final_weight", None),
        "va_temperature": getattr(args, "va_temperature", 8.0),
        "warmup_epochs": getattr(args, "warmup_epochs", 0),
        "ema_decay": ema_decay,
        "ema_bn_decay": ema_bn_decay,
        "holistic_context_head": getattr(args, "holistic_context_head", "none"),
        "holistic_context_dropout": getattr(args, "holistic_context_dropout", 0.15),
        "aux_aed_weight": aux_aed_weight,
        "aux_aed_layers": aux_aed_layers,
        "aux_aed_label_smoothing": aux_aed_label_smoothing,
        "aux_aed_r2l_weight": aux_aed_r2l_weight,
        "local_gloss_freq_power": local_gloss_freq_power,
        "concat_augment_probability": concat_prob,
        "concat_bridge_frames": int(getattr(args, "concat_bridge_frames", 4)),
        "concat_max_frames": int(getattr(args, "concat_max_frames", 320)),
        "feat_kd_weight": feat_kd_weight,
        "hybrid_window_kd_weight": hybrid_win_weight,
        "time_mask_probability": getattr(args, "time_mask_probability", 0.0),
        "time_mask_max_masks": getattr(args, "time_mask_max_masks", 2),
        "time_mask_max_ratio": getattr(args, "time_mask_max_ratio", 0.1),
        "joint_drop_probability": getattr(args, "joint_drop_probability", 0.0),
        "joint_drop_min_fingers": getattr(args, "joint_drop_min_fingers", 1),
        "joint_drop_max_fingers": getattr(args, "joint_drop_max_fingers", 3),
        "joint_drop_hand_frame_ratio": getattr(args, "joint_drop_hand_frame_ratio", 0.05),
        "anchor_freeze_epochs": args.anchor_freeze_epochs,
        "anchor_lr_scale": args.anchor_lr_scale,
        "holistic_parts": args.holistic_parts,
        "evaluate_part_ablations": args.evaluate_part_ablations,
        "batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "epochs": args.epochs,
        "eval_interval": args.eval_interval,
        "evaluation_config": evaluation_config,
        "load_weights": args.load_weights,
        "load_model_checkpoint": effective_load_model_checkpoint,
        "load_hand42_model_checkpoint": effective_load_hand42_model_checkpoint,
        "resume_checkpoint": args.resume_checkpoint,
        "lr_scheduler": args.lr_scheduler,
        "lr_scheduler_factor": args.lr_scheduler_factor,
        "lr_scheduler_patience": args.lr_scheduler_patience,
        "min_lr": args.min_lr,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
        "early_stopping_start_epoch": args.early_stopping_start_epoch,
        "temporal_adapter_type": args.temporal_adapter,
        "temporal_adapter_bottleneck_channels": (
            args.temporal_adapter_bottleneck
        ),
        "temporal_adapter_dropout": args.temporal_adapter_dropout,
        "spatial_augment_probability": args.spatial_augment_probability,
        "spatial_augment_rotation_deg": args.spatial_augment_rotation_deg,
        "spatial_augment_scale_min": args.spatial_augment_scale_min,
        "spatial_augment_scale_max": args.spatial_augment_scale_max,
        "spatial_augment_translation": args.spatial_augment_translation,
        "fp16": args.fp16,
        "amp_init_scale": amp_init_scale,
        # Effective startup value, after checkpoint restore (1.0 without AMP).
        "amp_start_scale": float(scaler.get_scale()),
        "activation_offload": args.activation_offload,
        "freeze_bn_stats": args.freeze_bn_stats,
        "bn_reference_sha256": bn_initial['sha256'] if bn_initial else None,
        "bn_statistics_buffer_count": bn_initial['num_buffers'] if bn_initial else 0,
        'task2_training_config': task2_training_config(args),
        'aux_ctc_weight': args.aux_ctc_weight,
        'local_gloss_training_config': local_gloss_training_config(args),
        'local_gloss_initial_state_sha256': (
            model_state_sha256(loss_function.local_gloss)
            if loss_function.local_gloss is not None else None
        ),
        'training_only_auxiliary_parameters': sum(p.numel() for p in loss_function.parameters()),
        'deployment_student_parameters': sum(p.numel() for p in model.parameters()),
        'torch_threads': torch.get_num_threads(),
        'cache_limit': int(getattr(args, 'cache_limit', 2048)),
        'save_dev_predictions': args.save_dev_predictions,
        'expected_initial_dev_wer': args.expected_initial_dev_wer,
    }
    if local_gloss_warmstart is not None:
        run_metadata['local_gloss_warmstart'] = local_gloss_warmstart
    atomic_write_json(work_dir / "run_metadata.json", run_metadata)
    print("Run metadata: " + json.dumps(run_metadata, ensure_ascii=False))

    if dev_loader is not None and resume_checkpoint is None:
        eval_model = ema.module if ema is not None else model
        baseline_metrics, baseline_ablations = evaluate_training_dev(
            eval_model, dev_loader, device, id_to_gloss, args, 0,
        )
        validate_initial_dev_wer(baseline_metrics, args.expected_initial_dev_wer)
        best_dev_wer, _ = update_best_dev_checkpoint(
            eval_model, baseline_metrics, best_dev_wer, work_dir, 0,
            run_metadata=run_metadata,
        )
        atomic_write_json(work_dir / "dev_metrics_epoch_0.json", {
            "epoch": 0, "ctc": baseline_metrics,
            "part_ablations": baseline_ablations,
            "evaluation_config": evaluation_config,
            "anchor_relative_drift": 0.0 if anchor_reference is not None else None,
            "holistic_gate_diagnostics": collect_holistic_gate_diagnostics(eval_model),
            "bn_statistics": bn_initial,
            "ema_evaluated": ema is not None,
        })
        if scheduler is not None and args.lr_scheduler == "plateau":
            scheduler.step(baseline_metrics["wer"])
        early_stopping.step(baseline_metrics["wer"], 0)
        print(f"Epoch 0 baseline Dev WER={best_dev_wer:.4f}% (FP32 {args.eval_decoder})")

    warmup_report = (resume_checkpoint.get('auxiliary_warmup') if resume_checkpoint else None)
    if resume_checkpoint is None and args.aux_ctc_warmup_steps:
        warmup_report = warmup_auxiliary_ctc(model, loss_function, train_loader, device, args)
        atomic_write_json(work_dir / 'auxiliary_warmup.json', warmup_report)
    run_metadata['auxiliary_warmup'] = warmup_report
    run_metadata['amp_overflow_policy'] = 'skip_accumulated_update_backoff_log_fail_after_3_consecutive'
    run_metadata['resume_rng_exact'] = False if resume_checkpoint else None
    atomic_write_json(work_dir / 'run_metadata.json', run_metadata)
    amp_overflow_total = int((resume_checkpoint or {}).get('amp_overflow_total', 0))
    consecutive_overflows = 0
    trainable_parameters = [p for group in optimizer.param_groups for p in group['params']]
    max_batches = args.max_train_batches or len(train_loader)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        anchor_frozen = bool(
            anchor_reference is not None
            and epoch < args.anchor_freeze_epochs
        )
        if anchor_reference is not None:
            set_hand42_anchor_trainable(model, not anchor_frozen)
        if args.freeze_bn_stats:
            freeze_batchnorm_statistics(model)
        optimizer.zero_grad()
        loss_function.kd_weight = kd_weight_for_epoch(
            fused_kd_weight,
            epoch + 1,
            args.epochs,
            args.kd_warmup_epochs,
            args.kd_decay_start_epoch,
            args.kd_final_weight,
        )
        loss_function.hand_kd_weight = kd_weight_for_epoch(
            args.hand_kd_weight,
            epoch + 1,
            args.epochs,
            args.kd_warmup_epochs,
            args.kd_decay_start_epoch,
            args.hand_kd_final_weight,
        )
        va_base = float(getattr(args, "va_weight", 0.0))
        va_final = getattr(args, "va_final_weight", None)
        if va_base > 0.0 and va_final is not None:
            prog = min(max(float(epoch) / max(args.epochs - 1, 1), 0.0), 1.0)
            loss_function.va_weight = float(va_final) + 0.5 * (va_base - float(va_final)) * (1.0 + math.cos(math.pi * prog))
        totals = []
        ctc_values = []
        conv_ctc_values = []
        va_values = []
        feat_kd_values = []
        hybrid_win_kd_values = []
        kd_values = []
        hand_kd_values = []
        preserve_kd_values = []
        auxiliary_values = []
        aux_aed_values = []
        local_gloss_values = []
        local_gloss_diagnostics = {}
        mwer_values = []
        mwer_diagnostics = {}
        auxiliary_gradient_report = None
        auxiliary_infeasible_ids = []
        amp_overflow_events = []
        accumulated_samples = []
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        kd_alignment_diagnostics = {}
        for batch_index, batch in enumerate(train_loader):
            if batch_index >= max_batches:
                break
            accumulated_samples.append(dict(batch=batch_index + 1, sample_ids=list(batch['vids']),
                                            input_lengths=batch['input_lengths'].tolist()))
            with training_batch_diagnostics(work_dir, epoch + 1, batch_index + 1, batch, device):
                (
                    joints,
                    bones,
                    motion,
                    input_lengths,
                    gloss_ids,
                    gloss_lengths,
                    teacher_logits,
                    teacher_lengths,
                    hand_teacher_logits,
                    hand_teacher_lengths,
                ) = prepare_input(
                    batch,
                    device,
                    args.skeleton_layout,
                    load_teacher_logits=bool(frame_kd_enabled or hybrid_win_weight > 0),
                    load_hand_teacher_logits=args.hand_kd_weight > 0,
                )
                student_lengths = (input_lengths - 1) // 4 + 1
                reference_logits = None
                if kd_reference is not None:
                    with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
                        reference_logits = kd_reference(joints=joints.float(), bones=bones.float(),
                                                        motion=motion.float())["ctc_logits"]
                with training_activation_context(args.activation_offload, device):
                    with torch.cuda.amp.autocast(enabled=args.fp16):
                        if getattr(model, "supports_output_lengths", False):
                            outputs = model(
                                joints=joints,
                                bones=bones,
                                motion=motion,
                                output_lengths=student_lengths,
                            )
                        else:
                            outputs = model(
                                joints=joints,
                                bones=bones,
                                motion=motion,
                            )
                    with torch.cuda.amp.autocast(enabled=False):
                        losses = loss_function(
                            student_logits=outputs["ctc_logits"].float(),
                            teacher_logits=(
                                teacher_logits.float()
                                if teacher_logits is not None
                                else None
                            ),
                            gloss_ids=gloss_ids,
                            student_lengths=student_lengths,
                            teacher_lengths=teacher_lengths,
                            gloss_lengths=gloss_lengths,
                            hand_teacher_logits=(
                                hand_teacher_logits.float()
                                if hand_teacher_logits is not None
                                else None
                            ),
                            hand_teacher_lengths=hand_teacher_lengths,
                            reference_logits=reference_logits,
                            reference_lengths=student_lengths if reference_logits is not None else None,
                            branch_features=outputs.get('branch_features'),
                            input_lengths=input_lengths,
                            sequence_candidates=batch.get('sequence_candidates'),
                            encoder_features=outputs.get('encoder_feat'),
                            conv_logits=(
                                outputs["conv_logits"].float()
                                if "conv_logits" in outputs
                                else None
                            ),
                            student_seq_feat=(
                                outputs["seq_feat"].float()
                                if "seq_feat" in outputs and (feat_kd_weight > 0 or aux_aed_weight > 0)
                                else None
                            ),
                            teacher_feats=(
                                batch["teacher_feats"].to(device=device, dtype=torch.float32)
                                if feat_kd_weight > 0
                                else None
                            ),
                            teacher_feat_lengths=(
                                batch["teacher_feature_lengths"].to(device=device)
                                if feat_kd_weight > 0
                                else None
                            ),
                            temporal_unscaled=(
                                batch["temporal_unscaled"].to(device=device)
                                if "temporal_unscaled" in batch
                                else None
                            ),
                            kd_valid_mask=(
                                batch["kd_valid"].to(device=device)
                                if "kd_valid" in batch
                                else None
                            ),
                        )
                        if mwer_criterion is not None:
                            mwer_loss, batch_mwer_diagnostics = compute_mwer_training_loss(
                                outputs['ctc_logits'].float(), input_lengths, gloss_ids, gloss_lengths,
                                weight=args.mwer_weight, criterion=mwer_criterion,
                                beam_width=args.mwer_beam_width, token_top_k=args.mwer_token_top_k,
                            )
                            losses['mwer'] = mwer_loss
                            losses['total'] = losses['total'] + args.mwer_weight * mwer_loss
                if not all(torch.isfinite(x).all() for x in losses.values()):
                    raise RuntimeError('Non-finite training loss')
                if loss_function.auxiliary_ctc is not None:
                    auxiliary_infeasible_ids.extend(batch['vids'][i] for i in
                        loss_function.auxiliary_ctc.last_diagnostics['infeasible_indices'])
                    if batch_index == 0:
                        auxiliary_gradient_report = auxiliary_gradient_diagnostics(
                            losses, outputs['branch_features'], args.aux_ctc_weight)
                        print('Auxiliary branch gradient diagnostics: ' + json.dumps(auxiliary_gradient_report), flush=True)
                scaler.scale(losses["total"] / args.accumulation_steps).backward()
                should_step = (
                    (batch_index + 1) % args.accumulation_steps == 0
                    or batch_index + 1 == max_batches
                    or batch_index + 1 == len(train_loader)
                )
                if should_step:
                    step_report = step_optimizer_with_grad_scaler(optimizer, scaler, trainable_parameters)
                    if step_report['skipped']:
                        amp_overflow_total += 1
                        consecutive_overflows += 1
                        event = dict(epoch=epoch + 1, **step_report, samples=accumulated_samples,
                                     total_skipped_updates=amp_overflow_total,
                                     consecutive_skipped_updates=consecutive_overflows)
                        amp_overflow_events.append(event)
                        with (work_dir / 'amp_overflow_events.jsonl').open('a', encoding='utf-8') as stream:
                            stream.write(json.dumps(event) + '\n')
                        print('AMP skipped accumulated update: ' + json.dumps(event), flush=True)
                        if consecutive_overflows >= 3:
                            raise RuntimeError('Three consecutive AMP overflows; inspect saved sample diagnostics')
                    else:
                        consecutive_overflows = 0
                        if ema is not None:
                            ema.update(model)
                    accumulated_samples = []
                    optimizer.zero_grad()
            if bn_reference is not None and batch_index == 0:
                first_bn = batchnorm_statistics_diagnostics(model, bn_reference)
                if first_bn['changed_buffers'] or not first_bn['all_bn_eval']:
                    raise RuntimeError('Fixed BN invariant failed after first training batch')
                print('BN statistics after first batch: ' + json.dumps(first_bn))
            totals.append(float(losses["total"].detach()))
            ctc_values.append(float(losses["ctc"].detach()))
            conv_ctc_values.append(float(losses.get("conv_ctc", torch.tensor(0.0)).detach()))
            va_values.append(float(losses.get("va", torch.tensor(0.0)).detach()))
            feat_kd_values.append(float(losses.get("feat_kd", torch.tensor(0.0)).detach()))
            hybrid_win_kd_values.append(float(losses.get("hybrid_window_kd", torch.tensor(0.0)).detach()))
            kd_values.append(float(losses.get("kd", torch.tensor(0.0)).detach()))
            preserve_kd_values.append(float(losses.get('preserve_kd', torch.tensor(0.0)).detach()))
            auxiliary_values.append(float(losses.get('aux_ctc', torch.tensor(0.0)).detach()))
            aux_aed_values.append(float(losses.get('aux_aed', torch.tensor(0.0)).detach()))
            local_gloss_values.append(float(losses.get('local_gloss', torch.tensor(0.0)).detach()))
            if mwer_criterion is not None:
                mwer_values.append(float(losses['mwer'].detach()))
                for key, value in batch_mwer_diagnostics.items():
                    mwer_diagnostics[key] = mwer_diagnostics.get(key, 0) + value
                with (work_dir / 'mwer_batches.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(dict(epoch=epoch + 1, batch=batch_index + 1,
                                                 mwer_loss=mwer_values[-1],
                                                 weighted_mwer_loss=args.mwer_weight * mwer_values[-1],
                                                 mwer_diagnostics=batch_mwer_diagnostics)) + '\n')
            for key, value in loss_function.last_local_gloss_diagnostics.items():
                local_gloss_diagnostics[key] = local_gloss_diagnostics.get(key, 0) + value
            hand_kd_values.append(
                float(losses.get("hand_kd", torch.tensor(0.0)).detach())
            )
            for branch, values in loss_function.last_kd_diagnostics.items():
                aggregate = kd_alignment_diagnostics.setdefault(branch, {})
                for key, value in values.items():
                    aggregate[key] = aggregate.get(key, 0) + value
            if (batch_index + 1) % 10 == 0:
                print(
                    f"Epoch [{epoch + 1:02d}/{args.epochs:02d}] "
                    f"Batch [{batch_index + 1:04d}/{max_batches:04d}] "
                    f"CTC={ctc_values[-1]:.6f} "
                    f"ConvCTC={conv_ctc_values[-1]:.6f} "
                    f"VA={va_values[-1]:.6f} "
                    f"FusedKD={kd_values[-1]:.6f} "
                    f"HandKD={hand_kd_values[-1]:.6f} "
                    f"PreserveKD={preserve_kd_values[-1]:.6f} "
                    f"AuxCTC={auxiliary_values[-1]:.6f} "
                    f"AuxAED={aux_aed_values[-1]:.6f} "
                    f"FusedWeight={loss_function.kd_weight:.6f} "
                    f"HandWeight={loss_function.hand_kd_weight:.6f} "
                    f"Total={totals[-1]:.6f}"
                )
                if kd_alignment_diagnostics:
                    print("Gloss KD alignment: " + json.dumps(kd_alignment_diagnostics))
                if local_gloss_diagnostics:
                    coverage = local_gloss_diagnostics.get('accepted_tokens', 0) / max(local_gloss_diagnostics.get('total_tokens', 0), 1)
                    print(f'LocalGloss={local_gloss_values[-1]:.6f} coverage={coverage:.6f}: '
                          + json.dumps(local_gloss_diagnostics))
                if mwer_values:
                    print(f'MWER={mwer_values[-1]:.6f}: ' + json.dumps(mwer_diagnostics))

        mean_total = float(np.mean(totals))
        mean_ctc = float(np.mean(ctc_values))
        mean_conv_ctc = float(np.mean(conv_ctc_values))
        mean_va = float(np.mean(va_values))
        mean_feat_kd = float(np.mean(feat_kd_values)) if feat_kd_values else 0.0
        mean_hybrid_win_kd = float(np.mean(hybrid_win_kd_values)) if hybrid_win_kd_values else 0.0
        mean_kd = float(np.mean(kd_values))
        epoch_lrs = {
            group.get("name", f"group_{idx}"): float(group["lr"])
            for idx, group in enumerate(optimizer.param_groups)
        }
        if scheduler is not None and args.lr_scheduler == "cosine":
            scheduler.step()
        mean_hand_kd = float(np.mean(hand_kd_values))
        mean_preserve_kd = float(np.mean(preserve_kd_values))
        mean_auxiliary = float(np.mean(auxiliary_values))
        mean_aux_aed = float(np.mean(aux_aed_values))
        mean_local_gloss = float(np.mean(local_gloss_values))
        mean_mwer = float(np.mean(mwer_values)) if mwer_values else 0.0
        if mwer_criterion is not None:
            atomic_write_json(work_dir / f'mwer_metrics_epoch_{epoch + 1}.json', {
                'epoch': epoch + 1, 'mwer_loss': mean_mwer,
                'weighted_mwer_loss': args.mwer_weight * mean_mwer,
                'mwer_diagnostics': mwer_diagnostics,
                'mwer_training_config': mwer_training_config(args),
            })
            print(f'MWER epoch loss={mean_mwer:.6f}: ' + json.dumps(mwer_diagnostics))
        if local_gloss_diagnostics:
            print(f'Local gloss epoch loss={mean_local_gloss:.6f}: ' + json.dumps(local_gloss_diagnostics))
        reference_unchanged = None
        if kd_reference is not None:
            reference_unchanged = (
                model_state_sha256(kd_reference) == reference_state_hash
                and all(not module.training for module in kd_reference.modules())
                and all(not p.requires_grad and p.grad is None for p in kd_reference.parameters())
            )
            if not reference_unchanged:
                raise RuntimeError('Frozen KD reference invariant failed')
            print('Selective KD reference unchanged; diagnostics: ' + json.dumps(kd_alignment_diagnostics))
        print(
            f"Epoch {epoch + 1} finished: CTC={mean_ctc:.6f}, "
            f"ConvCTC={mean_conv_ctc:.6f}, VA={mean_va:.6f}, "
            f"FusedKD={mean_kd:.6f}, HandKD={mean_hand_kd:.6f}, "
            f"PreserveKD={mean_preserve_kd:.6f}, "
            f"AuxAED={mean_aux_aed:.6f}, "
            f"Total={mean_total:.6f}"
        )
        anchor_drift = (
            relative_parameter_drift(
                iter_hand42_anchor_parameters(model),
                anchor_reference,
            )
            if anchor_reference is not None
            else None
        )
        gate_diagnostics = collect_holistic_gate_diagnostics(model)
        if anchor_drift is not None:
            print(
                f"Anchor frozen={anchor_frozen}, "
                f"relative drift={anchor_drift:.8f}"
            )
        if gate_diagnostics:
            print(
                "Holistic gates: "
                + json.dumps(gate_diagnostics, ensure_ascii=False)
            )

        bn_diagnostics = None
        if bn_reference is not None:
            bn_diagnostics = batchnorm_statistics_diagnostics(model, bn_reference)
            if bn_diagnostics['changed_buffers'] or not bn_diagnostics['all_bn_eval']:
                raise RuntimeError('Fixed BN invariant failed at end of training epoch')
            print('BN statistics at epoch end: ' + json.dumps(bn_diagnostics))

        dev_metrics = None
        part_ablations = None
        stop_training = False
        if dev_loader is not None and (
            (epoch + 1) % args.eval_interval == 0 or epoch + 1 == args.epochs
        ):
            eval_model = ema.module if ema is not None else model
            dev_metrics, part_ablations = evaluate_training_dev(
                eval_model, dev_loader, device, id_to_gloss, args, epoch + 1,
            )
            atomic_write_json(
                work_dir / f"dev_metrics_epoch_{epoch + 1}.json",
                {
                    "epoch": epoch + 1,
                    "ctc": dev_metrics,
                    "evaluation_config": evaluation_config,
                    "part_ablations": part_ablations,
                    "anchor_relative_drift": anchor_drift,
                    "holistic_gate_diagnostics": gate_diagnostics,
                    "kd_alignment_diagnostics": kd_alignment_diagnostics,
                    "kd_reference_unchanged": reference_unchanged,
                    "preserve_kd_loss": mean_preserve_kd,
                    "bn_statistics": bn_diagnostics,
                    'aux_ctc_loss': mean_auxiliary,
                    'aux_aed_loss': mean_aux_aed,
                    'conv_ctc_loss': mean_conv_ctc,
                    'va_loss': mean_va,
                    'feat_kd_loss': mean_feat_kd,
                    'hybrid_window_kd_loss': mean_hybrid_win_kd,
                    'epoch_lrs': epoch_lrs,
                    'ema_evaluated': ema is not None,
                    'ema_num_updates': ema.num_updates if ema is not None else 0,
                    'local_gloss_loss': mean_local_gloss,
                    'local_gloss_diagnostics': local_gloss_diagnostics,
                    'mwer_loss': mean_mwer,
                    'mwer_diagnostics': mwer_diagnostics,
                    'mwer_training_config': mwer_training_config(args),
                    'auxiliary_gradient_diagnostics': auxiliary_gradient_report,
                    'auxiliary_infeasible_sample_ids': auxiliary_infeasible_ids,
                    'training_memory': training_memory_snapshot(device),
                    'amp_overflow_events': amp_overflow_events,
                    'amp_overflow_total': amp_overflow_total,
                },
            )
            best_dev_wer, improved = update_best_dev_checkpoint(
                eval_model,
                dev_metrics,
                best_dev_wer,
                work_dir,
                epoch + 1,
                run_metadata=run_metadata,
            )
            print(f"Dev WER={dev_metrics['wer']:.4f}%")
            if scheduler is not None and args.lr_scheduler == "plateau":
                scheduler.step(dev_metrics["wer"])
            stop_training = early_stopping.step(dev_metrics["wer"], epoch + 1)
            if improved:
                print(f"Updated best Dev-WER checkpoint: {best_dev_wer:.4f}%")

        ctc_improved = mean_ctc < best_ctc_loss
        best_ctc_loss = min(best_ctc_loss, mean_ctc)
        checkpoint = {
            "checkpoint_version": 9,
            'amp_overflow_total': amp_overflow_total,
            'amp_overflow_events': amp_overflow_events,
            "evaluation_config": evaluation_config,
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema.state_dict() if ema is not None else None,
            "optimizer_state_dict": optimizer.state_dict(),
            'loss_state_dict': loss_function.state_dict(),
            'auxiliary_warmup': warmup_report,
            'aux_ctc_loss': mean_auxiliary,
            'aux_aed_loss': mean_aux_aed,
            'conv_ctc_loss': mean_conv_ctc,
            'va_loss': mean_va,
            'feat_kd_loss': mean_feat_kd,
            'hybrid_window_kd_loss': mean_hybrid_win_kd,
            'epoch_lrs': epoch_lrs,
            'local_gloss_loss': mean_local_gloss,
            'local_gloss_diagnostics': local_gloss_diagnostics,
            'mwer_loss': mean_mwer,
            'mwer_diagnostics': mwer_diagnostics,
            'mwer_training_config': mwer_training_config(args),
            'auxiliary_gradient_diagnostics': auxiliary_gradient_report,
            'auxiliary_infeasible_sample_ids': auxiliary_infeasible_ids,
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "scaler_state_dict": scaler.state_dict(),
            "early_stopping_state_dict": early_stopping.state_dict(),
            "best_ctc_loss": best_ctc_loss,
            "best_dev_wer": best_dev_wer,
            "loss": mean_total,
            "ctc_loss": mean_ctc,
            "kd_loss": mean_kd,
            "fused_kd_loss": mean_kd,
            "hand_kd_loss": mean_hand_kd,
            "kd_alignment_diagnostics": kd_alignment_diagnostics,
            "kd_reference_unchanged": reference_unchanged,
            "preserve_kd_loss": mean_preserve_kd,
            "kd_preserve_weight": args.kd_preserve_weight if kd_reference is not None else 0.0,
            "bn_statistics": bn_diagnostics,
            "kd_weight": loss_function.kd_weight,
            "fused_kd_weight": loss_function.kd_weight,
            "hand_kd_weight": loss_function.hand_kd_weight,
            "anchor_frozen": anchor_frozen,
            "anchor_relative_drift": anchor_drift,
            "holistic_gate_diagnostics": gate_diagnostics,
            "dev_metrics": dev_metrics,
            "part_ablations": part_ablations,
            "run_metadata": run_metadata,
        }
        checkpoint_path = work_dir / f"epoch_{epoch + 1}_loss_{mean_total:.4f}.pt"
        torch.save(checkpoint, checkpoint_path)
        if ctc_improved:
            torch.save(model.state_dict(), work_dir / "best_model.pt")
        if stop_training:
            print(f"Early stopping at epoch {epoch + 1}.")
            break


if __name__ == "__main__":
    main()
