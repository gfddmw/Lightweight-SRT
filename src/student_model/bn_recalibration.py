#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Clean-Train BatchNorm recalibration (batch_size=1) and checkpoint averaging."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn

from src.student_model.evaluate_cslt import prepare_evaluation_input


def parameter_state_sha256(model: nn.Module) -> str:
    """Compute SHA256 over trainable/registered parameters (excluding buffers)."""
    digest = hashlib.sha256()
    for name, param in sorted(model.named_parameters()):
        val = param.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str((val.dtype, tuple(val.shape))).encode("ascii"))
        digest.update(val.numpy().tobytes())
    return digest.hexdigest()


def extract_checkpoint_weights(
    checkpoint_or_path,
    *,
    prefer_ema: bool = True,
) -> dict[str, torch.Tensor]:
    """Extract either EMA shadow state_dict or raw model_state_dict."""
    if isinstance(checkpoint_or_path, (str, Path)):
        try:
            payload = torch.load(checkpoint_or_path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(checkpoint_or_path, map_location="cpu")
    else:
        payload = checkpoint_or_path

    if not isinstance(payload, dict):
        raise ValueError("Checkpoint payload must be a dictionary")

    if prefer_ema:
        ema_state = payload.get("ema_state_dict")
        if isinstance(ema_state, dict) and isinstance(ema_state.get("module_state_dict"), dict):
            return {
                k.removeprefix("module."): v.detach().cpu().clone()
                for k, v in ema_state["module_state_dict"].items()
            }

    state = payload.get("model_state_dict") or payload.get("state_dict")
    if state is None:
        if all(isinstance(v, torch.Tensor) for v in payload.values()):
            state = payload
        else:
            raise ValueError("Checkpoint does not contain model_state_dict")
    return {
        k.removeprefix("module."): v.detach().cpu().clone()
        for k, v in state.items()
    }


def average_state_dicts(
    state_dicts: Iterable[dict[str, torch.Tensor]],
    weights: list[float] | None = None,
) -> dict[str, torch.Tensor]:
    """Compute weighted average of floating-point tensors in FP64 without precision loss."""
    states = list(state_dicts)
    if len(states) < 2:
        raise ValueError("average_state_dicts requires at least 2 state_dicts")
    if weights is None:
        weights = [1.0 / len(states)] * len(states)
    else:
        if len(weights) != len(states):
            raise ValueError("weights length must match state_dicts count")
        total_w = float(sum(weights))
        if total_w <= 0.0 or any(w < 0.0 for w in weights):
            raise ValueError("weights must be non-negative with positive sum")
        weights = [float(w) / total_w for w in weights]

    ref_keys = set(states[0].keys())
    for idx, st in enumerate(states[1:], start=1):
        if set(st.keys()) != ref_keys:
            raise ValueError(f"State dict {idx} keys do not match state dict 0")

    averaged: dict[str, torch.Tensor] = {}
    for key in states[0].keys():
        first = states[0][key]
        for idx, st in enumerate(states[1:], start=1):
            if st[key].shape != first.shape or st[key].dtype != first.dtype:
                raise ValueError(f"Shape/dtype mismatch at {key} in state dict {idx}")
        if first.is_floating_point():
            acc = torch.zeros_like(first, dtype=torch.float64)
            for w, st in zip(weights, states):
                acc.add_(st[key].to(dtype=torch.float64), alpha=w)
            averaged[key] = acc.to(dtype=first.dtype)
        else:
            averaged[key] = first.clone()
    return averaged


def recalibrate_batchnorm_stats(
    model: nn.Module,
    dataloader,
    device: torch.device,
    *,
    skeleton_layout: str = "hand42",
    max_samples: int | None = None,
) -> dict:
    """Recompute exact cumulative BN running stats over unaugmented Train clips at batch_size=1.

    Strictly rejects batch_size > 1 or padded frames so zero-padded tails can
    never contaminate BatchNorm1d/BatchNorm2d running_mean and running_var.
    All non-BN modules (including Dropout and LSTM) stay in eval() mode, and
    all model parameters remain bitwise identical.
    """
    if max_samples is not None and int(max_samples) <= 0:
        raise ValueError("max_samples must be positive when specified")

    bn_modules: list[tuple[str, nn.modules.batchnorm._BatchNorm]] = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and module.track_running_stats
    ]
    if not bn_modules:
        raise ValueError("Model contains no BatchNorm layers with track_running_stats=True")

    saved_training = {name: module.training for name, module in model.named_modules()}
    saved_momentum = {name: module.momentum for name, module in bn_modules}
    before_means = {name: module.running_mean.detach().cpu().float().clone() for name, module in bn_modules}
    before_vars = {name: module.running_var.detach().cpu().float().clone() for name, module in bn_modules}
    sha_before = parameter_state_sha256(model)

    processed = 0
    try:
        model.eval()
        for _, bn in bn_modules:
            bn.reset_running_stats()
            bn.momentum = None  # Exact cumulative moving average 1 / N
            bn.train(True)

        with torch.no_grad():
            for batch in dataloader:
                bsz = int(batch["joints"].shape[0])
                if bsz != 1:
                    raise ValueError(
                        f"BN recalibration requires batch_size=1 to prevent padding contamination, got {bsz}"
                    )
                seq_t = int(batch["joints"].shape[2])
                true_t = int(batch["input_lengths"][0].item())
                if seq_t != true_t or true_t <= 0:
                    raise ValueError(
                        f"BN recalibration detected padded or empty sequence: tensor T={seq_t}, input_length={true_t}"
                    )

                joints, bones, motion, input_lengths, _, _ = prepare_evaluation_input(
                    batch,
                    device,
                    skeleton_layout=skeleton_layout,
                )
                output_lengths = (input_lengths - 1) // 4 + 1
                if getattr(model, "supports_output_lengths", False):
                    _ = model(
                        joints=joints,
                        bones=bones,
                        motion=motion,
                        output_lengths=output_lengths,
                    )
                else:
                    _ = model(joints=joints, bones=bones, motion=motion)

                processed += 1
                if max_samples is not None and processed >= int(max_samples):
                    break

        if processed == 0:
            raise ValueError("BN recalibration received 0 samples from dataloader")

        for name, bn in bn_modules:
            if not torch.isfinite(bn.running_mean).all() or not torch.isfinite(bn.running_var).all():
                raise RuntimeError(f"Non-finite BN running statistics after recalibration in {name}")
            if (bn.running_var < 0).any():
                raise RuntimeError(f"Negative BN running_var after recalibration in {name}")
    finally:
        for name, module in model.named_modules():
            module.train(saved_training[name])
        for name, bn in bn_modules:
            bn.momentum = saved_momentum[name]

    sha_after = parameter_state_sha256(model)
    if sha_after != sha_before:
        raise RuntimeError("Parameter SHA256 changed during BN recalibration!")

    mean_shifts = []
    var_rel_shifts = []
    for name, bn in bn_modules:
        after_m = bn.running_mean.detach().cpu().float()
        after_v = bn.running_var.detach().cpu().float()
        mean_shifts.append(float((after_m - before_means[name]).abs().mean().item()))
        var_rel_shifts.append(
            float(((after_v - before_vars[name]).abs() / before_vars[name].clamp(min=1e-6)).mean().item())
        )

    return {
        "num_samples": processed,
        "num_bn_layers": len(bn_modules),
        "param_sha256": sha_after,
        "mean_abs_running_mean_shift": float(sum(mean_shifts) / len(mean_shifts)),
        "max_abs_running_mean_shift": float(max(mean_shifts)),
        "mean_rel_running_var_shift": float(sum(var_rel_shifts) / len(var_rel_shifts)),
        "max_rel_running_var_shift": float(max(var_rel_shifts)),
    }
