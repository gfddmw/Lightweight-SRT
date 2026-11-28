"""Exponential Moving Average (EMA) wrapper for CSLT student weights."""

import copy
import math
import torch


class ModelEMA:
    """Maintain an FP32 shadow copy of model weights updated after optimizer steps.

    Floating-point parameters are updated with exponential decay (with optional
    timm-style warmup so newly initialized heads do not lag behind early steps).
    Buffers (such as BatchNorm running statistics and graph adjacency matrices)
    are copied directly so eval-mode statistics stay consistent.
    """

    def __init__(self, model, decay=0.999, warmup=True, bn_buffer_decay=0.0):
        decay = float(decay)
        bn_buffer_decay = float(bn_buffer_decay)
        if not math.isfinite(decay) or not 0.0 < decay < 1.0:
            raise ValueError("ema decay must be finite and in (0, 1)")
        if not math.isfinite(bn_buffer_decay) or (
            bn_buffer_decay != 0.0 and not 0.0 < bn_buffer_decay < 1.0
        ):
            raise ValueError("bn_buffer_decay must be 0 or in (0, 1)")
        self.decay = decay
        self.warmup = bool(warmup)
        self.bn_buffer_decay = bn_buffer_decay
        self.num_updates = 0
        self.module = copy.deepcopy(model).eval().requires_grad_(False)

    def current_decay(self):
        if not self.warmup:
            return self.decay
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    @torch.no_grad()
    def update(self, model):
        self.num_updates += 1
        d = self.current_decay()
        ema_params = dict(self.module.named_parameters())
        for name, param in model.named_parameters():
            target = ema_params[name]
            src = param.detach()
            if target.is_floating_point():
                target.mul_(d).add_(src.to(dtype=target.dtype, device=target.device), alpha=1.0 - d)
            else:
                target.copy_(src.to(device=target.device))
        ema_buffers = dict(self.module.named_buffers())
        bn_d = min(self.bn_buffer_decay, d) if self.bn_buffer_decay > 0.0 else 0.0
        for name, buf in model.named_buffers():
            target = ema_buffers[name]
            src = buf.detach()
            if (
                bn_d > 0.0
                and target.is_floating_point()
                and name.endswith(("running_mean", "running_var"))
            ):
                target.mul_(bn_d).add_(src.to(dtype=target.dtype, device=target.device), alpha=1.0 - bn_d)
            else:
                target.copy_(src.to(device=target.device))

    def state_dict(self):
        return {
            "decay": self.decay,
            "warmup": self.warmup,
            "bn_buffer_decay": self.bn_buffer_decay,
            "num_updates": self.num_updates,
            "module_state_dict": self.module.state_dict(),
        }

    def load_state_dict(self, state):
        self.decay = float(state["decay"])
        self.warmup = bool(state.get("warmup", True))
        self.bn_buffer_decay = float(state.get("bn_buffer_decay", 0.0))
        self.num_updates = int(state["num_updates"])
        self.module.load_state_dict(state["module_state_dict"], strict=True)
        self.module.eval().requires_grad_(False)
