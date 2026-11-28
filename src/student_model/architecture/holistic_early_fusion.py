#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Next-gen mobile-fast anti-overfit Early-Fusion Dual-Hand-Separated holistic77 encoder.

Solves all three structural bottlenecks of the legacy 15M-param static ST-GCN:
1. Never averages Left & Right hands symmetrically: encodes Left (21 pts) and
   Right (21 pts) with role embeddings and concatenates ``[F_L, F_R, F_L - F_R]``
   right at Layer 1.
2. Early-fuses scale-normalized hand-to-shoulder/nose/chin anchors, bimanual
   vectors, 26-point facial/lip dynamics, and explicit presence masks from Frame 0.
3. Uses GroupNorm / LayerNorm (ZERO BatchNorm batch=2 jitter) + Multi-Scale
   Depthwise-Separable TCN (exact ``(T-1)//4+1`` downsampling matching MSKA) +
   Pre-LN Multi-Head Self-Attention. Plugs directly into ``CSLTModel`` (outputs
   ``[B, T_out, 768]``) and ``CslDailyAndroidWrapper`` for fast ``.ptl`` export.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.student_model.architecture.cslt_model import HolisticContextHead


class DropPath(nn.Module):
    """Stochastic depth per sample along residual branches."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep).div_(keep)
        return x * mask


class MultiScaleDSTCNBlock(nn.Module):
    """Multi-scale (k=5 + k=9) depthwise-separable temporal block with GroupNorm & SE."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dropout: float = 0.2,
        drop_path: float = 0.1,
    ):
        super().__init__()
        half = out_channels // 2
        self.pw_in = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(16, out_channels),
            nn.GELU(),
        )
        self.dw_k5 = nn.Conv1d(
            half, half, kernel_size=5, stride=stride, padding=2, groups=half, bias=False
        )
        self.dw_k9 = nn.Conv1d(
            out_channels - half, out_channels - half, kernel_size=9, stride=stride, padding=4,
            groups=out_channels - half, bias=False,
        )
        self.gn_mid = nn.GroupNorm(16, out_channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.pw_out = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(16, out_channels),
        )
        # Lightweight temporal channel gating (SE)
        se_hidden = max(out_channels // 8, 32)
        self.se = nn.Sequential(
            nn.Conv1d(out_channels, se_hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(se_hidden, out_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(16, out_channels),
            )
        else:
            self.shortcut = nn.Identity()
        self.drop_path = DropPath(drop_path)
        self.half = half

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        h = self.pw_in(x)
        h1 = self.dw_k5(h[:, : self.half, :])
        h2 = self.dw_k9(h[:, self.half :, :])
        h = self.drop(self.act(self.gn_mid(torch.cat([h1, h2], dim=1))))
        h = self.pw_out(h)
        scale = self.se(h.mean(dim=-1, keepdim=True))
        return self.act(residual + self.drop_path(h * scale))


class PreLNTemporalAttentionBlock(nn.Module):
    """Lightweight global self-attention + FFN block (PyTorch 1.13 Lite / TorchScript-safe)."""

    def __init__(self, dim: int = 512, num_heads: int = 8, dropout: float = 0.2, drop_path: float = 0.1):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)
        self.dp1 = DropPath(drop_path)

        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )
        self.dp2 = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, steps, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, steps, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, T, D]
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, steps, dim)
        out = self.proj_drop(self.proj(out))
        x = x + self.dp1(out)
        x = x + self.dp2(self.ffn(self.norm2(x)))
        return x


class HolisticEarlyFusionEncoder(nn.Module):
    """Mobile-fast holistic77 Early-Fusion encoder outputting ``[B, T_out, 768]``."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 768,
        dropout: float = 0.2,
        drop_path: float = 0.1,
    ):
        super().__init__()
        if int(in_channels) != 3:
            raise ValueError("HolisticEarlyFusionEncoder expects 3D xyz streams (in_channels=3)")
        self.output_channels = int(out_channels)
        hand_raw_dim = 21 * 3 * 3  # joints + bones + motion for 21 hand landmarks = 189

        # Shared spatial hand stem + learned Left/Right role embeddings (never averaged!)
        self.hand_stem = nn.Sequential(
            nn.Conv1d(hand_raw_dim, 192, kernel_size=1, bias=False),
            nn.GroupNorm(16, 192),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Conv1d(192, 192, kernel_size=3, padding=1, groups=192, bias=False),
            nn.Conv1d(192, 192, kernel_size=1, bias=False),
            nn.GroupNorm(16, 192),
            nn.GELU(),
        )
        self.left_role_emb = nn.Parameter(torch.randn(1, 192, 1) * 0.02)
        self.right_role_emb = nn.Parameter(torch.randn(1, 192, 1) * 0.02)
        self.dual_hand_proj = nn.Sequential(
            nn.Conv1d(192 * 3, 384, kernel_size=1, bias=False),
            nn.GroupNorm(16, 384),
            nn.GELU(),
        )

        # Geometric body-anchor + 26-pt face + lip aperture stem (286 dims)
        self.geom_stem = nn.Sequential(
            nn.Conv1d(HolisticContextHead.RAW_DIM, 256, kernel_size=1, bias=False),
            nn.GroupNorm(16, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Conv1d(256, 256, kernel_size=3, padding=1, groups=256, bias=False),
            nn.Conv1d(256, 256, kernel_size=1, bias=False),
            nn.GroupNorm(16, 256),
            nn.GELU(),
        )

        # Early fusion (384 + 256 = 640 -> 512) + 4 Multi-Scale DS-TCN blocks (4x exact downsampling)
        self.fuse_in = nn.Sequential(
            nn.Conv1d(384 + 256, 512, kernel_size=1, bias=False),
            nn.GroupNorm(16, 512),
            nn.GELU(),
        )
        self.stage1 = MultiScaleDSTCNBlock(512, 512, stride=1, dropout=dropout, drop_path=drop_path * 0.25)
        self.stage2 = MultiScaleDSTCNBlock(512, 512, stride=2, dropout=dropout, drop_path=drop_path * 0.50)
        self.stage3 = MultiScaleDSTCNBlock(512, 512, stride=1, dropout=dropout, drop_path=drop_path * 0.75)
        self.stage4 = MultiScaleDSTCNBlock(512, 512, stride=2, dropout=dropout, drop_path=drop_path)

        # Global temporal context via Pre-LN Self-Attention + projection to 768 for CSLTModel
        self.attn_block = PreLNTemporalAttentionBlock(dim=512, num_heads=8, dropout=dropout, drop_path=drop_path)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, self.output_channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    @staticmethod
    def _pack_hand(joints: torch.Tensor, bones: torch.Tensor, motion: torch.Tensor, start: int, end: int) -> torch.Tensor:
        # Each stream: [B, 3, T, 77, 1] -> slice [B, 3, T, 21] -> cat -> [B, 189, T]
        bsz, _, steps, _, _ = joints.shape
        j = joints[:, :, :, start:end, 0]
        b = bones[:, :, :, start:end, 0]
        m = motion[:, :, :, start:end, 0]
        cat = torch.cat([j, b, m], dim=1)  # [B, 9, T, 21]
        return cat.permute(0, 1, 3, 2).reshape(bsz, -1, steps)

    def forward(
        self,
        joints: torch.Tensor,
        bones: torch.Tensor,
        motion: torch.Tensor,
        return_sequence: bool = True,
    ) -> torch.Tensor:
        # Left hand [9:30], Right hand [30:51]
        lh_raw = self._pack_hand(joints, bones, motion, 9, 30)
        rh_raw = self._pack_hand(joints, bones, motion, 30, 51)
        f_l = self.hand_stem(lh_raw) + self.left_role_emb
        f_r = self.hand_stem(rh_raw) + self.right_role_emb
        hands = self.dual_hand_proj(torch.cat([f_l, f_r, f_l - f_r], dim=1))  # [B, 384, T]

        geom_raw = HolisticContextHead._extract_frame_features(joints, motion)
        geom = self.geom_stem(geom_raw)  # [B, 256, T]

        x = self.fuse_in(torch.cat([hands, geom], dim=1))  # [B, 512, T]
        x = self.stage1(x)
        x = self.stage2(x)  # (T+1)//2
        x = self.stage3(x)
        x = self.stage4(x)  # (T-1)//4 + 1

        x = x.permute(0, 2, 1)  # [B, T_out, 512]
        x = self.attn_block(x)
        seq = self.out_proj(x)  # [B, T_out, 768]
        if return_sequence:
            return seq
        return seq.mean(dim=1)
