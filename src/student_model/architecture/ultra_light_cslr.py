#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Ultra-lightweight 20x+ mobile CSLR student architecture (`UltraLightCSLR`).

Designed specifically for >=20x pure-CPU ONNX Runtime Mobile acceleration over the
30.83M 3-stream ST-GCN baseline while preserving full holistic77 signal:
1. Single-stream 9-channel early fusion `[joints, bones, motion]` (eliminates 3x stream cost).
2. 2-layer compact Hand Spatial-Graph Stem (`9 -> 48 -> 64`) on left & right hands using
   2D MatMul with MediaPipe hand adjacency, followed by 4-region learned spatial pooling
   and asymmetric bimanual fusion `[F_L, F_R, F_L - F_R]`.
3. Compact 286-dim holistic body/face/anchor geometry branch (`HolisticContextHead` features).
4. 4x downsampling Multi-Scale Depthwise-Separable 1D TCN (`(T-1)//4 + 1`, exact teacher stride-4
   alignment) operating purely on 1D temporal sequences (eliminating the 21x node multiplier).
5. 3-layer compact Conformer (`d_model=256`, `heads=4`, `k=7`) + CTC head (~3.4M deploy params,
   ~4 MiB INT8 ONNX, ~5-9 ms on 4T CPU at T=96).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.skeleton_layouts import HOLISTIC77_PARENT
from src.student_model.architecture.cslt_model import (
    ConformerLiteBlock,
    HolisticContextHead,
)
from src.student_model.architecture.utils.graph import Graph


class CompactHandGraphBlock(nn.Module):
    """Lightweight Spatial-Graph (2D MatMul) + Depthwise-Separable Temporal Conv block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_subsets: int = 3,
        num_nodes: int = 21,
        t_kernel: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.K = int(num_subsets)
        self.V = int(num_nodes)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.edge_importance = nn.Parameter(torch.ones(self.K, self.V, self.V))
        # Aggregate spatial neighbors first when in_channels <= out_channels (saves memory & FLOPs)
        self.gcn_pw = nn.Conv2d(self.K * self.in_channels, self.out_channels, kernel_size=1, bias=False)
        self.gn1 = nn.GroupNorm(min(8, self.out_channels), self.out_channels)
        self.tcn_dw = nn.Conv2d(
            self.out_channels,
            self.out_channels,
            kernel_size=(t_kernel, 1),
            padding=(t_kernel // 2, 0),
            groups=self.out_channels,
            bias=False,
        )
        self.tcn_pw = nn.Conv2d(self.out_channels, self.out_channels, kernel_size=1, bias=False)
        self.gn2 = nn.GroupNorm(min(8, self.out_channels), self.out_channels)
        self.drop = nn.Dropout(dropout)
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.GroupNorm(min(8, out_channels), out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        # x: [N, C_in, T, V], A: [K, V, V]
        N, C, T, V = x.shape
        res = self.shortcut(x)
        A_eff = A * self.edge_importance  # [K, V, V]
        A_mat = A_eff.permute(1, 0, 2).reshape(V, self.K * V)
        h = torch.matmul(x.reshape(N * C * T, V), A_mat)
        h = (
            h.reshape(N, C, T, self.K, V)
            .permute(0, 3, 1, 2, 4)
            .reshape(N, self.K * C, T, V)
        )
        h = F.gelu(self.gn1(self.gcn_pw(h)))
        h = self.tcn_pw(self.tcn_dw(h))
        h = self.drop(self.gn2(h))
        return F.gelu(h + res)


class CompactDSTCNBlock(nn.Module):
    """Multi-scale (k=5 + k=9) depthwise-separable 1D temporal block with GroupNorm."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dropout: float = 0.15,
    ):
        super().__init__()
        if out_channels % 2 != 0:
            raise ValueError(f"out_channels must be even, got {out_channels}")
        half = out_channels // 2
        self.half = half
        self.pw_in = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(min(16, out_channels), out_channels),
            nn.GELU(),
        )
        self.dw_k5 = nn.Conv1d(
            half, half, kernel_size=5, stride=stride, padding=2, groups=half, bias=False
        )
        self.dw_k9 = nn.Conv1d(
            out_channels - half,
            out_channels - half,
            kernel_size=9,
            stride=stride,
            padding=4,
            groups=out_channels - half,
            bias=False,
        )
        self.gn_mid = nn.GroupNorm(min(16, out_channels), out_channels)
        self.pw_out = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(min(16, out_channels), out_channels),
        )
        self.drop = nn.Dropout(dropout)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(min(16, out_channels), out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        h = self.pw_in(x)
        h1 = self.dw_k5(h[:, : self.half, :])
        h2 = self.dw_k9(h[:, self.half :, :])
        h = self.drop(F.gelu(self.gn_mid(torch.cat([h1, h2], dim=1))))
        h = self.pw_out(h)
        return F.gelu(res + h)


class UltraLightCSLR(nn.Module):
    """End-to-end ultra-lightweight holistic77 CSLR model targeting >=20x ONNX CPU speedup."""

    def __init__(
        self,
        num_classes: int = 2005,
        hand_channels: tuple[int, int] = (48, 64),
        hand_regions: int = 4,
        hand_embed_dim: int = 256,
        geom_dim: int = 128,
        tcn_channels: tuple[int, int, int] = (256, 320, 384),
        d_model: int = 256,
        num_heads: int = 4,
        conformer_layers: int = 3,
        conformer_kernel: int = 7,
        dropout: float = 0.15,
        teacher_feat_dim: int = 512,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.d_model = int(d_model)
        self.tcn_out_dim = int(tcn_channels[-1])

        parents = HOLISTIC77_PARENT.tolist()
        self.register_buffer(
            "parent_idx",
            torch.tensor([p if p >= 0 else 0 for p in parents], dtype=torch.long),
        )
        self.register_buffer(
            "has_parent_mask",
            torch.tensor([1.0 if p >= 0 else 0.0 for p in parents], dtype=torch.float32).view(
                1, 1, 1, 77
            ),
        )

        hand_graph = Graph(layout="mediapipe_hand", strategy="spatial")
        A_hand = torch.tensor(hand_graph.A, dtype=torch.float32, requires_grad=False)
        self.register_buffer("A_hand", A_hand)
        K, V, _ = A_hand.shape

        # Stage 1: Compact 2-layer hand graph stem on 9-channel [joint, bone, motion]
        self.hand_gcn1 = CompactHandGraphBlock(9, hand_channels[0], K, V, t_kernel=5, dropout=dropout * 0.5)
        self.hand_gcn2 = CompactHandGraphBlock(hand_channels[0], hand_channels[1], K, V, t_kernel=5, dropout=dropout * 0.5)
        # Learned 4-region spatial pooling [21 -> 4] (replaces mean-only pooling with zero overhead)
        self.node_pool = nn.Parameter(torch.full((V, hand_regions), 1.0 / float(V)))
        per_hand_dim = hand_channels[1] * hand_regions
        self.bimanual_proj = nn.Sequential(
            nn.Conv1d(per_hand_dim * 3, hand_embed_dim, kernel_size=1, bias=False),
            nn.GroupNorm(min(16, hand_embed_dim), hand_embed_dim),
            nn.GELU(),
        )

        # Stage 2: Holistic body/face/bimanual geometric stem (286 -> geom_dim)
        self.geom_proj = nn.Sequential(
            nn.Conv1d(HolisticContextHead.RAW_DIM, geom_dim, kernel_size=1, bias=False),
            nn.GroupNorm(min(16, geom_dim), geom_dim),
            nn.GELU(),
        )

        # Stage 3: 4x downsampling Multi-Scale Depthwise-Separable 1D TCN
        c0, c1, c2 = tcn_channels
        self.tcn = nn.Sequential(
            CompactDSTCNBlock(hand_embed_dim + geom_dim, c0, stride=1, dropout=dropout),
            CompactDSTCNBlock(c0, c1, stride=2, dropout=dropout),
            CompactDSTCNBlock(c1, c1, stride=1, dropout=dropout),
            CompactDSTCNBlock(c1, c2, stride=2, dropout=dropout),
            CompactDSTCNBlock(c2, c2, stride=1, dropout=dropout),
        )

        # Stage 4: Compact 3-layer Conformer sequence head at stride-4
        self.seq_in_norm = nn.LayerNorm(c2)
        self.seq_in_proj = nn.Linear(c2, d_model)
        self.conformer_blocks = nn.ModuleList(
            [
                ConformerLiteBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    conv_kernel=conformer_kernel,
                    dropout=dropout,
                )
                for _ in range(conformer_layers)
            ]
        )
        self.seq_out_norm = nn.LayerNorm(d_model)
        self.seq_ctc_head = nn.Linear(d_model, num_classes)

        # Training-only auxiliary heads (never traced in ONNX deploy wrapper)
        self.conv_ctc_head = nn.Linear(c2, num_classes)
        self.feat_kd_proj = nn.Linear(d_model, teacher_feat_dim)

    def _derive_streams(
        self,
        joints: torch.Tensor,
        bones: Optional[torch.Tensor] = None,
        motion: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        j4 = joints.squeeze(-1)  # [B, 3, T, 77]
        if bones is None:
            parent_j = j4.index_select(3, self.parent_idx)
            b4 = (j4 - parent_j) * self.has_parent_mask
        else:
            b4 = bones.squeeze(-1)
        if motion is None:
            zero_first = torch.zeros_like(j4[:, :, :1, :])
            m4 = torch.cat([zero_first, j4[:, :, 1:, :] - j4[:, :, :-1, :]], dim=2)
        else:
            m4 = motion.squeeze(-1)
        return j4, b4, m4

    def _forward_backbone(
        self,
        joints: torch.Tensor,
        bones: Optional[torch.Tensor] = None,
        motion: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = joints.shape[0]
        j4, b4, m4 = self._derive_streams(joints, bones, motion)

        # 9-channel left/right hands: [2B, 9, T, 21]
        s9 = torch.cat([j4, b4, m4], dim=1)  # [B, 9, T, 77]
        lh = s9[:, :, :, 9:30]
        rh = s9[:, :, :, 30:51]
        hb = torch.cat([lh, rh], dim=0)  # [2B, 9, T, 21]

        h = self.hand_gcn1(hb, self.A_hand)
        h = self.hand_gcn2(h, self.A_hand)  # [2B, C2, T, 21]
        N2, C2, T, V = h.shape
        # Learned 4-region pooling: [2B*C2*T, 21] @ [21, R] -> [2B, C2*R, T]
        pooled = torch.matmul(h.reshape(N2 * C2 * T, V), self.node_pool)
        pooled = pooled.reshape(N2, C2, T, -1).permute(0, 1, 3, 2).reshape(N2, -1, T)
        fl = pooled[:B]
        fr = pooled[B:]
        hand_feat = self.bimanual_proj(torch.cat([fl, fr, fl - fr], dim=1))  # [B, hand_embed_dim, T]

        # Holistic geometry features: [B, 286, T] -> [B, geom_dim, T]
        raw_geom = HolisticContextHead._extract_frame_features(joints, m4.unsqueeze(-1))
        geom_feat = self.geom_proj(raw_geom)

        fused = torch.cat([hand_feat, geom_feat], dim=1)  # [B, hand+geom, T]
        tcn_feat = self.tcn(fused).transpose(1, 2)  # [B, T_out, c2]

        seq = self.seq_in_proj(self.seq_in_norm(tcn_feat))  # [B, T_out, d_model]
        valid_mask = None
        if lengths is not None:
            steps = seq.shape[1]
            out_lens = ((lengths.to(device=seq.device) - 1) // 4 + 1).clamp(min=1, max=steps)
            pos = torch.arange(steps, device=seq.device).unsqueeze(0)
            valid_mask = (pos < out_lens.unsqueeze(1)).unsqueeze(-1)
            seq = seq * valid_mask.to(seq.dtype)
        for blk in self.conformer_blocks:
            seq = blk(seq, valid_mask=valid_mask)
        seq = self.seq_out_norm(seq)
        if valid_mask is not None:
            seq = seq * valid_mask.to(seq.dtype)
        return tcn_feat, seq

    def forward_logits_only(self, joints: torch.Tensor) -> torch.Tensor:
        """Pure deployment forward pass (zero training-only heads traced)."""
        _, seq = self._forward_backbone(joints)
        return self.seq_ctc_head(seq)

    def forward(
        self,
        joints: torch.Tensor,
        bones: Optional[torch.Tensor] = None,
        motion: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        tcn_feat, seq = self._forward_backbone(joints, bones, motion, lengths=lengths)
        conv_logits = self.conv_ctc_head(tcn_feat)
        ctc_logits = self.seq_ctc_head(seq)
        proj_feat = self.feat_kd_proj(seq)
        return {
            "ctc_logits": ctc_logits,
            "conv_logits": conv_logits,
            "seq_feat": seq,
            "proj_feat": proj_feat,
            "adapted_feat": tcn_feat,
        }


class UltraLightDeployWrapper(nn.Module):
    """ONNX deployment wrapper matching `[1, 3, T, 77, 1] -> [1, T_out, 2005]` contract."""

    def __init__(self, model: UltraLightCSLR):
        super().__init__()
        self.model = model

    def forward(self, joints: torch.Tensor) -> torch.Tensor:
        return self.model.forward_logits_only(joints)
