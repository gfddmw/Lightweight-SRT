"""Training-only bidirectional cross-attention gloss decoder (L2R + R2L).

Owned by ``MultiTaskLoss`` (never attached to ``CSLTModel``) so that Android
ONNX export contains zero decoder nodes or weights while training benefits
from dense bidirectional sequence supervision on encoder features.
"""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class BiDirectionalGlossAttentionDecoder(nn.Module):
    """Compact 2-layer Pre-LN L2R + R2L Transformer decoder for auxiliary AED loss."""

    def __init__(
        self,
        d_model: int = 512,
        vocab_size: int = 2005,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 1024,
        dropout: float = 0.2,
        max_len: int = 128,
        label_smoothing: float = 0.1,
        r2l_weight: float = 0.3,
        blank_id: int = 2004,
    ):
        super().__init__()
        if d_model <= 0 or nhead <= 0 or d_model % nhead != 0:
            raise ValueError(
                f"d_model ({d_model}) must be positive and divisible by nhead ({nhead})"
            )
        if vocab_size <= 1:
            raise ValueError("vocab_size must be > 1")
        if num_layers <= 0 or dim_feedforward <= 0:
            raise ValueError("num_layers and dim_feedforward must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if max_len < 2:
            raise ValueError("max_len must be >= 2")
        if not 0.0 <= float(label_smoothing) < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")
        if not 0.0 <= float(r2l_weight) <= 1.0:
            raise ValueError("r2l_weight must be in [0, 1]")

        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.dim_feedforward = int(dim_feedforward)
        self.dropout = float(dropout)
        self.max_len = int(max_len)
        self.label_smoothing = float(label_smoothing)
        self.r2l_weight = float(r2l_weight)
        self.blank_id = int(blank_id)

        # Internal sentinels
        self.pad_id = 0
        self.bos_id = self.vocab_size
        self.eos_id = self.vocab_size + 1
        self.total_vocab = self.vocab_size + 2
        if not (0 <= self.blank_id < self.vocab_size) or self.blank_id == self.pad_id:
            raise ValueError(
                f"blank_id ({self.blank_id}) must be in [0, {self.vocab_size}) "
                f"and distinct from pad_id ({self.pad_id})"
            )

        self.token_emb = nn.Embedding(
            self.total_vocab,
            self.d_model,
            padding_idx=self.pad_id,
        )
        self.pos_emb = nn.Embedding(self.max_len, self.d_model)
        self.emb_dropout = nn.Dropout(self.dropout)

        l2r_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.l2r_decoder = nn.TransformerDecoder(l2r_layer, num_layers=self.num_layers)
        self.l2r_norm = nn.LayerNorm(self.d_model)

        r2l_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.r2l_decoder = nn.TransformerDecoder(r2l_layer, num_layers=self.num_layers)
        self.r2l_norm = nn.LayerNorm(self.d_model)

        # Weight-tied projection head
        self.lm_head = nn.Linear(self.d_model, self.total_vocab, bias=False)
        self.lm_head.weight = self.token_emb.weight

        self._reset_embeddings()
        self.last_diagnostics: Dict[str, float | int] = {
            "l2r_loss": 0.0,
            "r2l_loss": 0.0,
            "total_target_tokens": 0,
        }

    def _reset_embeddings(self) -> None:
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.token_emb.weight[self.pad_id].zero_()
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)

    def _zero_loss_connected(self, memory: torch.Tensor) -> torch.Tensor:
        zero = memory[:0].sum().float()
        for param in self.parameters():
            if param.requires_grad:
                zero = zero + param.reshape(-1)[:0].sum().float()
        return zero

    def _embed_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        seq_len = token_ids.shape[1]
        pos = torch.arange(seq_len, device=token_ids.device).unsqueeze(0)
        emb = self.token_emb(token_ids) * math.sqrt(self.d_model) + self.pos_emb(pos)
        return self.emb_dropout(emb)

    def compute_loss(
        self,
        memory: torch.Tensor,
        memory_lengths: torch.Tensor,
        gloss_ids: torch.Tensor,
        gloss_lengths: torch.Tensor,
    ) -> torch.Tensor:
        if memory.ndim != 3:
            raise ValueError(f"memory must be 3D [B, T, D], got {tuple(memory.shape)}")
        bsz, mem_steps, feat_dim = memory.shape
        if feat_dim != self.d_model:
            raise ValueError(f"memory dim ({feat_dim}) != d_model ({self.d_model})")
        if memory_lengths.ndim != 1 or memory_lengths.shape[0] != bsz:
            raise ValueError(
                f"memory_lengths must be 1D [B={bsz}], got {tuple(memory_lengths.shape)}"
            )
        if gloss_ids.ndim != 2 or gloss_ids.shape[0] != bsz:
            raise ValueError(
                f"gloss_ids must be 2D [B={bsz}, U], got {tuple(gloss_ids.shape)}"
            )
        if gloss_lengths.ndim != 1 or gloss_lengths.shape[0] != bsz:
            raise ValueError(
                f"gloss_lengths must be 1D [B={bsz}], got {tuple(gloss_lengths.shape)}"
            )

        device = memory.device
        mem_lens = memory_lengths.to(device=device, dtype=torch.int64)
        g_lens = gloss_lengths.to(device=device, dtype=torch.int64)
        g_ids = gloss_ids.to(device=device, dtype=torch.int64)

        if (mem_lens < 0).any() or (mem_lens > mem_steps).any():
            raise ValueError(
                f"memory_lengths must be in [0, {mem_steps}], got {mem_lens.tolist()}"
            )
        if (g_lens < 0).any() or (g_lens > g_ids.shape[1]).any():
            raise ValueError(
                f"gloss_lengths must be in [0, {g_ids.shape[1]}], got {g_lens.tolist()}"
            )

        if int(g_lens.sum().item()) == 0:
            self.last_diagnostics = {
                "l2r_loss": 0.0,
                "r2l_loss": 0.0,
                "total_target_tokens": 0,
            }
            return self._zero_loss_connected(memory)

        active_mask = g_lens > 0
        mem_act = memory[active_mask]
        mem_lens_act = mem_lens[active_mask]
        g_ids_act = g_ids[active_mask]
        g_lens_act = g_lens[active_mask]

        if (mem_lens_act <= 0).any():
            raise ValueError(
                f"active samples must have memory_lengths >= 1, got {mem_lens_act.tolist()}"
            )

        # Strict memory padding isolation: zero padded tail values AND mask keys
        mem_pos = torch.arange(mem_steps, device=device).unsqueeze(0)
        mem_valid = mem_pos < mem_lens_act.unsqueeze(1)  # [B_act, T]
        memory_key_padding_mask = ~mem_valid
        mem_act = mem_act * mem_valid.unsqueeze(-1).to(mem_act.dtype)

        # Build L2R and R2L decoder inputs & targets
        clamped_lens = g_lens_act.clamp(max=self.max_len - 1)
        tok_pos = torch.arange(g_ids_act.shape[1], device=device).unsqueeze(0)
        active_tok_mask = tok_pos < clamped_lens.unsqueeze(1)
        active_tokens = g_ids_act[active_tok_mask]
        if (
            (active_tokens < 0).any()
            or (active_tokens >= self.vocab_size).any()
            or (active_tokens == self.blank_id).any()
            or (active_tokens == self.pad_id).any()
        ):
            raise ValueError(
                f"Active gloss_ids must be in [0, {self.vocab_size}) and exclude "
                f"pad_id ({self.pad_id}) and blank_id ({self.blank_id})"
            )
        max_tgt_len = int(clamped_lens.max().item()) + 1
        act_bsz = mem_act.shape[0]

        l2r_in = torch.full((act_bsz, max_tgt_len), self.pad_id, dtype=torch.int64, device=device)
        l2r_tgt = torch.full((act_bsz, max_tgt_len), self.pad_id, dtype=torch.int64, device=device)
        r2l_in = torch.full((act_bsz, max_tgt_len), self.pad_id, dtype=torch.int64, device=device)
        r2l_tgt = torch.full((act_bsz, max_tgt_len), self.pad_id, dtype=torch.int64, device=device)

        for idx in range(act_bsz):
            u = int(clamped_lens[idx].item())
            seq = g_ids_act[idx, :u]
            rev_seq = torch.flip(seq, dims=(0,))

            l2r_in[idx, 0] = self.bos_id
            l2r_in[idx, 1 : u + 1] = seq
            l2r_tgt[idx, :u] = seq
            l2r_tgt[idx, u] = self.eos_id

            r2l_in[idx, 0] = self.bos_id
            r2l_in[idx, 1 : u + 1] = rev_seq
            r2l_tgt[idx, :u] = rev_seq
            r2l_tgt[idx, u] = self.eos_id

        tgt_mask = torch.triu(
            torch.ones((max_tgt_len, max_tgt_len), device=device, dtype=torch.bool),
            diagonal=1,
        )
        tgt_pos = torch.arange(max_tgt_len, device=device).unsqueeze(0)
        tgt_key_padding_mask = tgt_pos >= (clamped_lens.unsqueeze(1) + 1)

        l2r_emb = self._embed_tokens(l2r_in)
        r2l_emb = self._embed_tokens(r2l_in)

        try:
            autocast_active = torch.is_autocast_enabled(device.type)
        except TypeError:
            autocast_active = torch.is_autocast_enabled()
        if not autocast_active and mem_act.dtype != l2r_emb.dtype:
            mem_for_dec = mem_act.to(l2r_emb.dtype)
        else:
            mem_for_dec = mem_act

        dec_l2r = self.l2r_decoder(
            tgt=l2r_emb,
            memory=mem_for_dec,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        dec_r2l = self.r2l_decoder(
            tgt=r2l_emb,
            memory=mem_for_dec,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )

        with torch.autocast(device_type=device.type, enabled=False):
            logits_l2r = self.lm_head(self.l2r_norm(dec_l2r.float())).float()
            logits_r2l = self.lm_head(self.r2l_norm(dec_r2l.float())).float()

            total_target_tokens = int(l2r_tgt.ne(self.pad_id).sum().item())
            denom = float(max(total_target_tokens, 1))

            loss_l2r = (
                F.cross_entropy(
                    logits_l2r.reshape(-1, self.total_vocab),
                    l2r_tgt.reshape(-1),
                    ignore_index=self.pad_id,
                    label_smoothing=self.label_smoothing,
                    reduction="sum",
                )
                / denom
            )
            loss_r2l = (
                F.cross_entropy(
                    logits_r2l.reshape(-1, self.total_vocab),
                    r2l_tgt.reshape(-1),
                    ignore_index=self.pad_id,
                    label_smoothing=self.label_smoothing,
                    reduction="sum",
                )
                / denom
            )
            loss = (1.0 - self.r2l_weight) * loss_l2r + self.r2l_weight * loss_r2l

        self.last_diagnostics = {
            "l2r_loss": float(loss_l2r.detach().item()),
            "r2l_loss": float(loss_r2l.detach().item()),
            "total_target_tokens": total_target_tokens,
        }
        return loss
