"""Lightweight contextual gloss decoding for CSLT auxiliary training.

The module intentionally lives outside ``CSLTModel``. It supplies a
context-aware sequence objective during training while keeping the deployable
CTC model and its checkpoint format unchanged.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _validate_lengths(lengths, *, batch_size, max_length, name):
    if lengths.ndim != 1 or lengths.numel() != batch_size:
        raise ValueError(f"{name} must contain one value per batch item")
    lengths = lengths.to(dtype=torch.long)
    if torch.any(lengths <= 0):
        raise ValueError(f"{name} must be positive")
    if torch.any(lengths > max_length):
        raise ValueError(f"{name} cannot exceed the padded sequence length")
    return lengths


def masked_sequence_cross_entropy(logits, targets, target_lengths):
    """Return token CE over true sequence lengths, including valid class 0."""
    if logits.ndim != 3:
        raise ValueError("logits must have shape [B, G, C]")
    if targets.ndim != 2:
        raise ValueError("targets must have shape [B, G]")
    if logits.shape[:2] != targets.shape:
        raise ValueError("logits and targets must share batch/time dimensions")
    lengths = _validate_lengths(
        target_lengths,
        batch_size=targets.size(0),
        max_length=targets.size(1),
        name="target_lengths",
    ).to(targets.device)
    if torch.any(targets < 0) or torch.any(targets >= logits.size(-1)):
        valid_mask = (
            torch.arange(targets.size(1), device=targets.device).unsqueeze(0)
            < lengths.unsqueeze(1)
        )
        invalid_valid_target = (
            ((targets < 0) | (targets >= logits.size(-1))) & valid_mask
        )
        if torch.any(invalid_valid_target):
            raise ValueError("valid targets must be within the logits classes")

    per_token = F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)),
        targets.clamp(min=0, max=logits.size(-1) - 1).reshape(-1),
        reduction="none",
    ).reshape_as(targets)
    valid_mask = (
        torch.arange(targets.size(1), device=targets.device).unsqueeze(0)
        < lengths.unsqueeze(1)
    )
    return (per_token * valid_mask).sum() / valid_mask.sum().clamp(min=1)


class C2STLiteDecoder(nn.Module):
    """Small causal gloss decoder conditioned on visual sequence features."""

    def __init__(
        self,
        visual_dim,
        num_classes,
        d_model=256,
        nhead=4,
        num_layers=2,
        dim_feedforward=1024,
        dropout=0.1,
        max_target_length=128,
    ):
        super().__init__()
        for name, value in {
            "visual_dim": visual_dim,
            "num_classes": num_classes,
            "d_model": d_model,
            "nhead": nhead,
            "num_layers": num_layers,
            "dim_feedforward": dim_feedforward,
            "max_target_length": max_target_length,
        }.items():
            if int(value) <= 0:
                raise ValueError(f"{name} must be positive")
        if int(d_model) % int(nhead) != 0:
            raise ValueError("d_model must be divisible by nhead")
        if not 0 <= float(dropout) < 1:
            raise ValueError("dropout must be in [0, 1)")

        self.num_classes = int(num_classes)
        self.bos_id = self.num_classes
        self.pad_id = self.num_classes + 1
        self.max_target_length = int(max_target_length)
        self.visual_projection = nn.Linear(int(visual_dim), int(d_model))
        self.token_embedding = nn.Embedding(
            self.num_classes + 2,
            int(d_model),
            padding_idx=self.pad_id,
        )
        self.position_embedding = nn.Embedding(
            self.max_target_length,
            int(d_model),
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=int(d_model),
            nhead=int(nhead),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=int(num_layers),
            norm=nn.LayerNorm(int(d_model)),
        )
        self.classifier = nn.Linear(int(d_model), self.num_classes)

    def build_decoder_inputs(self, gloss_ids, gloss_lengths):
        if gloss_ids.ndim != 2:
            raise ValueError("gloss_ids must have shape [B, G]")
        if gloss_ids.size(1) > self.max_target_length:
            raise ValueError(
                "gloss sequence exceeds configured max_target_length"
            )
        lengths = _validate_lengths(
            gloss_lengths,
            batch_size=gloss_ids.size(0),
            max_length=gloss_ids.size(1),
            name="gloss_lengths",
        ).to(gloss_ids.device)
        valid_mask = (
            torch.arange(gloss_ids.size(1), device=gloss_ids.device).unsqueeze(0)
            < lengths.unsqueeze(1)
        )
        shifted = torch.full_like(gloss_ids, self.pad_id)
        shifted[:, 0] = self.bos_id
        if gloss_ids.size(1) > 1:
            shifted[:, 1:] = gloss_ids[:, :-1]
        return torch.where(
            valid_mask,
            shifted,
            torch.full_like(shifted, self.pad_id),
        )

    def forward(
        self,
        *,
        visual_features,
        visual_lengths,
        gloss_ids,
        gloss_lengths,
    ):
        if visual_features.ndim != 3:
            raise ValueError("visual_features must have shape [B, T, C]")
        if visual_features.size(0) != gloss_ids.size(0):
            raise ValueError("visual and gloss batches must have the same size")
        visual_lengths = _validate_lengths(
            visual_lengths,
            batch_size=visual_features.size(0),
            max_length=visual_features.size(1),
            name="visual_lengths",
        ).to(visual_features.device)
        decoder_ids = self.build_decoder_inputs(gloss_ids, gloss_lengths)
        gloss_lengths = gloss_lengths.to(
            device=gloss_ids.device,
            dtype=torch.long,
        )

        memory = self.visual_projection(visual_features)
        positions = torch.arange(
            decoder_ids.size(1),
            device=decoder_ids.device,
        ).unsqueeze(0)
        target = (
            self.token_embedding(decoder_ids)
            + self.position_embedding(positions)
        )
        target_padding_mask = (
            torch.arange(decoder_ids.size(1), device=decoder_ids.device)
            .unsqueeze(0)
            >= gloss_lengths.unsqueeze(1)
        )
        memory_padding_mask = (
            torch.arange(visual_features.size(1), device=visual_features.device)
            .unsqueeze(0)
            >= visual_lengths.unsqueeze(1)
        )
        causal_mask = torch.triu(
            torch.ones(
                decoder_ids.size(1),
                decoder_ids.size(1),
                device=decoder_ids.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )
        decoded = self.decoder(
            tgt=target,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=target_padding_mask,
            memory_key_padding_mask=memory_padding_mask,
        )
        return self.classifier(decoded)
