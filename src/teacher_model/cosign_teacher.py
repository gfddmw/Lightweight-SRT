"""CoSign-2s teacher adapted to CSL-Daily's native holistic77 vocabulary."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.cosign_holistic77 import (
    COSIGN77_PART_SIZES,
    build_cosign77_adjacencies,
    pack_cosign_holistic77,
    pad_cosign_sequences,
)
from src.teacher_model.CoSign.modules.stgcn_layers import STGCN_block
from src.teacher_model.CoSign.modules.temporal_layers import BiLSTMLayer, TemporalConv


DEFAULT_NUM_CLASSES = 2005
DEFAULT_BLANK_ID = 2004
DEFAULT_STAGE_SPECS = ((64, 2), (128, 2), (256, 1))


class _PartGCNBlock(nn.Module):
    """Apply group-specific GCNs while sharing one hand GCN across hands."""

    def __init__(self, in_channels, out_channels, temporal_kernel, adjacencies):
        super().__init__()
        self.blocks = nn.ModuleDict(
            {
                mode: STGCN_block(
                    in_channels,
                    out_channels,
                    (temporal_kernel, adjacency.shape[0]),
                    adjacency,
                    adaptive=True,
                )
                for mode, adjacency in adjacencies.items()
            }
        )

    def forward(self, feature):
        body = self.blocks["body9"](feature[..., :9])
        batch_size = feature.shape[0]
        hands = self.blocks["hand21"](
            torch.cat([feature[..., 9:30], feature[..., 30:51]], dim=0)
        )
        left_hand, right_hand = hands.split(batch_size, dim=0)
        face = self.blocks["face20"](feature[..., 51:71])
        mouth = self.blocks["mouth6"](feature[..., 71:77])
        return torch.cat([body, left_hand, right_hand, face, mouth], dim=-1)


def _part_chain(
    in_channels: int,
    out_channels: int,
    depth: int,
    temporal_kernel: int,
    adjacencies: dict[str, torch.Tensor],
) -> nn.Sequential:
    layers = []
    current = in_channels
    for _ in range(depth):
        layers.append(
            _PartGCNBlock(
                current,
                out_channels,
                temporal_kernel,
                adjacencies,
            )
        )
        current = out_channels
    return nn.Sequential(*layers)


class CoSignHolistic77VisualEncoder(nn.Module):
    """Group-specific static/motion GCN with progressive CoSign fusion."""

    def __init__(
        self,
        *,
        hidden_size: int = 1024,
        stage_specs: Iterable[tuple[int, int]] = DEFAULT_STAGE_SPECS,
        temporal_kernel: int = 5,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.stage_specs = tuple((int(width), int(depth)) for width, depth in stage_specs)
        if self.hidden_size <= 0 or not self.stage_specs:
            raise ValueError("CoSign hidden size and stage specs must be non-empty")
        if any(width <= 0 or depth <= 0 for width, depth in self.stage_specs):
            raise ValueError("CoSign stage widths and depths must be positive")
        if temporal_kernel <= 0 or temporal_kernel % 2 == 0:
            raise ValueError("CoSign temporal kernel must be a positive odd number")

        adjacencies = build_cosign77_adjacencies()
        self.static_projection = nn.Sequential(nn.Linear(2, 64), nn.ReLU(inplace=True))
        self.motion_projection = nn.Sequential(nn.Linear(4, 64), nn.ReLU(inplace=True))
        self.static_stages = nn.ModuleList()
        self.motion_stages = nn.ModuleList()
        self.fusion_stages = nn.ModuleList()

        static_channels = 64
        motion_channels = 64
        fusion_channels = 0
        for stage_index, (width, depth) in enumerate(self.stage_specs):
            self.static_stages.append(
                _part_chain(
                    static_channels, width, depth, temporal_kernel, adjacencies
                )
            )
            self.motion_stages.append(
                _part_chain(
                    motion_channels, width, depth, temporal_kernel, adjacencies
                )
            )
            fusion_input = 2 * width if stage_index == 0 else fusion_channels + width
            self.fusion_stages.append(
                _part_chain(
                    fusion_input,
                    2 * width,
                    depth,
                    temporal_kernel,
                    adjacencies,
                )
            )
            static_channels = motion_channels = width
            fusion_channels = 2 * width

        self.output_projection = nn.Sequential(
            nn.Linear(fusion_channels * len(COSIGN77_PART_SIZES), self.hidden_size),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def _pool_parts(feature: torch.Tensor) -> torch.Tensor:
        pooled = []
        start = 0
        for size in COSIGN77_PART_SIZES:
            pooled.append(feature[..., start : start + size].mean(dim=-1))
            start += size
        return torch.cat(pooled, dim=1).transpose(1, 2)

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        if packed.ndim != 4 or packed.shape[2:] != (77, 6):
            raise ValueError(
                f"CoSign visual input must be [B,T,77,6], got {tuple(packed.shape)}"
            )
        static = self.static_projection(packed[..., :2]).permute(0, 3, 1, 2)
        motion = self.motion_projection(packed[..., 2:6]).permute(0, 3, 1, 2)
        fusion = None
        for static_stage, motion_stage, fusion_stage in zip(
            self.static_stages, self.motion_stages, self.fusion_stages
        ):
            static = static_stage(static)
            motion = motion_stage(motion)
            fusion_input = (
                torch.cat([static, motion], dim=1)
                if fusion is None
                else torch.cat([fusion, static + motion], dim=1)
            )
            fusion = fusion_stage(fusion_input)
        return self.output_projection(self._pool_parts(fusion))


class _NormalizedClassifier(nn.Module):
    def __init__(self, in_features: int, out_features: int, scale: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.scale = float(scale)
        nn.init.xavier_uniform_(self.weight, gain=nn.init.calculate_gain("relu"))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.scale * torch.matmul(
            F.normalize(value, dim=-1),
            F.normalize(self.weight, dim=0),
        )


def temporal_pool_factor(conv_type: str) -> int:
    factor = 1
    for entry in conv_type.split("-"):
        if entry.startswith("P"):
            factor *= int(entry[1:])
    return factor


class CSLDailyCoSignTeacher(nn.Module):
    """Heavy training-only CoSign teacher with native CSL-Daily class IDs."""

    def __init__(
        self,
        *,
        num_classes: int = DEFAULT_NUM_CLASSES,
        hidden_size: int = 1024,
        stage_specs: Iterable[tuple[int, int]] = DEFAULT_STAGE_SPECS,
        temporal_kernel: int = 5,
        conv_type: str = "K3-P2-K3-P2",
        norm_scale: float = 32.0,
        boundary_padding: int = 6,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.hidden_size = int(hidden_size)
        self.stage_specs = tuple((int(width), int(depth)) for width, depth in stage_specs)
        self.temporal_kernel = int(temporal_kernel)
        self.conv_type = str(conv_type)
        self.norm_scale = float(norm_scale)
        self.boundary_padding = int(boundary_padding)
        if self.num_classes <= 1:
            raise ValueError("CoSign teacher requires at least two output classes")
        if self.hidden_size % 2:
            raise ValueError("Bidirectional CoSign hidden size must be even")

        self.visual_encoder = CoSignHolistic77VisualEncoder(
            hidden_size=self.hidden_size,
            stage_specs=self.stage_specs,
            temporal_kernel=self.temporal_kernel,
        )
        self.temporal_conv = TemporalConv(
            self.hidden_size,
            self.hidden_size,
            self.conv_type,
        )
        self.contextual_encoder = BiLSTMLayer(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            num_layers=2,
            bidirectional=True,
            rnn_type="LSTM",
        )
        self.classifier = _NormalizedClassifier(
            self.hidden_size,
            self.num_classes,
            self.norm_scale,
        )

    def export_config(self) -> dict[str, Any]:
        return {
            "num_classes": self.num_classes,
            "hidden_size": self.hidden_size,
            "stage_specs": [list(spec) for spec in self.stage_specs],
            "temporal_kernel": self.temporal_kernel,
            "conv_type": self.conv_type,
            "norm_scale": self.norm_scale,
            "boundary_padding": self.boundary_padding,
        }

    def forward(self, joints: torch.Tensor, input_lengths: torch.Tensor) -> dict[str, torch.Tensor]:
        packed = pack_cosign_holistic77(joints, lengths=input_lengths)
        packed, padded_lengths = pad_cosign_sequences(
            packed,
            input_lengths,
            boundary=self.boundary_padding,
            length_multiple=temporal_pool_factor(self.conv_type),
        )
        frame_features = self.visual_encoder(packed)
        convolutional = self.temporal_conv(
            frame_features.transpose(1, 2),
            padded_lengths,
        )
        conv_features = convolutional["visual_feat"]
        output_lengths = convolutional["feat_len"].to(input_lengths.device)
        contextual = self.contextual_encoder(conv_features, output_lengths)["predictions"]
        time_steps = contextual.shape[0]
        conv_features = conv_features[:time_steps]
        return {
            "logits": self.classifier(contextual).transpose(0, 1),
            "features": contextual.transpose(0, 1),
            "conv_logits": self.classifier(conv_features).transpose(0, 1),
            "lengths": output_lengths,
        }


def _flatten_targets(targets: torch.Tensor, target_lengths: torch.Tensor) -> torch.Tensor:
    if targets.ndim == 1:
        if targets.numel() != int(target_lengths.sum().item()):
            raise ValueError("Flat CoSign targets do not match target lengths")
        return targets
    if targets.ndim != 2 or targets.shape[0] != target_lengths.numel():
        raise ValueError("CoSign targets must be flat or [B,G]")
    return torch.cat(
        [row[: int(length)] for row, length in zip(targets, target_lengths.tolist())]
    )


def cosign_ctc_loss(
    output: dict[str, torch.Tensor],
    targets: torch.Tensor,
    target_lengths: torch.Tensor,
    *,
    blank_id: int = DEFAULT_BLANK_ID,
    auxiliary_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if auxiliary_weight < 0:
        raise ValueError("CoSign auxiliary CTC weight must be non-negative")
    flat_targets = _flatten_targets(targets, target_lengths)
    if bool((flat_targets == int(blank_id)).any()):
        raise ValueError("CoSign valid targets cannot contain the CTC blank ID")
    criterion = nn.CTCLoss(blank=int(blank_id), zero_infinity=True)
    input_lengths = output["lengths"].to(dtype=torch.long)
    target_lengths = target_lengths.to(dtype=torch.long)

    def compute(logits):
        return criterion(
            logits.transpose(0, 1).log_softmax(dim=-1),
            flat_targets.to(logits.device, dtype=torch.long),
            input_lengths.to(logits.device),
            target_lengths.to(logits.device),
        )

    sequence = compute(output["logits"])
    convolutional = compute(output["conv_logits"])
    return sequence + float(auxiliary_weight) * convolutional, {
        "sequence_ctc": sequence,
        "convolutional_ctc": convolutional,
    }


def build_cosign_checkpoint(
    model: CSLDailyCoSignTeacher,
    *,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    dev_wer: float,
    config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "format": "csldaily-cosign-teacher-v1",
        "epoch": int(epoch),
        "dev_wer": float(dev_wer),
        "model_config": model.export_config(),
        "training_config": dict(config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": None if optimizer is None else optimizer.state_dict(),
    }


def load_cosign_checkpoint(
    model: CSLDailyCoSignTeacher,
    checkpoint_path: str | Path,
    *,
    map_location: Any = "cpu",
) -> dict[str, Any]:
    checkpoint = torch.load(
        Path(checkpoint_path).resolve(),
        map_location=map_location,
        weights_only=False,
    )
    if checkpoint.get("format") != "csldaily-cosign-teacher-v1":
        raise RuntimeError("Unsupported CoSign teacher checkpoint format")
    state_dict = {
        key.removeprefix("module."): value
        for key, value in checkpoint["model_state_dict"].items()
    }
    model.load_state_dict(state_dict, strict=True)
    return {
        key: value
        for key, value in checkpoint.items()
        if key not in {"model_state_dict", "optimizer_state_dict"}
    }


def build_cosign_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    map_location: Any = "cpu",
) -> tuple[CSLDailyCoSignTeacher, dict[str, Any]]:
    checkpoint = torch.load(
        Path(checkpoint_path).resolve(),
        map_location=map_location,
        weights_only=False,
    )
    if checkpoint.get("format") != "csldaily-cosign-teacher-v1":
        raise RuntimeError("Unsupported CoSign teacher checkpoint format")
    model = CSLDailyCoSignTeacher(**checkpoint["model_config"])
    metadata = load_cosign_checkpoint(model, checkpoint_path, map_location=map_location)
    return model, metadata
