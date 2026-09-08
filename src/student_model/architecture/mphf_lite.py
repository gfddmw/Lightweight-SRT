"""Low-cost fixed part-level hypergraph fusion for holistic77 features."""

from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


MPHF_LITE_NODE_NAMES = (
    "whole",
    "body",
    "face",
    "left_hand",
    "right_hand",
)


def build_hypersign_meta_incidence(dtype=torch.float32, device=None):
    """Return the fixed five-node/four-edge HyperSign meta-hypergraph."""
    return torch.tensor(
        [
            [1, 0, 0, 1],  # whole
            [1, 0, 1, 0],  # body
            [1, 1, 0, 0],  # face
            [0, 1, 1, 1],  # left hand
            [0, 1, 1, 1],  # right hand
        ],
        dtype=dtype,
        device=device,
    )


def normalize_hypergraph_incidence(incidence):
    """Build symmetric ``Dv^-1/2 H De^-1 H.T Dv^-1/2`` propagation."""
    if incidence.ndim != 2:
        raise ValueError("hypergraph incidence must have shape [nodes, edges]")
    incidence = incidence.float()
    vertex_degree = incidence.sum(dim=1)
    edge_degree = incidence.sum(dim=0)
    if torch.any(vertex_degree <= 0) or torch.any(edge_degree <= 0):
        raise ValueError("every hypergraph node and edge must be non-empty")
    vertex_scale = vertex_degree.rsqrt()
    edge_scale = edge_degree.reciprocal()
    return (
        vertex_scale[:, None]
        * incidence
        * edge_scale[None, :]
    ) @ (incidence.transpose(0, 1) * vertex_scale[None, :])


class MPHFLiteFusion(nn.Module):
    """Fuse five reused part views through two tiny fixed HyperConv layers."""

    required_part_names = ("body", "face", "left_hand", "right_hand")

    def __init__(self, feature_dim=768, bottleneck_dim=96, part_dropout=0.1):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.part_dropout = float(part_dropout)
        if self.feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        if self.bottleneck_dim <= 0:
            raise ValueError("bottleneck_dim must be positive")
        if not 0 <= self.part_dropout <= 1:
            raise ValueError("part_dropout must be in [0, 1]")

        propagation = normalize_hypergraph_incidence(
            build_hypersign_meta_incidence()
        )
        self.register_buffer("propagation", propagation, persistent=True)
        self.input_projection = nn.Linear(
            self.feature_dim,
            self.bottleneck_dim,
            bias=False,
        )
        self.input_norm = nn.LayerNorm(self.bottleneck_dim)
        self.hypergraph_layers = nn.ModuleList([
            nn.Linear(self.bottleneck_dim, self.bottleneck_dim),
            nn.Linear(self.bottleneck_dim, self.bottleneck_dim),
        ])
        self.hypergraph_norms = nn.ModuleList([
            nn.LayerNorm(self.bottleneck_dim),
            nn.LayerNorm(self.bottleneck_dim),
        ])
        self.output_projection = nn.Linear(
            self.bottleneck_dim,
            self.feature_dim,
        )
        self.residual_gate = nn.Parameter(torch.zeros(()))

    def sample_node_keep_mask(self, batch_size, device):
        """Sample whole/part presence while guaranteeing at least one hand."""
        batch_size = int(batch_size)
        if batch_size < 0:
            raise ValueError("batch_size must be non-negative")
        keep = torch.ones(
            batch_size,
            len(MPHF_LITE_NODE_NAMES),
            dtype=torch.bool,
            device=device,
        )
        if not self.training or self.part_dropout <= 0 or batch_size == 0:
            return keep
        keep[:, 1:] = (
            torch.rand(batch_size, 4, device=device) >= self.part_dropout
        )
        left_index = MPHF_LITE_NODE_NAMES.index("left_hand")
        right_index = MPHF_LITE_NODE_NAMES.index("right_hand")
        both_hands_absent = ~(keep[:, left_index] | keep[:, right_index])
        if both_hands_absent.any():
            restore_left = torch.rand(
                int(both_hands_absent.sum().item()),
                device=device,
            ) < 0.5
            absent_rows = both_hands_absent.nonzero(as_tuple=False).flatten()
            keep[absent_rows[restore_left], left_index] = True
            keep[absent_rows[~restore_left], right_index] = True
        return keep

    def _stack_nodes(self, whole_feature, part_features):
        if not isinstance(part_features, Mapping):
            raise ValueError("part_features must be a mapping")
        missing = set(self.required_part_names).difference(part_features)
        if missing:
            raise ValueError(
                "MPHF-Lite is missing part features: "
                + ", ".join(sorted(missing))
            )
        if whole_feature.ndim != 3:
            raise ValueError("whole_feature must have shape [batch, time, channels]")
        if whole_feature.shape[-1] != self.feature_dim:
            raise ValueError(
                f"expected feature width {self.feature_dim}, got "
                f"{whole_feature.shape[-1]}"
            )
        ordered = [whole_feature] + [
            part_features[name] for name in self.required_part_names
        ]
        if any(feature.shape != whole_feature.shape for feature in ordered[1:]):
            raise ValueError("all MPHF-Lite node features must share one shape")
        return torch.stack(ordered, dim=2)

    def forward(self, whole_feature, part_features):
        nodes = self._stack_nodes(whole_feature, part_features)
        keep = self.sample_node_keep_mask(nodes.shape[0], nodes.device)
        nodes = nodes * keep[:, None, :, None].to(nodes.dtype)
        hidden = self.input_norm(self.input_projection(nodes))
        propagation = self.propagation.to(dtype=hidden.dtype)
        for layer, norm in zip(self.hypergraph_layers, self.hypergraph_norms):
            propagated = torch.einsum(
                "nm,btmd->btnd",
                propagation,
                hidden,
            )
            update = F.gelu(layer(propagated))
            hidden = norm(hidden + update)
        correction = self.output_projection(hidden.mean(dim=2))
        return whole_feature + torch.tanh(self.residual_gate) * correction
