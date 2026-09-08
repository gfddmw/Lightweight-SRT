"""CoSign input contract for the project's MediaPipe holistic77 layout."""

from __future__ import annotations

import math

import numpy as np
import torch


# Source holistic77 order: body9, left_hand21, right_hand21, face26.
# The selected MediaPipe face set contains six explicit lip landmarks.  Keep
# every cached point and expose the remaining twenty landmarks as the face
# group instead of pretending the cache contains CoSign's original mouth19.
_FACE26_MOUTH_LOCAL = (17, 18, 19, 20, 21, 22)
_FACE26_FACE_LOCAL = tuple(
    index for index in range(26) if index not in _FACE26_MOUTH_LOCAL
)

COSIGN77_PART_SIZES = (9, 21, 21, 20, 6)
COSIGN77_SPLITS = (9, 30, 51, 71, 77)
# hand21 represents a shared GCN used for both hand groups.
COSIGN77_MODES = ("body9", "hand21", "face20", "mouth6")

_BODY9_PARENT = (-1, 0, 0, 1, 2, 3, 4, 1, 2)
_HAND21_PARENT = (-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19)
# Face20 is face26 with the six lip points removed.  The topology retains
# brows, eyes, nose, cheeks, and chin using local indices after reordering.
_FACE20_PARENT = (-1, 0, 1, 2, 0, 4, 5, 2, 7, 8, 5, 10, 11, 0, 13, 13, 13, 13, 13, 17)
_MOUTH6_PARENT = (-1, 0, 1, 2, 3, 4)


def _distance_partition_adjacency(parents: tuple[int, ...]) -> torch.Tensor:
    """Return CoSign/ST-GCN distance partitions for one semantic part."""
    size = len(parents)
    adjacency = np.eye(size, dtype=np.float32)
    for child, parent in enumerate(parents):
        if parent >= 0:
            adjacency[child, parent] = 1.0
            adjacency[parent, child] = 1.0
    degree = adjacency.sum(axis=0)
    normalized = adjacency @ np.diag(np.where(degree > 0, 1.0 / degree, 0.0))
    partitions = np.zeros((2, size, size), dtype=np.float32)
    partitions[0] = np.eye(size, dtype=np.float32) * normalized
    partitions[1] = (adjacency - np.eye(size, dtype=np.float32)) * normalized
    return torch.from_numpy(partitions)


def build_cosign77_adjacencies() -> dict[str, torch.Tensor]:
    """Build one adjacency per CoSign GCN type; both hands share hand21."""
    return {
        "body9": _distance_partition_adjacency(_BODY9_PARENT),
        "hand21": _distance_partition_adjacency(_HAND21_PARENT),
        "face20": _distance_partition_adjacency(_FACE20_PARENT),
        "mouth6": _distance_partition_adjacency(_MOUTH6_PARENT),
    }


def _validate_holistic77(joints: torch.Tensor) -> None:
    valid = (
        joints.ndim == 5
        and joints.shape[1] >= 2
        and joints.shape[2] > 0
        and joints.shape[3] == 77
        and joints.shape[4] == 1
    )
    if not valid:
        raise ValueError(
            "CoSign holistic77 input must be [B,C>=2,T,77,1], "
            f"got {tuple(joints.shape)}"
        )


def _reorder_parts(xy: torch.Tensor) -> torch.Tensor:
    face26 = xy[:, :, 51:77]
    face_indices = torch.as_tensor(_FACE26_FACE_LOCAL, device=xy.device)
    mouth_indices = torch.as_tensor(_FACE26_MOUTH_LOCAL, device=xy.device)
    return torch.cat(
        [
            xy[:, :, :51],
            face26.index_select(2, face_indices),
            face26.index_select(2, mouth_indices),
        ],
        dim=2,
    )


def _normalize_parts(xy: torch.Tensor) -> torch.Tensor:
    result = xy.clone()
    body_root = result[:, :1, 1:3].mean(dim=2, keepdim=True)
    result[:, :, :9] -= body_root
    left_wrist = result[:, :, 9:10].clone()
    right_wrist = result[:, :, 30:31].clone()
    result[:, :, 9:30] -= left_wrist
    result[:, :, 30:51] -= right_wrist
    # MediaPipe face index 1 (nose tip) becomes local face20 index 13.
    face_root = result[:, :, 64:65].clone()
    mouth_root = result[:, :, 71:77].mean(dim=2, keepdim=True)
    result[:, :, 51:71] -= face_root
    result[:, :, 71:77] -= mouth_root
    return result


def pack_cosign_holistic77(
    joints: torch.Tensor,
    *,
    lengths: torch.Tensor | None = None,
    normalize: bool = True,
) -> torch.Tensor:
    """Convert student joints into CoSign `[B,T,77,6]` static/motion input.

    Channels are normalized XY, previous-to-current XY displacement, and
    current-to-next XY displacement.  Motion is calculated after semantic-part
    centering so global camera translation is not taught as a sign cue.
    """
    _validate_holistic77(joints)
    xy = joints[:, :2, :, :, 0].permute(0, 2, 3, 1).contiguous()
    xy = _reorder_parts(xy)
    if normalize:
        xy = _normalize_parts(xy)
    valid_frames = None
    if lengths is not None:
        if lengths.ndim != 1 or lengths.numel() != joints.shape[0]:
            raise ValueError("lengths must contain one value per CoSign sample")
        lengths = lengths.to(device=xy.device, dtype=torch.long)
        if bool(((lengths <= 0) | (lengths > xy.shape[1])).any()):
            raise ValueError("CoSign lengths must be inside the padded time axis")
        valid_frames = (
            torch.arange(xy.shape[1], device=xy.device).unsqueeze(0)
            < lengths.unsqueeze(1)
        )
        xy = xy * valid_frames[:, :, None, None]
    forward = torch.zeros_like(xy)
    backward = torch.zeros_like(xy)
    if xy.shape[1] > 1:
        differences = xy[:, 1:] - xy[:, :-1]
        if valid_frames is not None:
            valid_pairs = (valid_frames[:, 1:] & valid_frames[:, :-1])[:, :, None, None]
            differences = differences * valid_pairs
        forward[:, 1:] = differences
        backward[:, :-1] = -differences
    return torch.cat([xy, forward, backward], dim=-1)


def pad_cosign_sequences(
    packed: torch.Tensor,
    lengths: torch.Tensor,
    *,
    boundary: int = 6,
    length_multiple: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replicate-pad valid sequences using CoSign's temporal-conv contract."""
    if packed.ndim != 4 or packed.shape[2:] != (77, 6):
        raise ValueError(f"packed CoSign input must be [B,T,77,6], got {tuple(packed.shape)}")
    if lengths.ndim != 1 or lengths.numel() != packed.shape[0]:
        raise ValueError("lengths must contain one value per CoSign sample")
    if boundary < 0 or length_multiple <= 0:
        raise ValueError("boundary must be non-negative and length_multiple positive")

    padded_lengths = []
    samples = []
    for sample, length_value in zip(packed, lengths.tolist()):
        length = int(length_value)
        if not 0 < length <= packed.shape[1]:
            raise ValueError(f"CoSign input length {length} is outside padded time axis")
        rounded = int(math.ceil(length / length_multiple) * length_multiple)
        total = rounded + 2 * boundary
        valid = sample[:length]
        samples.append(
            torch.cat(
                [
                    valid[:1].expand(boundary, -1, -1),
                    valid,
                    valid[-1:].expand(total - boundary - length, -1, -1),
                ],
                dim=0,
            )
        )
        padded_lengths.append(total)

    maximum = max(padded_lengths)
    batch = []
    for sample in samples:
        if sample.shape[0] < maximum:
            sample = torch.cat(
                [sample, sample[-1:].expand(maximum - sample.shape[0], -1, -1)],
                dim=0,
            )
        batch.append(sample)
    return torch.stack(batch), torch.tensor(
        padded_lengths,
        dtype=torch.long,
        device=lengths.device,
    )
