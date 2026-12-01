#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Same-trajectory late checkpoint soup and epoch discovery utilities.

Enforces strict single-trajectory lineage checks so checkpoints from distinct
random seeds, architectures, or initialization lineages are never averaged in
weight space without permutation alignment.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Sequence

import torch

from src.student_model.bn_recalibration import (
    average_state_dicts,
    extract_checkpoint_weights,
)

TRAJECTORY_LINEAGE_KEYS: tuple[str, ...] = (
    "seed",
    "skeleton_layout",
    "encoder_arch",
    "sequence_head",
    "seq_layers",
    "holistic_context_head",
    "load_hand42_model_checkpoint",
    "load_model_checkpoint",
)

_EPOCH_CKPT_RE = re.compile(r"^epoch_(\d+)_loss_.*\.pt$")


def _extract_lineage_metadata(ckpt: dict, index: int) -> dict:
    if not isinstance(ckpt, dict):
        raise ValueError(
            f"Checkpoint at index {index} must be a dict to verify same training trajectory"
        )
    meta = ckpt.get("run_metadata")
    if not isinstance(meta, dict) or not meta:
        raise ValueError(
            f"Checkpoint at index {index} is missing run_metadata; "
            "all checkpoints must originate from the same training trajectory"
        )
    return meta


def verify_same_trajectory(checkpoints: Sequence[dict]) -> None:
    """Verify all checkpoints share identical training lineage and architecture."""
    if len(checkpoints) < 2:
        raise ValueError(
            "Need at least 2 checkpoints from the same training trajectory to build a soup"
        )
    ref_meta = _extract_lineage_metadata(checkpoints[0], 0)
    ref_sig = tuple(ref_meta.get(key) for key in TRAJECTORY_LINEAGE_KEYS)
    for idx, ckpt in enumerate(checkpoints[1:], start=1):
        meta = _extract_lineage_metadata(ckpt, idx)
        sig = tuple(meta.get(key) for key in TRAJECTORY_LINEAGE_KEYS)
        if sig != ref_sig:
            mismatched = [
                key
                for key in TRAJECTORY_LINEAGE_KEYS
                if meta.get(key) != ref_meta.get(key)
            ]
            raise ValueError(
                "All checkpoints must originate from the same training trajectory "
                f"and architecture; mismatch at checkpoint {idx} on keys {mismatched}"
            )


def extract_eval_state_dict(ckpt: dict) -> dict[str, torch.Tensor]:
    """Extract evaluation weights (preferring EMA shadow weights when present)."""
    return extract_checkpoint_weights(ckpt, prefer_ema=True)


def blend_trajectory_state_dicts(
    state_dicts: Sequence[dict[str, torch.Tensor]],
    weights: Sequence[float] | None = None,
) -> dict[str, torch.Tensor]:
    """Blend floating-point parameters/buffers in FP64 via bn_recalibration."""
    return average_state_dicts(
        list(state_dicts),
        list(weights) if weights is not None else None,
    )


def discover_top_trajectory_epochs(
    work_dir: Path,
    *,
    top_k: int = 5,
    min_epoch: int = 8,
) -> list[dict]:
    """Discover lowest-Dev-WER epoch checkpoints ``>= min_epoch`` in ``work_dir``.

    Scans ``epoch_<N>_loss_*.pt`` paired with ``dev_metrics_epoch_<N>.json``,
    sorts ascending by ``dev_metrics["ctc"]["wer"]`` (tie-breaking by higher
    epoch ``N``), and returns the top ``top_k`` records.
    """
    work_dir = Path(work_dir)
    if not work_dir.is_dir():
        raise FileNotFoundError(f"Training work_dir not found: {work_dir}")
    if int(top_k) <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")

    ckpts_by_epoch: dict[int, list[Path]] = {}
    for entry in work_dir.iterdir():
        if not entry.is_file():
            continue
        match = _EPOCH_CKPT_RE.match(entry.name)
        if match is None:
            continue
        epoch = int(match.group(1))
        if epoch < int(min_epoch):
            continue
        ckpts_by_epoch.setdefault(epoch, []).append(entry)

    records: list[dict] = []
    for epoch, paths in sorted(ckpts_by_epoch.items()):
        if len(paths) > 1:
            raise ValueError(
                f"Ambiguous checkpoints for epoch {epoch} in {work_dir}: {[p.name for p in paths]}"
            )
        metrics_path = work_dir / f"dev_metrics_epoch_{epoch}.json"
        if not metrics_path.is_file():
            continue
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        ctc_block = payload.get("ctc")
        raw_wer = ctc_block.get("wer") if isinstance(ctc_block, dict) else payload.get("wer")
        if raw_wer is None:
            continue
        dev_wer = float(raw_wer)
        if not math.isfinite(dev_wer):
            continue
        records.append(
            {
                "epoch": epoch,
                "ckpt_path": paths[0],
                "dev_wer": dev_wer,
            }
        )

    if not records:
        raise ValueError(
            f"No epoch checkpoints >= {min_epoch} with matching dev_metrics_epoch_<N>.json in {work_dir}"
        )

    records.sort(key=lambda r: (r["dev_wer"], -r["epoch"]))
    return records[: int(top_k)]
