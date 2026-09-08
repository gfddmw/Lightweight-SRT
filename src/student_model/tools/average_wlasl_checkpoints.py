"""Average compatible WLASL checkpoints for model-soup/SWA evaluation."""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Mapping, Optional, Sequence

import torch

from src.student_model.distillation.reproducibility import sha256_file


def extract_state_dict(checkpoint):
    """Extract a model state dict from common raw or wrapped formats."""
    if isinstance(checkpoint, Mapping):
        for key in ("model_state_dict", "state_dict"):
            candidate = checkpoint.get(key)
            if isinstance(candidate, Mapping):
                return candidate
        if checkpoint and all(
            isinstance(value, torch.Tensor)
            for value in checkpoint.values()
        ):
            return checkpoint
    raise ValueError("Checkpoint does not contain a recognizable state dict")


def average_state_dicts(
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
    weights: Optional[Sequence[float]] = None,
):
    """Average floating tensors and copy non-floating buffers from the last."""
    if not state_dicts:
        raise ValueError("At least one state dict is required")
    reference_keys = list(state_dicts[0].keys())
    reference_key_set = set(reference_keys)
    for index, state_dict in enumerate(state_dicts[1:], start=1):
        if set(state_dict.keys()) != reference_key_set:
            raise ValueError(
                f"Checkpoint {index} has incompatible state-dict keys"
            )

    if weights is None:
        normalized_weights = [1.0 / len(state_dicts)] * len(state_dicts)
    else:
        if len(weights) != len(state_dicts):
            raise ValueError("The number of weights must match checkpoints")
        total = float(sum(weights))
        if total <= 0:
            raise ValueError("Checkpoint weights must sum to a positive value")
        normalized_weights = [float(weight) / total for weight in weights]

    averaged = OrderedDict()
    for key in reference_keys:
        tensors = [state_dict[key].detach().cpu() for state_dict in state_dicts]
        shape = tensors[0].shape
        dtype = tensors[0].dtype
        if any(tensor.shape != shape for tensor in tensors[1:]):
            raise ValueError(f"Incompatible tensor shape for key: {key}")
        if any(tensor.dtype != dtype for tensor in tensors[1:]):
            raise ValueError(f"Incompatible tensor dtype for key: {key}")
        if tensors[0].is_floating_point() or tensors[0].is_complex():
            accumulator = torch.zeros_like(tensors[0])
            for tensor, weight in zip(tensors, normalized_weights):
                accumulator.add_(tensor, alpha=weight)
            averaged[key] = accumulator
        else:
            averaged[key] = tensors[-1].clone()
    return averaged


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Average compatible WLASL model checkpoints"
    )
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--weights", type=float, nargs="+")
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    checkpoint_paths = [Path(path).resolve() for path in args.checkpoints]
    for path in checkpoint_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    state_dicts = [
        extract_state_dict(
            torch.load(path, map_location="cpu", weights_only=False)
        )
        for path in checkpoint_paths
    ]
    averaged = average_state_dicts(state_dicts, weights=args.weights)

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(averaged, temporary_path)
    temporary_path.replace(output_path)

    manifest = {
        "schema_version": 1,
        "output": str(output_path),
        "output_sha256": sha256_file(output_path),
        "inputs": [
            {
                "path": str(path),
                "sha256": sha256_file(path),
            }
            for path in checkpoint_paths
        ],
        "weights": args.weights,
    }
    manifest_path = output_path.with_suffix(
        output_path.suffix + ".manifest.json"
    )
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
