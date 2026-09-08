"""Build a single deployment checkpoint by interpolating compatible models."""

import argparse
import hashlib
from pathlib import Path

import torch

from src.common.teacher_cache import atomic_write_json


def interpolate_state_dicts(baseline, candidate, alpha):
    """Return ``(1 - alpha) * baseline + alpha * candidate`` tensor by tensor."""
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be within [0, 1]")
    if baseline.keys() != candidate.keys():
        raise ValueError("checkpoint state_dict keys do not match")

    result = {}
    for key, baseline_value in baseline.items():
        candidate_value = candidate[key]
        if baseline_value.shape != candidate_value.shape:
            raise ValueError(
                f"checkpoint tensor shape mismatch for {key!r}: "
                f"{tuple(baseline_value.shape)} != {tuple(candidate_value.shape)}"
            )
        if baseline_value.dtype != candidate_value.dtype:
            raise ValueError(
                f"checkpoint tensor dtype mismatch for {key!r}: "
                f"{baseline_value.dtype} != {candidate_value.dtype}"
            )

        if baseline_value.is_floating_point() or baseline_value.is_complex():
            result[key] = (
                (1.0 - alpha) * baseline_value
                + alpha * candidate_value
            )
        else:
            if not torch.equal(baseline_value, candidate_value):
                raise ValueError(
                    f"non-floating checkpoint buffer differs for {key!r}"
                )
            result[key] = baseline_value.clone()
    return result


def _load_state_dict(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    if not isinstance(checkpoint, dict) or not checkpoint:
        raise ValueError(f"{path} does not contain a model state_dict")
    if not all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        raise ValueError(f"{path} state_dict contains non-tensor values")
    return checkpoint


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description="Interpolate two compatible model checkpoints"
    )
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--alpha", required=True, type=float)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    baseline_path = Path(args.baseline).resolve()
    candidate_path = Path(args.candidate).resolve()
    output_path = Path(args.output).resolve()
    if output_path in {baseline_path, candidate_path}:
        raise ValueError("output must not overwrite an input checkpoint")
    if output_path.exists():
        raise FileExistsError(f"output checkpoint already exists: {output_path}")

    baseline = _load_state_dict(baseline_path)
    candidate = _load_state_dict(candidate_path)
    interpolated = interpolate_state_dicts(baseline, candidate, args.alpha)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(interpolated, output_path)
    metadata = {
        "method": "linear_checkpoint_interpolation",
        "formula": "(1 - alpha) * baseline + alpha * candidate",
        "alpha": float(args.alpha),
        "baseline": str(baseline_path),
        "baseline_sha256": _sha256(baseline_path),
        "candidate": str(candidate_path),
        "candidate_sha256": _sha256(candidate_path),
        "output": str(output_path),
        "output_sha256": _sha256(output_path),
        "parameter_count": sum(tensor.numel() for tensor in interpolated.values()),
    }
    metadata_path = output_path.with_suffix(output_path.suffix + ".json")
    atomic_write_json(metadata_path, metadata)
    print(f"Saved interpolated checkpoint: {output_path}")
    print(f"Saved provenance metadata: {metadata_path}")


if __name__ == "__main__":
    main()
