"""Calibrate three-stream WLASL fusion weights on the validation split."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.dataset.multi_stream_dataset import (
    MultiStreamSkeletonDataset,
)
from src.student_model.distillation.reproducibility import (
    make_generator,
    seed_everything,
    seed_worker,
    sha256_file,
)
from src.student_model.tools.average_wlasl_checkpoints import (
    extract_state_dict,
)


def fuse_branch_logits(branch_logits, raw_fusion_logits):
    """Fuse logits shaped [sample, stream, class] with simplex weights."""
    weights = torch.softmax(raw_fusion_logits, dim=0)
    return (branch_logits * weights.view(1, -1, 1)).sum(dim=1)


def optimize_fusion_logits(
    branch_logits,
    labels,
    initial_logits,
    max_iter=100,
):
    """Minimize validation cross entropy over only three fusion parameters."""
    branch_logits = branch_logits.detach()
    labels = labels.detach()
    raw_logits = initial_logits.detach().to(
        device=branch_logits.device,
        dtype=branch_logits.dtype,
    ).clone()
    raw_logits.requires_grad_(True)

    with torch.no_grad():
        initial_loss = F.cross_entropy(
            fuse_branch_logits(branch_logits, raw_logits),
            labels,
        ).item()

    optimizer = torch.optim.LBFGS(
        [raw_logits],
        lr=0.5,
        max_iter=int(max_iter),
        tolerance_grad=1e-10,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(
            fuse_branch_logits(branch_logits, raw_logits),
            labels,
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    optimized = raw_logits.detach()
    with torch.no_grad():
        final_loss = F.cross_entropy(
            fuse_branch_logits(branch_logits, optimized),
            labels,
        ).item()
    return optimized, {
        "initial_loss": initial_loss,
        "final_loss": final_loss,
    }


def _accuracy(logits, labels):
    return float((logits.argmax(dim=1) == labels).float().mean().item())


def _validation_feeder_args(config):
    feeder_args = deepcopy(config["test_feeder_args"])
    feeder_args["subset"] = "val"
    feeder_args["is_train"] = False
    # Validation has no precomputed bone/motion files. Compute both from the
    # same joints using the complete hand topology.
    feeder_args["bones_dir"] = None
    feeder_args["motion_dir"] = None
    feeder_args.pop("teacher_logits_dir", None)
    feeder_args.pop("teacher_feature_dir", None)
    return feeder_args


def extract_validation_logits(
    config,
    state_dict,
    device,
    batch_size,
    workers,
    seed,
):
    model = MultiStreamSTGCN(**config["model_args"])
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    dataset = MultiStreamSkeletonDataset(
        **_validation_feeder_args(config)
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        worker_init_fn=seed_worker,
        generator=make_generator(seed + 2),
    )

    branch_fragments = []
    label_fragments = []
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            streams, labels = batch
            streams = {
                name: tensor.float().to(device)
                for name, tensor in streams.items()
            }
            _, branches = model(**streams)
            branch_fragments.append(
                torch.stack(branches, dim=1).cpu()
            )
            label_fragments.append(labels.long().cpu())
            if index % 5 == 0:
                print(
                    f"Validation logits: batch {index + 1}/{len(loader)}",
                    flush=True,
                )

    return (
        torch.cat(branch_fragments, dim=0),
        torch.cat(label_fragments, dim=0),
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/student/st_gcn/wlasl2000/"
        "recover_from_37_10.yaml",
    )
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_iter", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    seed_everything(args.seed, deterministic=True)
    config_path = Path(args.config).resolve()
    weights_path = Path(args.weights).resolve()
    output_path = Path(args.output).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    if not weights_path.is_file():
        raise FileNotFoundError(weights_path)

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=False,
    )
    state_dict = extract_state_dict(checkpoint)
    branch_logits, labels = extract_validation_logits(
        config,
        state_dict,
        torch.device(args.device),
        args.batch_size,
        args.workers,
        args.seed,
    )

    calibration_device = torch.device(args.device)
    branch_logits = branch_logits.to(calibration_device)
    labels = labels.to(calibration_device)
    initial_logits = state_dict["fusion_weights"].to(calibration_device)
    optimized_logits, history = optimize_fusion_logits(
        branch_logits,
        labels,
        initial_logits,
        max_iter=args.max_iter,
    )

    with torch.no_grad():
        initial_fused = fuse_branch_logits(branch_logits, initial_logits)
        calibrated_fused = fuse_branch_logits(
            branch_logits,
            optimized_logits,
        )
        branch_accuracies = [
            _accuracy(branch_logits[:, index], labels)
            for index in range(branch_logits.shape[1])
        ]
        metrics = {
            **history,
            "samples": int(labels.numel()),
            "branch_top1": branch_accuracies,
            "initial_top1": _accuracy(initial_fused, labels),
            "calibrated_top1": _accuracy(calibrated_fused, labels),
            "initial_raw_logits": initial_logits.cpu().tolist(),
            "initial_weights": torch.softmax(
                initial_logits, dim=0
            ).cpu().tolist(),
            "calibrated_raw_logits": optimized_logits.cpu().tolist(),
            "calibrated_weights": torch.softmax(
                optimized_logits, dim=0
            ).cpu().tolist(),
        }

    calibrated_state = type(state_dict)(
        (key, value.detach().cpu().clone())
        for key, value in state_dict.items()
    )
    calibrated_state["fusion_weights"] = optimized_logits.cpu().to(
        dtype=state_dict["fusion_weights"].dtype
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(calibrated_state, temporary_path)
    temporary_path.replace(output_path)

    manifest = {
        "schema_version": 1,
        "method": "validation_cross_entropy_fusion_calibration",
        "seed": args.seed,
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "source_checkpoint": str(weights_path),
        "source_checkpoint_sha256": sha256_file(weights_path),
        "output": str(output_path),
        "output_sha256": sha256_file(output_path),
        "validation_metrics": metrics,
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
