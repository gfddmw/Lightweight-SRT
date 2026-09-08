"""Verify that two WLASL loaders produce identical samples and augmentations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.student_model.dataset.multi_stream_dataset import (
    MultiStreamSkeletonDataset,
)
from src.student_model.distillation.reproducibility import (
    make_generator,
    seed_everything,
    seed_worker,
)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    contiguous = tensor.detach().cpu().contiguous()
    return hashlib.sha256(
        contiguous.numpy().tobytes(order="C")
    ).hexdigest()


def _batch_signature(batch):
    streams = batch[0]
    video_ids = list(batch[-1])
    return {
        "video_ids": video_ids,
        "streams": {
            name: _tensor_sha256(tensor)
            for name, tensor in sorted(streams.items())
        },
    }


def capture(config_path: Path, seed: int, workers: int, batches: int):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed_everything(seed, deterministic=True)
    dataset = MultiStreamSkeletonDataset(**config["train_feeder_args"])
    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=workers,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
    )
    signatures = []
    for index, batch in enumerate(loader):
        signatures.append(_batch_signature(batch))
        if index + 1 >= batches:
            break
    return signatures


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/student/st_gcn/wlasl2000/recover_from_37_10.yaml",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument(
        "--output",
        default="work_dir/recognition/wlasl2000/"
        "determinism_check_seed42.json",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config_path = Path(args.config).resolve()
    first = capture(config_path, args.seed, args.workers, args.batches)
    second = capture(config_path, args.seed, args.workers, args.batches)
    result = {
        "config": str(config_path),
        "seed": args.seed,
        "workers": args.workers,
        "batches": args.batches,
        "identical": first == second,
        "first": first,
        "second": second,
    }
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["identical"]:
        raise SystemExit("WLASL deterministic DataLoader check failed")


if __name__ == "__main__":
    main()
