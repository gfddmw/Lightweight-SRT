#!/usr/bin/env python
"""Cache CSLT Dev logits and, in later phases, search cached ensembles."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader

from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.common.teacher_cache import atomic_write_json
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.four_part_stgcn import (
    FourPartMultiStreamSTGCN,
)
from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.evaluate_cslt import set_holistic77_residual_scale
from src.student_model.tools.cslt_logit_cache import (
    cache_matches_checkpoint,
    extract_checkpoint_logit_cache,
    load_logit_cache,
    save_logit_cache,
)


def parse_checkpoint_spec(value: str) -> tuple[str, Path]:
    if "=" in value:
        label, raw_path = value.split("=", 1)
    else:
        raw_path = value
        source = Path(raw_path)
        label = f"{source.parent.name}_{source.stem}"
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("._")
    if not label:
        raise argparse.ArgumentTypeError("checkpoint label cannot be empty")
    return label, Path(raw_path).expanduser().resolve()


def build_model(
    skeleton_layout="hand42",
    residual_scale=1.0,
) -> CSLTModel:
    if skeleton_layout == "holistic77":
        encoder = FourPartMultiStreamSTGCN(
            num_class=10,
            in_channels=3,
            edge_importance_weighting=True,
        )
    elif skeleton_layout == "hand42":
        encoder = MultiStreamSTGCN(
            num_class=10,
            in_channels=3,
            graph_args={"layout": "openpose", "strategy": "spatial"},
            edge_importance_weighting=True,
        )
    else:
        raise ValueError(f"Unsupported skeleton layout: {skeleton_layout}")
    model = CSLTModel(
        encoder=encoder,
        in_channels=768,
        out_channels=1024,
        num_classes=2005,
        temporal_adapter_type="legacy",
    )
    matched = set_holistic77_residual_scale(model, residual_scale)
    if skeleton_layout == "holistic77" and matched != 3:
        raise RuntimeError("holistic77 cache model must contain three streams")
    return model


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Cache deterministic CSLT Dev logits for ensemble search"
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        help="Checkpoint path, optionally LABEL=PATH; repeat per member",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--global-index-path",
        default="data/csl_daily/vocabularies/global_index.json",
    )
    parser.add_argument(
        "--gloss-vocab-path",
        default="data/csl_daily/vocabularies/gloss_vocab.json",
    )
    parser.add_argument("--skeleton-dir", default=None)
    parser.add_argument(
        "--skeleton-layout",
        choices=("hand42", "holistic77"),
        default="hand42",
    )
    parser.add_argument("--hand42-skeleton-dir", default=None)
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative")
    if not torch.isfinite(torch.tensor(args.residual_scale)):
        raise ValueError("--residual-scale must be finite")
    if args.residual_scale < 0:
        raise ValueError("--residual-scale must be non-negative")
    if args.hand42_skeleton_dir and args.skeleton_layout != "holistic77":
        raise ValueError(
            "--hand42-skeleton-dir requires --skeleton-layout holistic77"
        )
    specs = [parse_checkpoint_spec(value) for value in args.checkpoint]
    labels = [label for label, _ in specs]
    if len(set(labels)) != len(labels):
        raise ValueError("checkpoint labels must be unique")
    for _, path in specs:
        if not path.is_file():
            raise FileNotFoundError(path)

    output_dir = Path(args.output_dir).expanduser().resolve()
    cache_dir = output_dir / "logit_caches"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dataset = CSLTDataset(
        global_index_path=args.global_index_path,
        subset="dev",
        in_channels=3,
        skeleton_dir=args.skeleton_dir,
        hand42_skeleton_dir=args.hand42_skeleton_dir,
        expected_num_points=(77 if args.skeleton_layout == "holistic77" else 42),
        load_teacher=False,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=cslt_collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    model = build_model(
        skeleton_layout=args.skeleton_layout,
        residual_scale=args.residual_scale,
    )
    cache_configuration = {
        "skeleton_layout": args.skeleton_layout,
        "skeleton_dir": args.skeleton_dir,
        "hand42_skeleton_dir": args.hand42_skeleton_dir,
        "residual_scale": float(args.residual_scale),
    }
    records = []
    print(
        f"Dev samples={len(dataset)} device={device} "
        f"checkpoints={len(specs)}",
        flush=True,
    )
    for index, (label, checkpoint_path) in enumerate(specs, start=1):
        cache_path = cache_dir / f"{label}.pt"
        if cache_matches_checkpoint(cache_path, checkpoint_path):
            cache = load_logit_cache(cache_path)
            cache_is_compatible = all(
                cache.get(key) == value
                for key, value in cache_configuration.items()
            )
        else:
            cache_is_compatible = False
        if cache_is_compatible:
            status = "reused"
        else:
            print(
                f"[{index:02d}/{len(specs):02d}] extracting {label}",
                flush=True,
            )
            cache = extract_checkpoint_logit_cache(
                model=model,
                checkpoint_path=checkpoint_path,
                dataloader=dataloader,
                device=device,
                label=label,
                skeleton_layout=args.skeleton_layout,
            )
            cache.update(cache_configuration)
            save_logit_cache(cache, cache_path)
            status = "created"
        record = {
            "label": label,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": cache["checkpoint_sha256"],
            "cache_path": str(cache_path),
            "samples": len(cache["references"]),
            "valid_frames": sum(
                int(fragment.size(0)) for fragment in cache["log_probs"]
            ),
            "status": status,
        }
        records.append(record)
        print(
            f"[{index:02d}/{len(specs):02d}] {label}: {status}, "
            f"frames={record['valid_frames']}",
            flush=True,
        )

    manifest = {
        "schema_version": 1,
        "method": "cslt_dev_full_log_probability_cache",
        "precision": "fp32_inference_fp16_storage",
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "device": str(device),
        **cache_configuration,
        "records": records,
    }
    atomic_write_json(output_dir / "cache_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
