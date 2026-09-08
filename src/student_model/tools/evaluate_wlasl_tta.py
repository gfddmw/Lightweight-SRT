"""Select temporal multi-crop TTA on WLASL val, then evaluate test once."""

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


def aggregate_view_logits(view_logits, method="logits"):
    """Aggregate logits shaped [sample, view, class]."""
    if method == "logits":
        return view_logits.mean(dim=1)
    if method == "probabilities":
        return torch.softmax(view_logits, dim=2).mean(dim=1)
    raise ValueError(f"Unsupported TTA aggregation: {method}")


def _topk(scores, labels, k):
    predictions = scores.topk(k, dim=1).indices
    return float(
        predictions.eq(labels.view(-1, 1)).any(dim=1).float().mean().item()
    )


def _feeder_args(config, subset, crop_ratio):
    feeder_args = deepcopy(config["test_feeder_args"])
    feeder_args["subset"] = subset
    feeder_args["is_train"] = False
    feeder_args["temporal_crop_ratio"] = float(crop_ratio)
    feeder_args.pop("teacher_logits_dir", None)
    feeder_args.pop("teacher_feature_dir", None)
    if subset == "val":
        feeder_args["bones_dir"] = None
        feeder_args["motion_dir"] = None
    return feeder_args


def collect_view(
    model,
    config,
    subset,
    crop_ratio,
    device,
    batch_size,
    workers,
    seed,
):
    dataset = MultiStreamSkeletonDataset(
        **_feeder_args(config, subset, crop_ratio)
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        worker_init_fn=seed_worker,
        generator=make_generator(seed + 10),
    )
    logits_fragments = []
    label_fragments = []
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            streams, labels = batch
            streams = {
                name: tensor.float().to(device)
                for name, tensor in streams.items()
            }
            logits, _ = model(**streams)
            logits_fragments.append(logits.cpu())
            label_fragments.append(labels.long().cpu())
            if index % 5 == 0:
                print(
                    f"{subset} view={crop_ratio:.2f}: "
                    f"batch {index + 1}/{len(loader)}",
                    flush=True,
                )
    return torch.cat(logits_fragments), torch.cat(label_fragments)


def _candidate_metrics(view_logits, labels, indices, method):
    selected = view_logits[:, indices]
    scores = aggregate_view_logits(selected, method=method)
    if method == "logits":
        loss = F.cross_entropy(scores, labels).item()
    else:
        loss = F.nll_loss(scores.clamp_min(1e-12).log(), labels).item()
    return {
        "views": indices,
        "method": method,
        "loss": float(loss),
        "top1": _topk(scores, labels, 1),
        "top5": _topk(scores, labels, 5),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/student/st_gcn/wlasl2000/"
        "recover_from_37_10.yaml",
    )
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--view_ratios",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.5, 0.75, 1.0],
    )
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    seed_everything(args.seed, deterministic=True)
    config_path = Path(args.config).resolve()
    weights_path = Path(args.weights).resolve()
    output_path = Path(args.output).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    state_dict = extract_state_dict(
        torch.load(weights_path, map_location="cpu", weights_only=False)
    )
    device = torch.device(args.device)
    model = MultiStreamSTGCN(**config["model_args"])
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

    val_views = []
    val_labels = None
    for ratio in args.view_ratios:
        logits, labels = collect_view(
            model,
            config,
            "val",
            ratio,
            device,
            args.batch_size,
            args.workers,
            args.seed,
        )
        val_views.append(logits)
        if val_labels is None:
            val_labels = labels
        elif not torch.equal(val_labels, labels):
            raise RuntimeError("Validation sample order changed across views")
    val_view_logits = torch.stack(val_views, dim=1)

    center_index = min(
        range(len(args.view_ratios)),
        key=lambda index: abs(args.view_ratios[index] - 0.5),
    )
    view_sets = {
        "center": [center_index],
        "three_crop": sorted({0, center_index, len(args.view_ratios) - 1}),
        "five_crop": list(range(len(args.view_ratios))),
    }
    validation_candidates = []
    for name, indices in view_sets.items():
        for method in ("logits", "probabilities"):
            metrics = _candidate_metrics(
                val_view_logits,
                val_labels,
                indices,
                method,
            )
            metrics["name"] = name
            metrics["ratios"] = [args.view_ratios[index] for index in indices]
            validation_candidates.append(metrics)

    selected = max(
        validation_candidates,
        key=lambda item: (
            item["top1"],
            -item["loss"],
            -len(item["views"]),
            item["method"] == "logits",
        ),
    )
    print("Selected on validation:", json.dumps(selected, sort_keys=True))

    test_views = []
    test_labels = None
    for index in selected["views"]:
        ratio = args.view_ratios[index]
        logits, labels = collect_view(
            model,
            config,
            "test",
            ratio,
            device,
            args.batch_size,
            args.workers,
            args.seed,
        )
        test_views.append(logits)
        if test_labels is None:
            test_labels = labels
        elif not torch.equal(test_labels, labels):
            raise RuntimeError("Test sample order changed across views")
    test_view_logits = torch.stack(test_views, dim=1)
    test_scores = aggregate_view_logits(
        test_view_logits,
        method=selected["method"],
    )
    test_metrics = {
        "top1": _topk(test_scores, test_labels, 1),
        "top5": _topk(test_scores, test_labels, 5),
    }

    report = {
        "schema_version": 1,
        "seed": args.seed,
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "checkpoint": str(weights_path),
        "checkpoint_sha256": sha256_file(weights_path),
        "view_ratios": args.view_ratios,
        "validation_candidates": validation_candidates,
        "selected": selected,
        "test": test_metrics,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
