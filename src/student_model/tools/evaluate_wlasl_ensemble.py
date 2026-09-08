"""Fit checkpoint-ensemble weights on WLASL validation and evaluate test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.distillation.reproducibility import (
    seed_everything,
    sha256_file,
)
from src.student_model.tools.average_wlasl_checkpoints import (
    extract_state_dict,
)
from src.student_model.tools.calibrate_wlasl_fusion import (
    fuse_branch_logits,
    optimize_fusion_logits,
)
from src.student_model.tools.evaluate_wlasl_tta import (
    _topk,
    collect_view,
)


def _metrics(logits, labels):
    return {
        "top1": _topk(logits, labels, 1),
        "top5": _topk(logits, labels, 5),
        "loss": float(
            torch.nn.functional.cross_entropy(logits, labels).item()
        ),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/student/st_gcn/wlasl2000/"
        "recover_from_37_10.yaml",
    )
    parser.add_argument("--checkpoints", nargs="+", required=True)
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
    checkpoint_paths = [Path(path).resolve() for path in args.checkpoints]
    output_path = Path(args.output).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    device = torch.device(args.device)

    validation_logits = []
    test_logits = []
    validation_labels = None
    test_labels = None
    for model_index, checkpoint_path in enumerate(checkpoint_paths):
        print(
            f"Checkpoint {model_index + 1}/{len(checkpoint_paths)}: "
            f"{checkpoint_path}",
            flush=True,
        )
        state_dict = extract_state_dict(
            torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=False,
            )
        )
        model = MultiStreamSTGCN(**config["model_args"])
        model.load_state_dict(state_dict, strict=True)
        model.to(device).eval()

        val_logits, val_labels = collect_view(
            model,
            config,
            "val",
            0.5,
            device,
            args.batch_size,
            args.workers,
            args.seed,
        )
        current_test_logits, current_test_labels = collect_view(
            model,
            config,
            "test",
            0.5,
            device,
            args.batch_size,
            args.workers,
            args.seed,
        )
        validation_logits.append(val_logits)
        test_logits.append(current_test_logits)
        if validation_labels is None:
            validation_labels = val_labels
            test_labels = current_test_labels
        elif not torch.equal(validation_labels, val_labels):
            raise RuntimeError("Validation order differs across checkpoints")
        elif not torch.equal(test_labels, current_test_labels):
            raise RuntimeError("Test order differs across checkpoints")
        del model
        torch.cuda.empty_cache()

    validation_stack = torch.stack(validation_logits, dim=1).to(device)
    validation_labels_device = validation_labels.to(device)
    initial_logits = torch.zeros(
        len(checkpoint_paths),
        device=device,
        dtype=validation_stack.dtype,
    )
    optimized_logits, history = optimize_fusion_logits(
        validation_stack,
        validation_labels_device,
        initial_logits,
        max_iter=args.max_iter,
    )
    ensemble_weights = torch.softmax(optimized_logits, dim=0).cpu()

    test_stack = torch.stack(test_logits, dim=1)
    optimized_cpu = optimized_logits.cpu()
    validation_fused = fuse_branch_logits(
        validation_stack.cpu(),
        optimized_cpu,
    )
    test_fused = fuse_branch_logits(test_stack, optimized_cpu)
    uniform_validation = validation_stack.cpu().mean(dim=1)
    uniform_test = test_stack.mean(dim=1)

    report = {
        "schema_version": 1,
        "method": "validation_cross_entropy_checkpoint_ensemble",
        "seed": args.seed,
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "checkpoints": [
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "validation": _metrics(
                    validation_logits[index],
                    validation_labels,
                ),
                "test": _metrics(test_logits[index], test_labels),
            }
            for index, path in enumerate(checkpoint_paths)
        ],
        "optimization": history,
        "raw_logits": optimized_cpu.tolist(),
        "weights": ensemble_weights.tolist(),
        "uniform_validation": _metrics(
            uniform_validation,
            validation_labels,
        ),
        "uniform_test": _metrics(uniform_test, test_labels),
        "optimized_validation": _metrics(
            validation_fused,
            validation_labels,
        ),
        "optimized_test": _metrics(test_fused, test_labels),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
