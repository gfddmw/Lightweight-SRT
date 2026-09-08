#!/usr/bin/env python
"""Train the CoSign holistic77 teacher on CSL-Daily native gloss IDs."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.common.teacher_cache import corpus_wer
from src.teacher_model.cosign_teacher import (
    DEFAULT_BLANK_ID,
    DEFAULT_NUM_CLASSES,
    CSLDailyCoSignTeacher,
    build_cosign_checkpoint,
    build_cosign_from_checkpoint,
    cosign_ctc_loss,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a CoSign-2s teacher on CSL-Daily holistic77 skeletons"
    )
    parser.add_argument(
        "--global-index",
        default="data/csl_daily/vocabularies/global_index.json",
    )
    parser.add_argument(
        "--skeleton-dir",
        default="processed/csl_daily/skeletons77",
    )
    parser.add_argument(
        "--hand42-skeleton-dir",
        default="processed/csl_daily/skeletons",
        help="Use an empty string to disable the higher-quality hand overlay",
    )
    parser.add_argument(
        "--work-dir",
        default="work_dir/cosign_holistic77_teacher_seed42",
    )
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--num-classes", type=int, default=DEFAULT_NUM_CLASSES)
    parser.add_argument("--blank-id", type=int, default=DEFAULT_BLANK_ID)
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--level", choices=("0", "1"), default="1")
    parser.add_argument("--temporal-kernel", type=int, default=5)
    parser.add_argument("--conv-type", default="K3-P2-K3-P2")
    parser.add_argument("--norm-scale", type=float, default=32.0)
    parser.add_argument("--boundary-padding", type=int, default=6)
    parser.add_argument("--auxiliary-ctc-weight", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-dev", type=int, default=None)
    return parser


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def greedy_decode_batch(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    *,
    blank_id: int,
) -> list[list[int]]:
    token_paths = logits.argmax(dim=-1).detach().cpu()
    decoded = []
    for path, length_value in zip(token_paths, lengths.tolist()):
        previous = None
        sequence = []
        for token_value in path[: int(length_value)].tolist():
            token = int(token_value)
            if token != blank_id and token != previous:
                sequence.append(token)
            previous = token
        decoded.append(sequence)
    return decoded


def _move_training_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        **batch,
        "joints": batch["joints"].to(device, non_blocking=True),
        "input_lengths": batch["input_lengths"].to(device, non_blocking=True),
        "gloss_ids": batch["gloss_ids"].to(device, non_blocking=True),
        "gloss_lengths": batch["gloss_lengths"].to(device, non_blocking=True),
    }


def train_one_batch(
    model: CSLDailyCoSignTeacher,
    batch: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    blank_id: int,
    auxiliary_weight: float,
    use_amp: bool,
    scaler: torch.cuda.amp.GradScaler | None = None,
) -> dict[str, float]:
    model.train()
    batch = _move_training_batch(batch, device)
    optimizer.zero_grad(set_to_none=True)
    amp_enabled = bool(use_amp and device.type == "cuda")
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
        output = model(batch["joints"], batch["input_lengths"])
        loss, components = cosign_ctc_loss(
            output,
            batch["gloss_ids"],
            batch["gloss_lengths"],
            blank_id=blank_id,
            auxiliary_weight=auxiliary_weight,
        )
    if not torch.isfinite(loss):
        raise FloatingPointError("CoSign teacher produced a non-finite training loss")
    if scaler is not None and amp_enabled:
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()
    return {
        "loss": float(loss.detach().cpu()),
        **{name: float(value.detach().cpu()) for name, value in components.items()},
    }


@torch.inference_mode()
def evaluate(
    model: CSLDailyCoSignTeacher,
    dataloader: DataLoader,
    *,
    device: torch.device,
    blank_id: int,
    auxiliary_weight: float,
) -> dict[str, float]:
    model.eval()
    references: list[list[int]] = []
    hypotheses: list[list[int]] = []
    losses = []
    for batch in dataloader:
        batch = _move_training_batch(batch, device)
        output = model(batch["joints"], batch["input_lengths"])
        loss, _ = cosign_ctc_loss(
            output,
            batch["gloss_ids"],
            batch["gloss_lengths"],
            blank_id=blank_id,
            auxiliary_weight=auxiliary_weight,
        )
        losses.append(float(loss.cpu()))
        hypotheses.extend(
            greedy_decode_batch(output["logits"], output["lengths"], blank_id=blank_id)
        )
        references.extend(
            row[: int(length)].detach().cpu().tolist()
            for row, length in zip(batch["gloss_ids"], batch["gloss_lengths"].tolist())
        )
    return {
        "loss": float(np.mean(losses)),
        "wer": corpus_wer(references, hypotheses),
    }


def _limited_dataset(dataset, limit: int | None):
    if limit is None:
        return dataset
    if limit <= 0:
        raise ValueError("Dataset limit must be positive")
    return Subset(dataset, range(min(limit, len(dataset))))


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _stage_specs(level: str) -> tuple[tuple[int, int], ...]:
    return ((64, 1), (128, 1), (256, 1)) if level == "0" else ((64, 2), (128, 2), (256, 1))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; pass --device cpu")
    if not 0 <= args.blank_id < args.num_classes:
        raise ValueError("blank-id must be inside the CoSign class dimension")
    set_random_seed(args.seed)
    device = torch.device(args.device)
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    hand_overlay = args.hand42_skeleton_dir or None

    train_dataset = _limited_dataset(
        CSLTDataset(
            global_index_path=args.global_index,
            subset="train",
            in_channels=3,
            skeleton_dir=args.skeleton_dir,
            hand42_skeleton_dir=hand_overlay,
            expected_num_points=77,
            load_teacher=False,
        ),
        args.limit_train,
    )
    dev_dataset = _limited_dataset(
        CSLTDataset(
            global_index_path=args.global_index,
            subset="dev",
            in_channels=3,
            skeleton_dir=args.skeleton_dir,
            hand42_skeleton_dir=hand_overlay,
            expected_num_points=77,
            load_teacher=False,
        ),
        args.limit_dev,
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader_options = {
        "collate_fn": cslt_collate_fn,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        **loader_options,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        **loader_options,
    )

    start_epoch = 1
    best_wer = float("inf")
    if args.resume:
        model, metadata = build_cosign_from_checkpoint(args.resume, map_location=device)
        if model.num_classes != args.num_classes:
            raise ValueError("Resume checkpoint class count differs from --num-classes")
        start_epoch = int(metadata["epoch"]) + 1
        best_wer = float(metadata["dev_wer"])
    else:
        model = CSLDailyCoSignTeacher(
            num_classes=args.num_classes,
            hidden_size=args.hidden_size,
            stage_specs=_stage_specs(args.level),
            temporal_kernel=args.temporal_kernel,
            conv_type=args.conv_type,
            norm_scale=args.norm_scale,
            boundary_padding=args.boundary_padding,
        )
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    if args.resume:
        raw_checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        optimizer_state = raw_checkpoint.get("optimizer_state_dict")
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.fp16 and device.type == "cuda"))
    training_config = vars(args)
    (work_dir / "run_config.json").write_text(
        json.dumps(training_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    for epoch in range(start_epoch, args.epochs + 1):
        running = []
        for batch_index, batch in enumerate(train_loader, start=1):
            metrics = train_one_batch(
                model,
                batch,
                optimizer,
                device=device,
                blank_id=args.blank_id,
                auxiliary_weight=args.auxiliary_ctc_weight,
                use_amp=args.fp16,
                scaler=scaler,
            )
            running.append(metrics["loss"])
            if batch_index % 100 == 0:
                print(
                    f"Epoch {epoch:02d} batch {batch_index:05d}/{len(train_loader):05d} "
                    f"loss={np.mean(running[-100:]):.6f}",
                    flush=True,
                )
        dev = evaluate(
            model,
            dev_loader,
            device=device,
            blank_id=args.blank_id,
            auxiliary_weight=args.auxiliary_ctc_weight,
        )
        print(
            f"Epoch {epoch:02d} train_loss={np.mean(running):.6f} "
            f"dev_loss={dev['loss']:.6f} dev_wer={dev['wer']:.4f}%",
            flush=True,
        )
        payload = build_cosign_checkpoint(
            model,
            optimizer=optimizer,
            epoch=epoch,
            dev_wer=dev["wer"],
            config=training_config,
        )
        _atomic_torch_save(payload, work_dir / "last.pt")
        if dev["wer"] < best_wer:
            best_wer = dev["wer"]
            _atomic_torch_save(payload, work_dir / "best_model_by_dev_wer.pt")
            (work_dir / "best_dev_metrics.json").write_text(
                json.dumps({"epoch": epoch, **dev}, indent=2) + "\n",
                encoding="utf-8",
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
