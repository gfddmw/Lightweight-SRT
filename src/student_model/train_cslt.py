#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train the retained CSL-Daily student with CTC and optional native-frame KD."""

import argparse
import io
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.common.teacher_cache import atomic_write_json, validate_cache_for_training
from src.common.transforms.cslt_augment import SkeletonSpatialAugment
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.four_part_stgcn import FourPartMultiStreamSTGCN
from src.student_model.architecture.logit_loss import MultiTaskLoss
from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.evaluate_cslt import evaluate_model


class DualLogger:
    """Mirror console output to a UTF-8 training log."""

    def __init__(self, terminal, file_path):
        self.terminal = terminal
        self.log_file = open(file_path, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.terminal.flush()
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()


class DevWEREarlyStopping:
    def __init__(self, patience=0, min_delta=0.0, start_epoch=1):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.start_epoch = int(start_epoch)
        self.best_wer = float("inf")
        self.bad_evaluations = 0

    @property
    def enabled(self):
        return self.patience > 0

    def step(self, wer, epoch_number):
        wer = float(wer)
        if wer < self.best_wer - self.min_delta:
            self.best_wer = wer
            self.bad_evaluations = 0
            return False
        if epoch_number >= self.start_epoch:
            self.bad_evaluations += 1
        return self.enabled and self.bad_evaluations >= self.patience

    def state_dict(self):
        return {
            "best_wer": self.best_wer,
            "bad_evaluations": self.bad_evaluations,
        }

    def load_state_dict(self, state):
        self.best_wer = float(state.get("best_wer", float("inf")))
        self.bad_evaluations = int(state.get("bad_evaluations", 0))


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_weights_only_checkpoint(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def checkpoint_state_dict(checkpoint, path):
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict"):
            if key in checkpoint:
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict) or not checkpoint:
        raise ValueError(f"Checkpoint has no model state: {path}")
    return {
        key.removeprefix("module."): value
        for key, value in checkpoint.items()
    }


def load_model_checkpoint(model, checkpoint_path):
    state = checkpoint_state_dict(
        load_weights_only_checkpoint(checkpoint_path),
        checkpoint_path,
    )
    model.load_state_dict(state, strict=True)
    print(f"Loaded complete CSL-Daily checkpoint ({len(state)} tensors): {checkpoint_path}")
    return model


def load_pretrained_weights(model, weights_path):
    """Load a WLASL encoder and discard its isolated-word classifier."""
    state = checkpoint_state_dict(load_weights_only_checkpoint(weights_path), weights_path)
    target = model.state_dict()
    mapped = {}
    for key, value in state.items():
        if "fcn" in key or key == "fusion_weights":
            continue
        candidates = [f"encoder.{key}"]
        if "." in key:
            stream, suffix = key.split(".", 1)
            if stream in {"joint_net", "bone_net", "motion_net"}:
                candidates.insert(0, f"encoder.{stream}.hand_net.{suffix}")
        for candidate in candidates:
            if candidate in target and target[candidate].shape == value.shape:
                mapped[candidate] = value
                break
    if not mapped:
        raise ValueError(f"No compatible WLASL encoder tensors found: {weights_path}")
    model.load_state_dict(mapped, strict=False)
    print(f"Loaded {len(mapped)} WLASL encoder tensors: {weights_path}")
    return model


def load_hand42_checkpoint_into_holistic77(model, checkpoint_path):
    """Transfer a complete hand42 model into the holistic77 hand path."""
    state = checkpoint_state_dict(
        load_weights_only_checkpoint(checkpoint_path),
        checkpoint_path,
    )
    target = model.state_dict()
    mapped = {}
    group_counts = {
        "joint_net": 0,
        "bone_net": 0,
        "motion_net": 0,
        "temporal_adapter": 0,
        "ctc_head": 0,
    }
    for source_key, value in state.items():
        target_key = None
        for stream in ("joint_net", "bone_net", "motion_net"):
            prefix = f"encoder.{stream}."
            if source_key.startswith(prefix):
                target_key = f"{prefix}hand_net.{source_key[len(prefix):]}"
                group_counts[stream] += 1
                break
        if source_key.startswith(("temporal_adapter.", "ctc_head.")):
            target_key = source_key
            group_counts[source_key.split(".", 1)[0]] += 1
        if (
            target_key in target
            and target[target_key].shape == value.shape
        ):
            mapped[target_key] = value
    missing = [name for name, count in group_counts.items() if count == 0]
    if missing:
        raise ValueError(
            "hand42 checkpoint is missing transfer groups: " + ", ".join(missing)
        )
    model.load_state_dict(mapped, strict=False)
    print(f"Transferred {len(mapped)} hand42 tensors into holistic77: {checkpoint_path}")
    return model


def prepare_input(batch, device, skeleton_layout="hand42", load_teacher_logits=False):
    joints = batch["joints"]
    bones = batch["bones"]
    motion = batch["motion"]
    expected_points = {"hand42": 42, "holistic77": 77}
    if skeleton_layout not in expected_points:
        raise ValueError(f"Unsupported skeleton layout: {skeleton_layout}")
    if joints.shape[-2] != expected_points[skeleton_layout]:
        raise ValueError(
            f"{skeleton_layout} expects {expected_points[skeleton_layout]} points, "
            f"got {joints.shape[-2]}"
        )
    if joints.shape != bones.shape or joints.shape != motion.shape:
        raise ValueError("joint, bone, and motion input shapes must match")

    if skeleton_layout == "hand42":
        def split_hands(value):
            return torch.cat([value[..., :21, :], value[..., 21:, :]], dim=-1)
        joints, bones, motion = map(split_hands, (joints, bones, motion))

    teacher_logits = (
        batch["teacher_logits"].to(device)
        if load_teacher_logits
        else None
    )
    return (
        joints.to(device),
        bones.to(device),
        motion.to(device),
        batch["input_lengths"].to(device),
        batch["gloss_ids"].to(device),
        batch["gloss_lengths"].to(device),
        teacher_logits,
        batch["teacher_lengths"].to(device),
    )


def kd_weight_for_epoch(
    base_weight,
    epoch_number,
    total_epochs,
    warmup_epochs=0,
    decay_start_epoch=0,
    final_weight=None,
):
    base_weight = float(base_weight)
    if base_weight == 0:
        return 0.0
    if warmup_epochs > 0 and epoch_number <= warmup_epochs:
        return base_weight * epoch_number / warmup_epochs
    if final_weight is None or decay_start_epoch <= 0 or epoch_number < decay_start_epoch:
        return base_weight
    if total_epochs <= decay_start_epoch:
        return float(final_weight)
    progress = (epoch_number - decay_start_epoch) / (total_epochs - decay_start_epoch)
    progress = min(max(progress, 0.0), 1.0)
    return base_weight + (float(final_weight) - base_weight) * progress


def build_optimizer(model, optimizer_name, lr, encoder_lr_scale, weight_decay):
    encoder_parameters = list(model.encoder.parameters())
    encoder_ids = {id(parameter) for parameter in encoder_parameters}
    head_parameters = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in encoder_ids
    ]
    groups = [
        {
            "name": "encoder",
            "params": encoder_parameters,
            "lr": lr * encoder_lr_scale,
        },
        {"name": "head", "params": head_parameters, "lr": lr},
    ]
    optimizer_class = optim.AdamW if optimizer_name == "adamw" else optim.Adam
    return optimizer_class(groups, lr=lr, weight_decay=weight_decay)


def select_primary_dev_metrics(result):
    if "wer" in result:
        return result
    if "ctc" in result:
        return result["ctc"]
    raise ValueError("Dev evaluation did not return CTC metrics")


def update_best_dev_checkpoint(model, metrics, best_wer, work_dir, epoch_number):
    wer = float(metrics["wer"])
    if wer >= best_wer:
        return best_wer, False
    checkpoint_path = work_dir / "best_model_by_dev_wer.pt"
    torch.save(
        {
            "epoch": int(epoch_number),
            "model_state_dict": model.state_dict(),
            "dev_metrics": metrics,
        },
        checkpoint_path,
    )
    atomic_write_json(
        work_dir / "best_dev_metrics.json",
        {"epoch": int(epoch_number), **metrics},
    )
    return wer, True


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="CSL-Daily CTC/native-frame-KD student trainer"
    )
    parser.add_argument(
        "--global_index_path",
        default="data/csl_daily/vocabularies/global_index.json",
    )
    parser.add_argument(
        "--student_gloss_vocab_path",
        default="data/csl_daily/vocabularies/gloss_vocab.json",
    )
    parser.add_argument(
        "--skeleton_layout",
        choices=("hand42", "holistic77"),
        default="hand42",
    )
    parser.add_argument("--skeleton_dir")
    parser.add_argument("--hand42_skeleton_dir")
    parser.add_argument(
        "--teacher_cache_root",
        help="Validated 2005-class student-native teacher cache",
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--accumulation_steps", type=int, default=8)
    parser.add_argument("--max_train_batches", type=int)
    parser.add_argument("--work_dir", default="work_dir/CSL")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--optimizer", choices=("adam", "adamw"), default="adam")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--encoder_lr_scale", type=float, default=1.0)
    parser.add_argument("--lr_scheduler", choices=("none", "plateau"), default="none")
    parser.add_argument("--lr_scheduler_factor", type=float, default=0.5)
    parser.add_argument("--lr_scheduler_patience", type=int, default=1)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--early_stopping_patience", type=int, default=0)
    parser.add_argument("--early_stopping_min_delta", type=float, default=0.0)
    parser.add_argument("--early_stopping_start_epoch", type=int, default=1)
    parser.add_argument("--eval_interval", type=int, default=0)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument(
        "--temporal_adapter",
        choices=("legacy", "residual_multiscale"),
        default="legacy",
    )
    parser.add_argument("--temporal_adapter_bottleneck", type=int, default=256)
    parser.add_argument("--temporal_adapter_dropout", type=float, default=0.1)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--load_weights")
    initialization.add_argument("--load_model_checkpoint")
    initialization.add_argument("--load_hand42_model_checkpoint")
    initialization.add_argument("--resume_checkpoint")
    parser.add_argument(
        "--kd_type",
        choices=("native_frame",),
        default="native_frame",
    )
    parser.add_argument("--kd_weight", type=float, default=0.0)
    parser.add_argument("--kd_temperature", type=float, default=2.0)
    parser.add_argument("--kd_warmup_epochs", type=int, default=0)
    parser.add_argument("--kd_decay_start_epoch", type=int, default=0)
    parser.add_argument("--kd_final_weight", type=float)
    parser.add_argument("--ce_weight", type=float, default=0.0)
    parser.add_argument("--spatial_augment_probability", type=float, default=0.0)
    parser.add_argument("--spatial_augment_rotation_deg", type=float, default=5.0)
    parser.add_argument("--spatial_augment_scale_min", type=float, default=0.9)
    parser.add_argument("--spatial_augment_scale_max", type=float, default=1.1)
    parser.add_argument("--spatial_augment_translation", type=float, default=0.02)
    return parser


def validate_args(args):
    if args.kd_weight < 0 or args.ce_weight < 0:
        raise ValueError("loss weights must be non-negative")
    if args.kd_temperature <= 0:
        raise ValueError("--kd_temperature must be positive")
    if args.kd_weight > 0 and not args.teacher_cache_root:
        raise ValueError("--teacher_cache_root is required when KD is enabled")
    if args.accumulation_steps <= 0 or args.batch_size <= 0:
        raise ValueError("batch and accumulation sizes must be positive")
    if args.epochs <= 0 or args.lr <= 0:
        raise ValueError("epochs and learning rate must be positive")
    if not 0 < args.encoder_lr_scale <= 1:
        raise ValueError("--encoder_lr_scale must be in (0, 1]")
    if args.weight_decay < 0:
        raise ValueError("--weight_decay must be non-negative")
    if args.eval_interval < 0 or args.eval_batch_size <= 0:
        raise ValueError("evaluation controls are invalid")
    if (
        args.lr_scheduler != "none" or args.early_stopping_patience > 0
    ) and args.eval_interval <= 0:
        raise ValueError("scheduler/early stopping requires --eval_interval > 0")
    if args.skeleton_layout != "holistic77" and (
        args.hand42_skeleton_dir or args.load_hand42_model_checkpoint
    ):
        raise ValueError("hand42 overlay/transfer requires holistic77")
    if not 0 <= args.temporal_adapter_dropout < 1:
        raise ValueError("--temporal_adapter_dropout must be in [0,1)")
    if args.temporal_adapter_bottleneck <= 0:
        raise ValueError("--temporal_adapter_bottleneck must be positive")


def build_model(args):
    if args.skeleton_layout == "holistic77":
        encoder = FourPartMultiStreamSTGCN(
            num_class=10,
            in_channels=3,
            edge_importance_weighting=True,
        )
    else:
        encoder = MultiStreamSTGCN(
            num_class=10,
            in_channels=3,
            graph_args={"layout": "openpose", "strategy": "spatial"},
            edge_importance_weighting=True,
        )
    return CSLTModel(
        encoder=encoder,
        in_channels=768,
        out_channels=1024,
        num_classes=2005,
        temporal_adapter_type=args.temporal_adapter,
        temporal_adapter_bottleneck_channels=args.temporal_adapter_bottleneck,
        temporal_adapter_dropout=args.temporal_adapter_dropout,
    )


def main(argv=None):
    if sys.platform == "win32" and argv is None:
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer,
            encoding="utf-8",
            line_buffering=True,
        )
        sys.stderr = io.TextIOWrapper(
            sys.stderr.buffer,
            encoding="utf-8",
            line_buffering=True,
        )
    args = build_arg_parser().parse_args(argv)
    validate_args(args)
    set_random_seed(args.seed)

    global_index_path = Path(args.global_index_path)
    if not global_index_path.is_absolute():
        global_index_path = PROJECT_ROOT / global_index_path
    with global_index_path.open("r", encoding="utf-8") as file:
        global_index = json.load(file)
    train_sample_ids = [
        sample_id
        for sample_id, metadata in global_index.items()
        if metadata.get("subset") == "train"
    ]
    validated_cache = None
    if args.kd_weight > 0:
        validated_cache = validate_cache_for_training(
            args.teacher_cache_root,
            train_sample_ids,
            require_features=False,
            require_logits=True,
        )

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    if argv is None:
        sys.stdout = DualLogger(sys.stdout, work_dir / "train.log")
        sys.stderr = DualLogger(sys.stderr, work_dir / "train.log")

    transform = None
    if args.spatial_augment_probability > 0:
        transform = SkeletonSpatialAugment(
            probability=args.spatial_augment_probability,
            rotation_degrees=args.spatial_augment_rotation_deg,
            scale_min=args.spatial_augment_scale_min,
            scale_max=args.spatial_augment_scale_max,
            translation=args.spatial_augment_translation,
        )
    dataset_kwargs = {
        "global_index_path": str(global_index_path),
        "in_channels": 3,
        "skeleton_dir": args.skeleton_dir,
        "hand42_skeleton_dir": args.hand42_skeleton_dir,
        "expected_num_points": 77 if args.skeleton_layout == "holistic77" else 42,
        "load_teacher": False,
    }
    train_dataset = CSLTDataset(
        subset="train",
        teacher_logits_dir=validated_cache["logits"] if validated_cache else None,
        load_teacher_logits=args.kd_weight > 0,
        load_teacher_features=False,
        teacher_num_classes=2005,
        transform=transform,
        **dataset_kwargs,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=cslt_collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        generator=generator,
    )
    dev_loader = None
    id_to_gloss = None
    if args.eval_interval > 0:
        dev_dataset = CSLTDataset(subset="dev", **dataset_kwargs)
        dev_loader = DataLoader(
            dev_dataset,
            batch_size=args.eval_batch_size,
            shuffle=False,
            collate_fn=cslt_collate_fn,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
        )
        with Path(args.student_gloss_vocab_path).open("r", encoding="utf-8") as file:
            vocab = json.load(file)["vocab"]
        id_to_gloss = {value: key for key, value in vocab.items()}

    model = build_model(args)
    if args.load_model_checkpoint:
        load_model_checkpoint(model, args.load_model_checkpoint)
    elif args.load_hand42_model_checkpoint:
        load_hand42_checkpoint_into_holistic77(
            model,
            args.load_hand42_model_checkpoint,
        )
    elif args.load_weights:
        load_pretrained_weights(model, args.load_weights)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    teacher_map = torch.arange(2005) if args.kd_weight > 0 else None
    loss_function = MultiTaskLoss(
        ctc_weight=1.0,
        kd_weight=args.kd_weight,
        ce_weight=args.ce_weight,
        kd_temperature=args.kd_temperature,
        ctc_blank=2004,
        teacher_to_student_map=teacher_map,
        student_num_classes=2005,
        teacher_blank=2004,
        kd_exclude_blank=False,
        kd_type="native_frame",
    ).to(device)
    optimizer = build_optimizer(
        model,
        args.optimizer,
        args.lr,
        args.encoder_lr_scale,
        args.weight_decay,
    )
    scheduler = None
    if args.lr_scheduler == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=args.lr_scheduler_factor,
            patience=args.lr_scheduler_patience,
            min_lr=args.min_lr,
        )
    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16)
    early_stopping = DevWEREarlyStopping(
        args.early_stopping_patience,
        args.early_stopping_min_delta,
        args.early_stopping_start_epoch,
    )
    start_epoch = 0
    best_ctc_loss = float("inf")
    best_dev_wer = float("inf")
    if args.resume_checkpoint:
        checkpoint = load_weights_only_checkpoint(args.resume_checkpoint)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and checkpoint.get("scheduler_state_dict"):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if checkpoint.get("scaler_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        early_stopping.load_state_dict(checkpoint.get("early_stopping_state_dict", {}))
        start_epoch = int(checkpoint["epoch"])
        best_ctc_loss = float(checkpoint.get("best_ctc_loss", float("inf")))
        best_dev_wer = float(checkpoint.get("best_dev_wer", float("inf")))

    run_metadata = {
        "seed": args.seed,
        "method": "ctc_native_frame_kd" if args.kd_weight > 0 else "ctc_only",
        "skeleton_layout": args.skeleton_layout,
        "kd_type": "native_frame",
        "kd_weight": args.kd_weight,
        "kd_temperature": args.kd_temperature,
        "kd_warmup_epochs": args.kd_warmup_epochs,
        "kd_decay_start_epoch": args.kd_decay_start_epoch,
        "kd_final_weight": args.kd_final_weight,
        "teacher_cache_root": str(validated_cache["root"]) if validated_cache else None,
        "teacher_cache_manifest_sha256": (
            validated_cache["manifest_sha256"] if validated_cache else None
        ),
        "optimizer": args.optimizer,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "encoder_lr_scale": args.encoder_lr_scale,
        "batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "temporal_adapter_type": args.temporal_adapter,
        "fp16": args.fp16,
    }
    atomic_write_json(work_dir / "run_metadata.json", run_metadata)
    print("Run metadata: " + json.dumps(run_metadata, ensure_ascii=False))

    max_batches = args.max_train_batches or len(train_loader)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        optimizer.zero_grad()
        loss_function.kd_weight = kd_weight_for_epoch(
            args.kd_weight,
            epoch + 1,
            args.epochs,
            args.kd_warmup_epochs,
            args.kd_decay_start_epoch,
            args.kd_final_weight,
        )
        totals = []
        ctc_values = []
        kd_values = []
        for batch_index, batch in enumerate(train_loader):
            if batch_index >= max_batches:
                break
            (
                joints,
                bones,
                motion,
                input_lengths,
                gloss_ids,
                gloss_lengths,
                teacher_logits,
                teacher_lengths,
            ) = prepare_input(
                batch,
                device,
                args.skeleton_layout,
                load_teacher_logits=args.kd_weight > 0,
            )
            student_lengths = (input_lengths - 1) // 4 + 1
            with torch.cuda.amp.autocast(enabled=args.fp16):
                outputs = model(joints=joints, bones=bones, motion=motion)
            with torch.cuda.amp.autocast(enabled=False):
                losses = loss_function(
                    student_logits=outputs["ctc_logits"].float(),
                    teacher_logits=(
                        teacher_logits.float()
                        if teacher_logits is not None
                        else None
                    ),
                    gloss_ids=gloss_ids,
                    student_lengths=student_lengths,
                    teacher_lengths=teacher_lengths,
                    gloss_lengths=gloss_lengths,
                )
            scaler.scale(losses["total"] / args.accumulation_steps).backward()
            should_step = (
                (batch_index + 1) % args.accumulation_steps == 0
                or batch_index + 1 == max_batches
                or batch_index + 1 == len(train_loader)
            )
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            totals.append(float(losses["total"].detach()))
            ctc_values.append(float(losses["ctc"].detach()))
            kd_values.append(float(losses.get("kd", torch.tensor(0.0)).detach()))
            if (batch_index + 1) % 10 == 0:
                print(
                    f"Epoch [{epoch + 1:02d}/{args.epochs:02d}] "
                    f"Batch [{batch_index + 1:04d}/{max_batches:04d}] "
                    f"CTC={ctc_values[-1]:.6f} KD={kd_values[-1]:.6f} "
                    f"KDWeight={loss_function.kd_weight:.6f} "
                    f"Total={totals[-1]:.6f}"
                )

        mean_total = float(np.mean(totals))
        mean_ctc = float(np.mean(ctc_values))
        mean_kd = float(np.mean(kd_values))
        print(
            f"Epoch {epoch + 1} finished: CTC={mean_ctc:.6f}, "
            f"KD={mean_kd:.6f}, Total={mean_total:.6f}"
        )

        dev_metrics = None
        stop_training = False
        if dev_loader is not None and (
            (epoch + 1) % args.eval_interval == 0 or epoch + 1 == args.epochs
        ):
            result = evaluate_model(
                model=model,
                dataloader=dev_loader,
                device=device,
                id_to_gloss=id_to_gloss,
                fp16=args.fp16,
                show_progress=True,
                description=f"Dev epoch {epoch + 1}",
                skeleton_layout=args.skeleton_layout,
                decoder="greedy",
            )
            dev_metrics = select_primary_dev_metrics(result)
            atomic_write_json(
                work_dir / f"dev_metrics_epoch_{epoch + 1}.json",
                {"epoch": epoch + 1, "ctc": dev_metrics},
            )
            best_dev_wer, improved = update_best_dev_checkpoint(
                model,
                dev_metrics,
                best_dev_wer,
                work_dir,
                epoch + 1,
            )
            print(f"Dev WER={dev_metrics['wer']:.4f}%")
            if scheduler is not None:
                scheduler.step(dev_metrics["wer"])
            stop_training = early_stopping.step(dev_metrics["wer"], epoch + 1)
            if improved:
                print(f"Updated best Dev-WER checkpoint: {best_dev_wer:.4f}%")

        ctc_improved = mean_ctc < best_ctc_loss
        best_ctc_loss = min(best_ctc_loss, mean_ctc)
        checkpoint = {
            "checkpoint_version": 4,
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "scaler_state_dict": scaler.state_dict(),
            "early_stopping_state_dict": early_stopping.state_dict(),
            "best_ctc_loss": best_ctc_loss,
            "best_dev_wer": best_dev_wer,
            "loss": mean_total,
            "ctc_loss": mean_ctc,
            "kd_loss": mean_kd,
            "kd_weight": loss_function.kd_weight,
            "dev_metrics": dev_metrics,
            "run_metadata": run_metadata,
        }
        checkpoint_path = work_dir / f"epoch_{epoch + 1}_loss_{mean_total:.4f}.pt"
        torch.save(checkpoint, checkpoint_path)
        if ctc_improved:
            torch.save(model.state_dict(), work_dir / "best_model.pt")
        if stop_training:
            print(f"Early stopping at epoch {epoch + 1}.")
            break


if __name__ == "__main__":
    main()
