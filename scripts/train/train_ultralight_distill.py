#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Distill UltraLightCSLR (>=20x pure-CPU speedup) from Born-Again D6+MSKA pure-skeleton teacher.

Strictly trains on subset=='train' and validates on subset=='dev' (1,077 sentences).
NEVER accesses subset=='test'.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.student_model.architecture.ultra_light_cslr import (
    UltraLightCSLR,
    UltraLightDeployWrapper,
)
from src.student_model.evaluation.error_analysis import sentence_errors, summarize_errors

BLANK_ID = 2004
NUM_CLASSES = 2005


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DistillSkeletonDataset(Dataset):
    def __init__(
        self,
        items: list[tuple[str, dict[str, Any]]],
        skel_dir: Path,
        teacher_root: Path | None,
        augment: bool = False,
        max_frames: int = 320,
        preload_joints: bool = False,
    ):
        self.items = items
        self.skel_dir = skel_dir
        self.teacher_root = teacher_root
        self.augment = augment
        self.max_frames = max_frames
        self._cache: dict[str, np.ndarray] = {}
        if preload_joints:
            for sid, _ in items:
                self._cache[sid] = self._load_joints(sid)

    def _load_joints(self, sid: str) -> np.ndarray:
        arr = np.load(self.skel_dir / f"{sid}.npy")
        if arr.ndim == 3 and arr.shape[1] == 77 and arr.shape[2] >= 3:
            return arr[:, :, :3].astype(np.float32)
        return np.transpose(arr[:3], (1, 2, 0)).astype(np.float32)

    def __len__(self) -> int:
        return len(self.items)

    def _augment_joints(self, j: np.ndarray) -> np.ndarray:
        # j: [T, 77, 3]
        if random.random() < 0.5:
            scale = random.uniform(0.92, 1.08)
            tx = random.uniform(-0.025, 0.025)
            ty = random.uniform(-0.025, 0.025)
            angle = math.radians(random.uniform(-8.0, 8.0))
            ca, sa = math.cos(angle), math.sin(angle)
            valid = (np.abs(j).sum(axis=-1, keepdims=True) > 1e-6).astype(np.float32)
            cx, cy = 0.5, 0.5
            x = (j[..., 0] - cx) * scale
            y = (j[..., 1] - cy) * scale
            xr = x * ca - y * sa + cx + tx
            yr = x * sa + y * ca + cy + ty
            j = j.copy()
            j[..., 0] = xr
            j[..., 1] = yr
            j *= valid
        if random.random() < 0.3 and j.shape[0] >= 24:
            t = j.shape[0]
            w = random.randint(2, max(2, int(t * 0.08)))
            s = random.randint(0, t - w)
            j = j.copy()
            j[s : s + w] = 0.0
        return j

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sid, meta = self.items[idx]
        joints = self._cache.get(sid)
        if joints is None:
            joints = self._load_joints(sid)

        if self.augment:
            joints = self._augment_joints(joints)

        t_len = joints.shape[0]
        gloss_ids = [int(x) for x in meta["gloss_ids"]]
        out: dict[str, Any] = {
            "sid": sid,
            "joints": torch.from_numpy(np.transpose(joints, (2, 0, 1))[..., None]),  # [3, T, 77, 1]
            "length": t_len,
            "gloss_ids": torch.tensor(gloss_ids, dtype=torch.long),
        }
        if self.teacher_root is not None:
            l_path = self.teacher_root / "logits" / f"{sid}.npy"
            f_path = self.teacher_root / "features" / f"{sid}.npy"
            if l_path.is_file() and f_path.is_file():
                out["t_log_probs"] = torch.from_numpy(np.load(l_path).astype(np.float32))
                out["t_feat"] = torch.from_numpy(np.load(f_path).astype(np.float32))
        return out


def collate_distill(batch: list[dict[str, Any]]) -> dict[str, Any]:
    bsz = len(batch)
    max_t = max(item["length"] for item in batch)
    joints = torch.zeros((bsz, 3, max_t, 77, 1), dtype=torch.float32)
    lengths = torch.zeros((bsz,), dtype=torch.long)
    targets = []
    target_lengths = torch.zeros((bsz,), dtype=torch.long)
    sids = []

    has_teacher = all("t_log_probs" in item for item in batch)
    max_out = (max_t - 1) // 4 + 1
    t_log_probs = torch.zeros((bsz, max_out, NUM_CLASSES), dtype=torch.float32) if has_teacher else None
    t_feat = torch.zeros((bsz, max_out, 512), dtype=torch.float32) if has_teacher else None
    t_valid = torch.zeros((bsz, max_out), dtype=torch.bool) if has_teacher else None

    for i, item in enumerate(batch):
        t = item["length"]
        joints[i, :, :t] = item["joints"]
        lengths[i] = t
        g = item["gloss_ids"]
        targets.append(g)
        target_lengths[i] = g.numel()
        sids.append(item["sid"])
        if has_teacher:
            tl = item["t_log_probs"]
            tf = item["t_feat"]
            s_out = min(tl.shape[0], (t - 1) // 4 + 1, max_out)
            t_log_probs[i, :s_out] = tl[:s_out]
            t_feat[i, :s_out] = tf[:s_out]
            t_valid[i, :s_out] = True

    return {
        "sids": sids,
        "joints": joints,
        "lengths": lengths,
        "targets": torch.cat(targets, dim=0),
        "target_lengths": target_lengths,
        "target_lists": [g.tolist() for g in targets],
        "t_log_probs": t_log_probs,
        "t_feat": t_feat,
        "t_valid": t_valid,
    }


def compute_distill_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, Any],
    ctc_fn: nn.CTCLoss,
    *,
    conv_ctc_weight: float = 0.5,
    kd_logit_weight: float = 1.5,
    kd_feat_weight: float = 0.6,
    va_weight: float = 0.2,
    kd_temp: float = 1.5,
    blank_frame_weight: float = 0.15,
) -> tuple[torch.Tensor, dict[str, float]]:
    seq_logits = outputs["ctc_logits"].float()  # [B, T_out, C]
    conv_logits = outputs["conv_logits"].float()
    proj_feat = outputs["proj_feat"].float()  # [B, T_out, 512]

    out_lens = ((batch["lengths"] - 1) // 4 + 1).clamp(min=1, max=seq_logits.shape[1])
    seq_log_probs = F.log_softmax(seq_logits, dim=-1)
    conv_log_probs = F.log_softmax(conv_logits, dim=-1)

    total_tokens = batch["target_lengths"].sum().clamp(min=1).float()
    ctc_seq = ctc_fn(
        seq_log_probs.transpose(0, 1),
        batch["targets"],
        out_lens,
        batch["target_lengths"],
    ) / total_tokens
    ctc_conv = ctc_fn(
        conv_log_probs.transpose(0, 1),
        batch["targets"],
        out_lens,
        batch["target_lengths"],
    ) / total_tokens

    loss = ctc_seq + conv_ctc_weight * ctc_conv
    stats = {
        "ctc_seq": float(ctc_seq.detach().item()),
        "ctc_conv": float(ctc_conv.detach().item()),
    }

    # Self-distillation VAC: align conv_logits to detached seq_logits
    bsz, t_out, _ = seq_logits.shape
    pos = torch.arange(t_out, device=seq_logits.device).unsqueeze(0)
    valid_mask = pos < out_lens.unsqueeze(1)  # [B, T_out]
    if va_weight > 0:
        va_temp = 4.0
        p_t = F.softmax(seq_logits.detach() / va_temp, dim=-1)
        log_p_s = F.log_softmax(conv_logits / va_temp, dim=-1)
        kl_va = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (va_temp * va_temp)
        va_loss = (kl_va * valid_mask.float()).sum() / valid_mask.float().sum().clamp(min=1.0)
        loss = loss + va_weight * va_loss
        stats["va"] = float(va_loss.detach().item())

    # Teacher Logit + Feature KD
    if batch["t_log_probs"] is not None:
        t_lp = batch["t_log_probs"].to(seq_logits.device, non_blocking=True)
        t_ft = batch["t_feat"].to(seq_logits.device, non_blocking=True)
        t_val = batch["t_valid"].to(seq_logits.device, non_blocking=True) & valid_mask

        # Teacher log_probs -> temperature-scaled soft targets
        t_probs = F.softmax(t_lp / kd_temp, dim=-1)
        s_log_probs = F.log_softmax(seq_logits / kd_temp, dim=-1)
        kl_frame = F.kl_div(s_log_probs, t_probs, reduction="none").sum(dim=-1) * (kd_temp * kd_temp)

        # Upweight non-blank teacher frames so student focuses on gloss emissions
        is_blank = t_lp.argmax(dim=-1) == BLANK_ID
        frame_w = torch.where(is_blank, blank_frame_weight, 1.0) * t_val.float()
        kd_logit = (kl_frame * frame_w).sum() / frame_w.sum().clamp(min=1.0)
        loss = loss + kd_logit_weight * kd_logit
        stats["kd_logit"] = float(kd_logit.detach().item())

        # Feature cosine + smooth L1 KD
        m_f = t_val.float()
        cos = 1.0 - F.cosine_similarity(proj_feat, t_ft, dim=-1)
        sl1 = F.smooth_l1_loss(proj_feat, t_ft, reduction="none").mean(dim=-1)
        kd_feat = ((0.6 * cos + 0.4 * sl1) * m_f).sum() / m_f.sum().clamp(min=1.0)
        loss = loss + kd_feat_weight * kd_feat
        stats["kd_feat"] = float(kd_feat.detach().item())

    return loss, stats


@torch.inference_mode()
def evaluate_dev_greedy_pair(
    model: nn.Module,
    ema_model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    model.eval()
    ema_model.eval()
    errs_raw = []
    errs_ema = []
    for batch in loader:
        joints = batch["joints"].to(device, non_blocking=True)
        lengths = batch["lengths"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            out_raw = model(joints, lengths=lengths)["ctc_logits"].float().cpu()
            out_ema = ema_model(joints, lengths=lengths)["ctc_logits"].float().cpu()
        out_lens = ((batch["lengths"] - 1) // 4 + 1).tolist()
        for i, (sid, ref_ids, olen) in enumerate(zip(batch["sids"], batch["target_lists"], out_lens)):
            for logits_t, bucket in ((out_raw, errs_raw), (out_ema, errs_ema)):
                ids = logits_t[i, :olen].argmax(dim=-1).tolist()
                pred, prev = [], -1
                for tok in ids:
                    if tok != BLANK_ID and tok != prev:
                        pred.append(tok)
                    prev = tok
                bucket.append(sentence_errors(sid, ref_ids, pred, {}))
    return summarize_errors(errs_raw), summarize_errors(errs_ema)


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema_model.buffers(), model.buffers()):
            eb.data.copy_(b.data)


def build_model_from_preset(preset: str, dropout: float) -> tuple[UltraLightCSLR, dict[str, Any]]:
    if preset == "plus":
        cfg = dict(
            hand_channels=(64, 96),
            hand_regions=4,
            hand_embed_dim=320,
            geom_dim=160,
            tcn_channels=(320, 384, 512),
            d_model=320,
            num_heads=8,
            conformer_layers=4,
            conformer_kernel=7,
            dropout=dropout,
        )
    else:
        cfg = dict(
            hand_channels=(48, 64),
            hand_regions=4,
            hand_embed_dim=256,
            geom_dim=128,
            tcn_channels=(256, 320, 384),
            d_model=256,
            num_heads=4,
            conformer_layers=3,
            conformer_kernel=7,
            dropout=dropout,
        )
    return UltraLightCSLR(**cfg), cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill UltraLightCSLR on CSL-Daily.")
    parser.add_argument("--preset", choices=["base", "plus"], default="plus")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--min-lr", type=float, default=1.5e-5)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-batches", type=int, default=0, help="For smoke tests only")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=PROJECT_ROOT / "work_dir/CSL/ultralight_plus_distill_seed42",
    )
    parser.add_argument(
        "--teacher-root",
        type=Path,
        default=PROJECT_ROOT / "processed/csl_daily/born_again_d6_mska_fp16",
    )
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.80)
        torch.backends.cudnn.benchmark = False

    args.work_dir.mkdir(parents=True, exist_ok=True)
    index = json.loads(
        (PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json").read_text(encoding="utf-8")
    )
    skel_dir = PROJECT_ROOT / "processed/csl_daily/skeletons77"
    train_items = [
        (sid, meta)
        for sid, meta in index.items()
        if meta.get("subset") == "train" and (skel_dir / f"{sid}.npy").is_file()
    ]
    dev_items = [
        (sid, meta)
        for sid, meta in index.items()
        if meta.get("subset") == "dev" and (skel_dir / f"{sid}.npy").is_file()
    ]
    print(
        f"[UltraLight] device={device} preset={args.preset} train={len(train_items)} dev={len(dev_items)}",
        flush=True,
    )

    train_ds = DistillSkeletonDataset(train_items, skel_dir, args.teacher_root, augment=True)
    dev_ds = DistillSkeletonDataset(dev_items, skel_dir, None, augment=False, preload_joints=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_distill,
        pin_memory=(device.type == "cuda"),
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_distill,
        pin_memory=(device.type == "cuda"),
    )

    model, model_cfg = build_model_from_preset(args.preset, args.dropout)
    model.to(device)
    ema_model = copy.deepcopy(model).eval()
    deploy_params = sum(
        p.numel()
        for n, p in model.named_parameters()
        if not n.startswith(("conv_ctc_head", "feat_kd_proj"))
    )
    print(f"[UltraLight] deploy_params={deploy_params/1e6:.3f}M cfg={model_cfg}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    ctc_fn = nn.CTCLoss(blank=BLANK_ID, reduction="sum", zero_infinity=True)

    start_epoch = 1
    best_wer = 100.0
    if args.resume and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if "ema_state_dict" in ckpt:
            ema_model.load_state_dict(ckpt["ema_state_dict"], strict=True)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_wer = float(ckpt.get("best_dev_wer", 100.0))
        print(f"[UltraLight] Resumed from {args.resume} at epoch={start_epoch} best_wer={best_wer:.2f}%", flush=True)

    history = []
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        if epoch <= args.warmup_epochs:
            lr = args.lr * (epoch / max(1, args.warmup_epochs))
        else:
            prog = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = {"loss": 0.0, "ctc_seq": 0.0, "kd_logit": 0.0, "kd_feat": 0.0}
        steps = 0

        for b_idx, batch in enumerate(train_loader, start=1):
            if args.max_train_batches > 0 and b_idx > args.max_train_batches:
                break
            joints = batch["joints"].to(device, non_blocking=True)
            lengths = batch["lengths"].to(device, non_blocking=True)
            batch["targets"] = batch["targets"].to(device, non_blocking=True)
            batch["target_lengths"] = batch["target_lengths"].to(device, non_blocking=True)
            batch["lengths"] = lengths

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(joints, lengths=lengths)
                loss, stats = compute_distill_loss(outputs, batch, ctc_fn)
                scaled_loss = loss / float(args.accum_steps)

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(scaled_loss).backward()
            if b_idx % args.accum_steps == 0 or b_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if epoch <= 2:
                    ema_model.load_state_dict(model.state_dict())
                else:
                    update_ema(ema_model, model, decay=0.995)

            running["loss"] += float(loss.detach().item())
            running["ctc_seq"] += stats.get("ctc_seq", 0.0)
            running["kd_logit"] += stats.get("kd_logit", 0.0)
            running["kd_feat"] += stats.get("kd_feat", 0.0)
            steps += 1
            if steps % 500 == 0:
                print(
                    f"  [Ep {epoch:02d} step {steps}/{len(train_loader)}] "
                    f"loss={running['loss']/steps:.3f} ctc={running['ctc_seq']/steps:.3f} "
                    f"kd={running['kd_logit']/steps:.3f} ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )

        dev_raw, dev_ema = evaluate_dev_greedy_pair(model, ema_model, dev_loader, device)
        ep_wer = min(dev_raw["wer"], dev_ema["wer"])
        use_ema = dev_ema["wer"] <= dev_raw["wer"]
        dt = time.perf_counter() - t0
        rec = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": running["loss"] / max(1, steps),
            "ctc_seq": running["ctc_seq"] / max(1, steps),
            "kd_logit": running["kd_logit"] / max(1, steps),
            "kd_feat": running["kd_feat"] / max(1, steps),
            "dev_raw_greedy_wer": dev_raw["wer"],
            "dev_ema_greedy_wer": dev_ema["wer"],
            "epoch_sec": round(dt, 1),
        }
        history.append(rec)
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:5.1f}s) lr={lr:.2e} "
            f"loss={rec['train_loss']:.3f} ctc={rec['ctc_seq']:.3f} kd={rec['kd_logit']:.3f} "
            f"dev_raw={dev_raw['wer']:.2f}% dev_ema={dev_ema['wer']:.2f}%",
            flush=True,
        )

        ckpt_payload = {
            "epoch": epoch,
            "preset": args.preset,
            "model_config": model_cfg,
            "deploy_parameters": deploy_params,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "dev_raw_greedy_wer": dev_raw["wer"],
            "dev_ema_greedy_wer": dev_ema["wer"],
            "best_dev_wer": min(best_wer, ep_wer),
            "best_uses_ema": use_ema,
        }
        torch.save(ckpt_payload, args.work_dir / "latest.pt")
        if ep_wer < best_wer:
            best_wer = ep_wer
            torch.save(ckpt_payload, args.work_dir / "best_model_by_dev_wer.pt")
            print(f"  -> New best Dev greedy WER: {best_wer:.2f}% (ema={use_ema})", flush=True)
        (args.work_dir / "history.json").write_text(
            json.dumps(history, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
