#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Measure VAC (seq CTC vs conv CTC vs VA-KL) gradient norms on 64 Train samples
and run a CUDA memory stress test on the 2 longest clips at 1.3x length."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.common.teacher_cache import atomic_write_json
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.logit_loss import MultiTaskLoss
from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.train_cslt import (
    load_model_checkpoint,
    prepare_input,
    set_random_seed,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="work_dir/CSL/local_gloss_20261113/local/best_model_by_dev_wer.pt",
        type=Path,
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--seq-hidden", type=int, default=256)
    parser.add_argument("--seq-layers", type=int, default=2)
    parser.add_argument("--seq-dropout", type=float, default=0.2)
    parser.add_argument("--va-temperature", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=20261123)
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_random_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    global_index_path = PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json"
    with global_index_path.open("r", encoding="utf-8") as f:
        global_index = json.load(f)
    train_ids = sorted(vid for vid, m in global_index.items() if m.get("subset") == "train")
    chosen_ids = sorted(random.Random(args.seed).sample(train_ids, args.samples))

    dataset = CSLTDataset(
        global_index_path=str(global_index_path),
        subset="train",
        in_channels=3,
        expected_num_points=42,
        load_teacher=False,
    )
    id_to_idx = {vid: i for i, vid in enumerate(dataset.sample_ids)}
    subset = Subset(dataset, [id_to_idx[vid] for vid in chosen_ids])
    loader = DataLoader(subset, batch_size=2, shuffle=False, collate_fn=cslt_collate_fn, num_workers=0)

    encoder = MultiStreamSTGCN(
        num_class=10,
        in_channels=3,
        graph_args={"layout": "openpose", "strategy": "spatial"},
        edge_importance_weighting=True,
        dropout=0.1,
    )
    model = CSLTModel(
        encoder=encoder,
        in_channels=768,
        out_channels=1024,
        num_classes=2005,
        sequence_head="bilstm",
        seq_hidden=args.seq_hidden,
        seq_layers=args.seq_layers,
        seq_dropout=args.seq_dropout,
    )
    load_model_checkpoint(model, args.checkpoint)
    model.to(device).eval()

    criterion = MultiTaskLoss(
        ctc_weight=1.0,
        ctc_blank=2004,
        student_num_classes=2005,
        ctc_normalization="token",
        conv_ctc_weight=1.0,
        va_weight=1.0,
        va_temperature=args.va_temperature,
    ).to(device)

    seq_ctc_norms, conv_ctc_norms, va_norms = [], [], []
    seq_ctc_vals, conv_ctc_vals, va_vals = [], [], []
    for batch in loader:
        joints, bones, motion, input_lengths, gloss_ids, gloss_lengths, *_ = prepare_input(
            batch, device, "hand42"
        )
        student_lengths = (input_lengths - 1) // 4 + 1
        with torch.backends.cudnn.flags(enabled=False):
            outputs = model(joints=joints, bones=bones, motion=motion, output_lengths=student_lengths)
            adapted = outputs["adapted_feat"]
            adapted.retain_grad()
            losses = criterion(
                student_logits=outputs["ctc_logits"].float(),
                teacher_logits=None,
                gloss_ids=gloss_ids,
                student_lengths=student_lengths,
                teacher_lengths=torch.zeros_like(student_lengths),
                gloss_lengths=gloss_lengths,
                conv_logits=outputs["conv_logits"].float(),
            )
            g_seq = torch.autograd.grad(losses["ctc"], adapted, retain_graph=True)[0]
            g_conv = torch.autograd.grad(losses["conv_ctc"], adapted, retain_graph=True)[0]
            g_va = torch.autograd.grad(losses["va"], adapted, retain_graph=False)[0]
        seq_ctc_norms.append(float(g_seq.detach().float().norm().item()))
        conv_ctc_norms.append(float(g_conv.detach().float().norm().item()))
        va_norms.append(float(g_va.detach().float().norm().item()))
        seq_ctc_vals.append(float(losses["ctc"].detach().item()))
        conv_ctc_vals.append(float(losses["conv_ctc"].detach().item()))
        va_vals.append(float(losses["va"].detach().item()))

    # Stress test: 2 longest clips stretched to 1.3x length under AMP FP16 backward.
    # Find 2 longest by loading metadata length (or array lengths of top-10 candidates).
    top_candidates = sorted(
        train_ids, key=lambda vid: int(global_index[vid].get("length", 0)), reverse=True
    )[:10]
    actual_lengths = []
    for vid in top_candidates:
        sample = dataset[id_to_idx[vid]]
        actual_lengths.append((sample["input_length"], vid))
    actual_lengths.sort(reverse=True)
    longest_vids = [vid for _, vid in actual_lengths[:2]]

    stress_info = {}
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model.train()
        from src.common.transforms.cslt_augment import SkeletonTemporalAugment
        stretch = SkeletonTemporalAugment(probability=1.0, length_min=1.3, length_max=1.3, layout="hand42")
        long_samples = [stretch(dataset[id_to_idx[vid]]) for vid in longest_vids]
        batch = cslt_collate_fn(long_samples)
        joints, bones, motion, input_lengths, gloss_ids, gloss_lengths, *_ = prepare_input(
            batch, device, "hand42"
        )
        student_lengths = (input_lengths - 1) // 4 + 1
        model.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=True):
            outputs = model(joints=joints, bones=bones, motion=motion, output_lengths=student_lengths)
        with torch.cuda.amp.autocast(enabled=False):
            losses = criterion(
                student_logits=outputs["ctc_logits"].float(),
                teacher_logits=None,
                gloss_ids=gloss_ids,
                student_lengths=student_lengths,
                teacher_lengths=torch.zeros_like(student_lengths),
                gloss_lengths=gloss_lengths,
                conv_logits=outputs["conv_logits"].float(),
            )
        losses["total"].backward()
        all_finite = all(
            p.grad is None or torch.isfinite(p.grad).all().item()
            for p in model.parameters()
        )
        stress_info = {
            "longest_vids": longest_vids,
            "stretched_lengths": input_lengths.tolist(),
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / (1024 ** 2),
            "all_grads_finite": bool(all_finite),
        }

    med_seq = float(np.median(seq_ctc_norms))
    med_conv = float(np.median(conv_ctc_norms))
    med_va = float(np.median(va_norms))
    # Recommend va_weight so VA gradient norm at adapted_feat is ~0.3-0.5x of conv_ctc gradient norm
    # (matching original VAC 25/64 ≈ 0.39 scale at T=8).
    recommended_va_weight = float(np.clip(0.4 * med_conv / max(med_va, 1e-8), 0.05, 5.0))

    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "samples": args.samples,
        "va_temperature": args.va_temperature,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "seq_head_parameters": (
            sum(p.numel() for p in model.sequence_head.parameters())
            + sum(p.numel() for p in model.seq_ctc_head.parameters())
        ),
        "median_losses": {
            "seq_ctc": float(np.median(seq_ctc_vals)),
            "conv_ctc": float(np.median(conv_ctc_vals)),
            "va_unit_weight": float(np.median(va_vals)),
        },
        "median_adapted_grad_norms": {
            "seq_ctc": med_seq,
            "conv_ctc": med_conv,
            "va_unit_weight": med_va,
            "ratio_va_to_conv": med_va / max(med_conv, 1e-8),
            "ratio_seq_to_conv": med_seq / max(med_conv, 1e-8),
        },
        "recommended_va_weight_at_0.4x_conv": recommended_va_weight,
        "cuda_1_3x_stress_test": stress_info,
    }
    atomic_write_json(args.output_dir / "vac_gradient_probe.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
