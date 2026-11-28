#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Verify TorchScript Lite parity and 1-thread CPU latency for Stage B/C holistic77+BiLSTM+geom_asym."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys
import time

import torch
from torch.utils.mobile_optimizer import optimize_for_mobile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.deploy.export_for_android import CslDailyAndroidWrapper
from src.common.datasets.cslt_dataset import CSLTDataset
from src.common.teacher_cache import atomic_write_json
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.four_part_stgcn import FourPartMultiStreamSTGCN, FourPartStreamSTGCN


def main():
    torch.set_num_threads(1)
    ckpts = list((PROJECT_ROOT / "output/smoke_stage_b_v2_20261126").glob("epoch_1_loss_*.pt"))
    if not ckpts:
        raise FileNotFoundError("Run smoke_stage_b_v2_20261126 first")
    payload = torch.load(ckpts[0], map_location="cpu", weights_only=False)
    state = payload["ema_state_dict"]["module_state_dict"]

    encoder = FourPartMultiStreamSTGCN(num_class=10, in_channels=3, edge_importance_weighting=True)
    model = CSLTModel(
        encoder=encoder, in_channels=768, out_channels=1024, num_classes=2005,
        sequence_head="bilstm", seq_hidden=256, seq_layers=2, seq_dropout=0.2,
        holistic_context_head="geom_asym", holistic_context_dropout=0.15,
    )
    model.load_state_dict(state, strict=True)
    for m in model.modules():
        if isinstance(m, FourPartStreamSTGCN):
            m.body_scale = 0.0
            m.face_scale = 0.0
    wrapper = CslDailyAndroidWrapper(model).eval()

    out_dir = PROJECT_ROOT / "output/stage_b_export_parity_20261126"
    out_dir.mkdir(parents=True, exist_ok=True)
    ptl_path = out_dir / "stage_b_holistic77_bilstm_geom_asym.ptl"

    ex96 = torch.zeros(1, 3, 96, 77, 1)
    with torch.inference_mode():
        traced = torch.jit.freeze(torch.jit.trace(wrapper, ex96, strict=False).eval())
        opt = optimize_for_mobile(traced)
    opt._save_for_lite_interpreter(str(ptl_path))
    lite = torch.jit.load(str(ptl_path), map_location="cpu").eval()

    dev_ds = CSLTDataset(
        global_index_path=str(PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json"),
        subset="dev", in_channels=3, skeleton_dir=str(PROJECT_ROOT / "processed/csl_daily/skeletons77"),
        expected_num_points=77, load_teacher=False, cache_limit=0,
    )
    max_diffs = []
    with torch.inference_mode():
        for i in range(20):
            s = dev_ds[i]
            j = s["joints"].unsqueeze(0).unsqueeze(-1).float()  # [1, 3, T, 77, 1]
            y_e = wrapper(j)
            y_l = lite(j)
            max_diffs.append(float((y_e - y_l).abs().max().item()))

    latencies = {}
    with torch.inference_mode():
        for frames in (96, 128):
            inp = torch.randn(1, 3, frames, 77, 1)
            for _ in range(2):
                _ = lite(inp)
            times = []
            for _ in range(7):
                t0 = time.perf_counter()
                _ = lite(inp)
                times.append(1000.0 * (time.perf_counter() - t0))
            latencies[f"cpu_1thread_ms_{frames}f_median"] = round(statistics.median(times), 2)

    report = {
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "holistic_context_head_parameters": sum(p.numel() for p in model.holistic_context_head.parameters()),
        "ptl_size_mb": round(ptl_path.stat().st_size / (1024 * 1024), 2),
        "dev20_max_abs_logit_diff": max(max_diffs),
        "parity_under_1e3": max(max_diffs) < 1e-3,
        **latencies,
    }
    atomic_write_json(out_dir / "parity_and_latency.json", report)
    print("Stage B/C Export Parity & Latency:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
