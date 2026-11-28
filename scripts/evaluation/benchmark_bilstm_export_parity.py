#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Verify TorchScript export parity on 20 real Dev clips and measure CPU latency."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.mobile_optimizer import optimize_for_mobile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.datasets.cslt_dataset import CSLTDataset
from src.common.teacher_cache import atomic_write_json
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.train_cslt import load_model_checkpoint


class Hand42ExportWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, joints: torch.Tensor, bones: torch.Tensor, motion: torch.Tensor) -> torch.Tensor:
        return self.model(joints=joints, bones=bones, motion=motion)["ctc_logits"]


def split_hand42(tensor: torch.Tensor) -> torch.Tensor:
    # [C, T, 42] -> [1, C, T, 21, 2]
    x = tensor.unsqueeze(0).unsqueeze(-1)
    return torch.cat([x[..., :21, :], x[..., 21:, :]], dim=-1)


def benchmark_variant(sequence_head: str, dev_samples: list[dict], checkpoint: Path) -> dict:
    torch.manual_seed(42)
    encoder = MultiStreamSTGCN(
        num_class=10,
        in_channels=3,
        graph_args={"layout": "openpose", "strategy": "spatial"},
        edge_importance_weighting=True,
    )
    model = CSLTModel(
        encoder=encoder,
        in_channels=768,
        out_channels=1024,
        num_classes=2005,
        sequence_head=sequence_head,
        seq_hidden=256,
        seq_layers=2,
        seq_dropout=0.2,
    )
    load_model_checkpoint(model, checkpoint)
    wrapper = Hand42ExportWrapper(model).eval()

    ex_j = split_hand42(dev_samples[0]["joints"])
    ex_b = split_hand42(dev_samples[0]["bones"])
    ex_m = split_hand42(dev_samples[0]["motion"])
    with torch.inference_mode():
        traced = torch.jit.trace(wrapper, (ex_j, ex_b, ex_m), strict=False)
        traced = torch.jit.freeze(traced.eval())
        optimized = optimize_for_mobile(traced)

    tmp_ptl = PROJECT_ROOT / "output" / "bilstm_export_parity_20261123" / f"probe_{sequence_head}.ptl"
    tmp_ptl.parent.mkdir(parents=True, exist_ok=True)
    optimized._save_for_lite_interpreter(str(tmp_ptl))
    loaded = torch.jit.load(str(tmp_ptl), map_location="cpu").eval()

    max_abs_diffs = []
    with torch.inference_mode():
        for sample in dev_samples:
            j = split_hand42(sample["joints"])
            b = split_hand42(sample["bones"])
            m = split_hand42(sample["motion"])
            eager_out = wrapper(j, b, m)
            lite_out = loaded(j, b, m)
            max_abs_diffs.append(float((eager_out - lite_out).abs().max().item()))

    # Single-thread CPU latency benchmark on 96-frame and 128-frame clips
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    latencies = {}
    try:
        for frames in (96, 128):
            dummy = torch.zeros(1, 3, frames, 21, 2)
            with torch.inference_mode():
                for _ in range(3):
                    _ = loaded(dummy, dummy, dummy)
                times = []
                for _ in range(15):
                    t0 = time.perf_counter()
                    _ = loaded(dummy, dummy, dummy)
                    times.append((time.perf_counter() - t0) * 1000.0)
            latencies[f"frames_{frames}_median_ms"] = float(np.median(times))
            latencies[f"frames_{frames}_mean_ms"] = float(np.mean(times))
    finally:
        torch.set_num_threads(prev_threads)

    size_mb = tmp_ptl.stat().st_size / (1024 ** 2)
    tmp_ptl.unlink(missing_ok=True)
    return {
        "sequence_head": sequence_head,
        "parameters": sum(p.numel() for p in model.parameters()),
        "ptl_size_mb": round(size_mb, 2),
        "dev20_max_abs_logit_diff": max(max_abs_diffs),
        "dev20_median_abs_logit_diff": float(np.median(max_abs_diffs)),
        "parity_under_1e3": max(max_abs_diffs) < 1e-3,
        "cpu_1thread_latency": latencies,
    }


def main():
    ckpt = PROJECT_ROOT / "work_dir/CSL/local_gloss_20261113/local/best_model_by_dev_wer.pt"
    ds = CSLTDataset(
        global_index_path=str(PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json"),
        subset="dev",
        in_channels=3,
        expected_num_points=42,
        load_teacher=False,
    )
    samples = [ds[i] for i in range(20)]
    ds.executor.shutdown(wait=True)

    report = {
        "checkpoint": str(ckpt),
        "num_dev_samples": len(samples),
        "torch_version": torch.__version__,
        "legacy": benchmark_variant("none", samples, ckpt),
        "bilstm": benchmark_variant("bilstm", samples, ckpt),
    }
    out_path = PROJECT_ROOT / "output/bilstm_export_parity_20261123/parity_and_latency.json"
    atomic_write_json(out_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
