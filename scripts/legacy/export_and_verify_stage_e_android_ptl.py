#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export D2-v2 (2L Conformer) and D5 (3L Conformer) to Android Lite 1.13.1 .ptl
into an isolated delivery directory (never touching android/app/src/main/assets/),
and verify Dev-20 real holistic77 sample parity, bytecode version, size, and latency.

Must be invoked with the project-local PyTorch 1.13.1 Python:
  .tools/python310/python.exe -u -X utf8 scripts/deploy/export_and_verify_stage_e_android_ptl.py
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

if os.name == "nt" and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(str(Path(sys.executable).resolve().parent))

import numpy as np
import torch
from torch.jit.mobile import _get_model_bytecode_version
from torch.utils.mobile_optimizer import optimize_for_mobile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.deploy.csl_daily_contract import CONTRACT
from scripts.deploy.export_for_android import (
    CslDailyAndroidWrapper,
    _build_model,
    _detect_sequence_head_config,
    _load_weights,
    android_lite_exporter_compatibility_error,
)

D2V2_CKPT = PROJECT_ROOT / "work_dir/CSL/stage_d2v2_conformer_seed42_20261127_v2_lowram/best_model_by_dev_wer.pt"
D5_CKPT = PROJECT_ROOT / "work_dir/CSL/stage_d5_conformer3_e0init_seed123_20261128_d5_lowram/best_model_by_dev_wer.pt"
GLOBAL_INDEX = PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json"
SKELETONS77_DIR = PROJECT_ROOT / "processed/csl_daily/skeletons77"
OUT_DIR = PROJECT_ROOT / "output/stage_e_final_delivery_20261128"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_real_dev20_joints() -> list[tuple[str, torch.Tensor]]:
    from src.common.datasets.cslt_dataset import CSLTDataset

    ds = CSLTDataset(
        global_index_path=str(GLOBAL_INDEX),
        subset="dev",
        in_channels=3,
        skeleton_dir=str(SKELETONS77_DIR),
        expected_num_points=77,
        load_teacher=False,
        cache_limit=0,
    )
    samples = []
    for i in range(20):
        item = ds[i]
        j = item["joints"].float()
        if j.ndim == 3:  # [3, T, 77] -> [1, 3, T, 77, 1]
            j = j.unsqueeze(0).unsqueeze(-1)
        elif j.ndim == 4:  # [3, T, 77, 1] -> [1, 3, T, 77, 1]
            j = j.unsqueeze(0)
        samples.append((item["vid"], j.contiguous()))
    return samples


def export_one(name: str, ckpt: Path, out_ptl: Path, dev20: list[tuple[str, torch.Tensor]], quantize_int8: bool = False) -> dict:
    raw = torch.load(ckpt, map_location="cpu")
    state = raw.get("model_state_dict") or raw.get("state_dict") or raw
    state = {k.removeprefix("module."): v for k, v in state.items()}
    cfg = _detect_sequence_head_config(state)
    model = _build_model(**cfg)
    model.load_state_dict(state, strict=True)
    model.eval()

    eager_wrapper = CslDailyAndroidWrapper(model).eval()
    target_wrapper = eager_wrapper
    if quantize_int8:
        q_model = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        ).eval()
        target_wrapper = CslDailyAndroidWrapper(q_model).eval()

    example = torch.zeros(1, 3, 96, CONTRACT.point_count, 1)
    with torch.inference_mode():
        traced = torch.jit.trace(target_wrapper, example, strict=False)
        traced = torch.jit.freeze(traced.eval())
        optimized = optimize_for_mobile(traced)

    out_ptl.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_ptl.with_suffix(".tmp.ptl")
    optimized._save_for_lite_interpreter(str(tmp))
    os.replace(tmp, out_ptl)

    with out_ptl.open("rb") as f:
        bc_ver = int(_get_model_bytecode_version(f))

    # Reload via torch.jit.load and check Dev-20 real holistic77 parity
    loaded = torch.jit.load(str(out_ptl), map_location="cpu").eval()
    max_abs_diff = 0.0
    max_greedy_mismatch = 0
    with torch.inference_mode():
        for vid, joints in dev20:
            y_eager = eager_wrapper(joints)
            y_lite = loaded(joints)
            assert y_eager.shape == y_lite.shape, f"Shape mismatch on {vid}: {y_eager.shape} vs {y_lite.shape}"
            diff = float((y_eager - y_lite).abs().max().item())
            if diff > max_abs_diff:
                max_abs_diff = diff
            g_e = y_eager.argmax(dim=-1)
            g_l = y_lite.argmax(dim=-1)
            max_greedy_mismatch += int((g_e != g_l).sum().item())

    # Benchmark 96f CPU latency (1T and 4T)
    lat = {}
    x96 = torch.randn(1, 3, 96, CONTRACT.point_count, 1)
    for n_th in (1, 4):
        torch.set_num_threads(n_th)
        with torch.inference_mode():
            _ = loaded(x96)
            t0 = time.perf_counter()
            for _ in range(5):
                _ = loaded(x96)
            lat[f"cpu_{n_th}t_96f_ms"] = round((time.perf_counter() - t0) * 1000.0 / 5.0, 1)

    rec = {
        "name": name,
        "quantized_int8_linear": quantize_int8,
        "source_checkpoint": str(ckpt),
        "detected_cfg": cfg,
        "output_ptl": str(out_ptl),
        "size_mb": round(out_ptl.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(out_ptl),
        "torch_version": torch.__version__,
        "lite_bytecode_version": bc_ver,
        "dev20_max_abs_logit_diff": max_abs_diff,
        "dev20_greedy_frame_mismatches": max_greedy_mismatch,
        "parity_passed_1e3": bool(max_abs_diff < 1e-3),
        "latency": lat,
    }
    print(
        f"[Android Lite 1.13.1] {name:28s} | size={rec['size_mb']:.2f} MB | bc_v={bc_ver} | "
        f"dev20_max_diff={max_abs_diff:.2e} | greedy_mismatches={max_greedy_mismatch} | "
        f"1T={lat['cpu_1t_96f_ms']}ms, 4T={lat['cpu_4t_96f_ms']}ms",
        flush=True,
    )
    return rec


def main():
    err = android_lite_exporter_compatibility_error(torch.__version__)
    if err:
        raise RuntimeError(err)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev20 = load_real_dev20_joints()
    print(f"[Android Lite 1.13.1] Loaded {len(dev20)} real Dev skeletons77 clips (torch={torch.__version__})", flush=True)

    exports = [
        export_one("d2v2_conformer2_fp32", D2V2_CKPT, OUT_DIR / "csl_daily_conformer2_d2v2_fp32.ptl", dev20, quantize_int8=False),
        export_one("d2v2_conformer2_int8_linear", D2V2_CKPT, OUT_DIR / "csl_daily_conformer2_d2v2_int8.ptl", dev20, quantize_int8=True),
        export_one("d5_conformer3_fp32", D5_CKPT, OUT_DIR / "csl_daily_conformer3_d5_fp32.ptl", dev20, quantize_int8=False),
        export_one("d5_conformer3_int8_linear", D5_CKPT, OUT_DIR / "csl_daily_conformer3_d5_int8.ptl", dev20, quantize_int8=True),
    ]
    report = {
        "torch_version": torch.__version__,
        "android_lite_runtime_version": CONTRACT.android_lite_runtime_version,
        "production_asset_untouched": True,
        "exports": exports,
    }
    report_path = OUT_DIR / "android_ptl_export_verification.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved Android .ptl verification report to {report_path}", flush=True)


if __name__ == "__main__":
    main()
