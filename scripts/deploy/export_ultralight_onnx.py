#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export trained UltraLightCSLR checkpoint to calibrated INT8 QDQ ONNX for Android deployment."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.deploy.csl_daily_contract import CONTRACT
from scripts.deploy.export_onnx_models import (
    _prune_unused_initializers,
    find_forbidden_onnx_nodes,
    sha256_file,
)
from scripts.deploy.fast_acoustic_onnx import (
    SkeletonCalibrationReader,
    load_dev_skeletons,
)
from src.student_model.architecture.ultra_light_cslr import (
    UltraLightCSLR,
    UltraLightDeployWrapper,
)


@torch.inference_mode()
def export_ultralight_onnx(
    checkpoint_path: Path,
    out_dir: Path,
    model_stem: str = "csl_daily_holistic77_ultralight_plus",
    calib_samples: int = 96,
    use_ema: bool | None = None,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(checkpoint_path).resolve()
    ckpt_sha = sha256_file(ckpt)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)

    model_cfg = dict(payload["model_config"])
    model_cfg["dropout"] = 0.0
    model = UltraLightCSLR(**model_cfg).eval()
    pick_ema = payload.get("best_uses_ema", True) if use_ema is None else use_ema
    state = payload["ema_state_dict"] if (pick_ema and "ema_state_dict" in payload) else payload["model_state_dict"]
    model.load_state_dict(state, strict=True)
    wrapper = UltraLightDeployWrapper(model).eval()

    deploy_params = int(
        sum(
            p.numel()
            for n, p in model.named_parameters()
            if not n.startswith(("conv_ctc_head", "feat_kd_proj"))
        )
    )

    ex = torch.randn(1, 3, 96, CONTRACT.point_count, 1, dtype=torch.float32) * 0.1
    fp32_raw = out_dir / f"{model_stem}_fp32_raw.onnx"
    fp32_prep = out_dir / f"{model_stem}_fp32.onnx"
    int8_path = out_dir / f"{model_stem}_int8_qdq.onnx"

    torch.onnx.export(
        wrapper,
        (ex,),
        str(fp32_raw),
        input_names=["joints"],
        output_names=["ctc_logits"],
        dynamic_axes={"joints": {2: "num_frames"}, "ctc_logits": {1: "out_steps"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    m_fp32 = _prune_unused_initializers(onnx.load(str(fp32_raw)))
    aux_nodes = find_forbidden_onnx_nodes(m_fp32)
    assert not aux_nodes, f"Forbidden aux nodes leaked: {aux_nodes[:10]}"
    onnx.save(m_fp32, str(fp32_raw))

    quant_pre_process(
        input_model_path=str(fp32_raw),
        output_model_path=str(fp32_prep),
        skip_optimization=False,
        skip_onnx_shape=False,
        skip_symbolic_shape=True,
    )
    m_prep = onnx.load(str(fp32_prep))
    exclude_nodes = [n.name for n in m_prep.graph.node if "seq_ctc_head" in n.name]

    calib_arrays = [
        x for _, x in load_dev_skeletons(limit=calib_samples, stride=max(1, 1077 // max(calib_samples, 1)))
    ]
    quantize_static(
        model_input=str(fp32_prep),
        model_output=str(int8_path),
        calibration_data_reader=SkeletonCalibrationReader(calib_arrays),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv", "MatMul"],
        nodes_to_exclude=exclude_nodes,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
        extra_options={
            "ActivationSymmetric": False,
            "WeightSymmetric": True,
            "MatMulConstBOnly": True,
        },
    )
    m_int8 = _prune_unused_initializers(onnx.load(str(int8_path)))
    onnx.save(m_int8, str(int8_path))

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(int8_path), so, providers=["CPUExecutionProvider"])

    dyn_parity = {}
    for t_len in [16, 32, 64, 96, 160, 208]:
        x = np.random.RandomState(t_len).randn(1, 3, t_len, CONTRACT.point_count, 1).astype(np.float32) * 0.1
        y_e = wrapper(torch.from_numpy(x)).numpy()
        y_q = sess.run(None, {"joints": x})[0]
        assert y_q.shape == y_e.shape and np.isfinite(y_q).all()
        dyn_parity[str(t_len)] = {
            "out_steps": int(y_q.shape[1]),
            "int8_max_abs_diff": float(np.max(np.abs(y_q - y_e))),
        }

    x96 = np.random.RandomState(42).randn(1, 3, 96, CONTRACT.point_count, 1).astype(np.float32) * 0.1
    for _ in range(5):
        sess.run(None, {"joints": x96})
    runs = []
    for _ in range(25):
        t0 = time.perf_counter()
        sess.run(None, {"joints": x96})
        runs.append((time.perf_counter() - t0) * 1000.0)
    t96_med = float(np.median(runs))

    dev20 = [x for _, x in load_dev_skeletons(limit=20)]
    d20_lat = []
    for x in dev20:
        t0 = time.perf_counter()
        sess.run(None, {"joints": x})
        d20_lat.append((time.perf_counter() - t0) * 1000.0)

    int8_bytes = int8_path.stat().st_size
    manifest = {
        "schema_version": 4,
        "runtime": "onnxruntime_mobile",
        "precision": "int8_qdq",
        "architecture": {"model_kind": "ultralight_cslr", **model_cfg},
        "total_parameters": deploy_params,
        "model_asset": int8_path.name,
        "model_sha256": sha256_file(int8_path),
        "model_bytes": int8_bytes,
        "model_mib": round(int8_bytes / 1048576.0, 4),
        "fp32_bytes": fp32_prep.stat().st_size,
        "source_checkpoint": str(ckpt),
        "source_checkpoint_sha256": ckpt_sha,
        "dynamic_length_parity": dyn_parity,
        "dev20_parity": {
            "desktop_4t_t96_median_ms": t96_med,
            "desktop_4t_int8_mean_ms": float(np.mean(d20_lat)),
        },
        "decoder": {
            "type": "ctc_prefix_beam",
            "blank_id": CONTRACT.blank_id,
            "token_min_id": CONTRACT.token_min_id,
            "token_max_id": CONTRACT.token_max_id,
            "temperature": CONTRACT.temperature,
            "blank_bias": CONTRACT.blank_bias,
            "beam_width": CONTRACT.beam_width,
            "token_top_k": CONTRACT.token_top_k,
        },
    }
    (out_dir / f"{int8_path.name}.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[UltraLightExport] {int8_path.name}: {manifest['model_mib']:.2f} MiB | "
        f"T96_med={t96_med:.2f}ms | Dev20_mean={np.mean(d20_lat):.2f}ms",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output/ultralight_plus_onnx")
    parser.add_argument("--model-stem", type=str, default="csl_daily_holistic77_ultralight_plus")
    parser.add_argument("--calib-samples", type=int, default=96)
    args = parser.parse_args()
    export_ultralight_onnx(
        checkpoint_path=args.checkpoint,
        out_dir=args.output_dir,
        model_stem=args.model_stem,
        calib_samples=args.calib_samples,
    )


if __name__ == "__main__":
    main()
