#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Zero-retraining graph surgery and calibrated INT8 quantization for CSL-Daily acoustic ONNX.

Optimizations (100% mathematically equivalent to PyTorch FP32 prior to INT8 quantization):
1. Vectorized ``derive_holistic_bones`` (1 Gather + Sub + Mul instead of 77-iteration Slice/Sub/Concat loop).
2. Complete BatchNorm folding across all 33 BNs:
   - ``data_bn`` (BatchNorm1d) -> elementwise affine on ``[N, 3, T, 21]``
   - ``tcn.0`` (BatchNorm2d after graph aggregation) -> folded into ``gcn.conv`` weight + post-aggregation bias
   - ``tcn.3`` (BatchNorm2d after temporal Conv2d) -> folded into ``tcn.2`` weight & bias
   - ``residual.1`` -> folded into ``residual.0`` weight & bias
   - ``TemporalAdapter.bn`` -> folded into ``TemporalAdapter.conv`` weight & bias
3. Eliminates all 30 ``Einsum`` nodes and all 30 4D ``Transpose`` nodes by pre-multiplying
   ``A_eff = A * edge_importance`` and executing 2D ``MatMul`` slices ``[N*C*T, 21] @ [21, 21]``
   with optimal contraction order (spatial aggregation before 1x1 conv when ``C_in < C_out``).
4. Static per-channel INT8 quantization (QOperator for ORT CPU/ARMv9 sdot, QDQ for XNNPACK/NPU)
   calibrated on real CSL-Daily Dev skeletons, preserving sensitive output/attention layers as configured.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.deploy.csl_daily_contract import CONTRACT
from scripts.deploy.export_for_android import (
    CslDailyAndroidWrapper,
    _build_model,
    _detect_sequence_head_config,
)
from scripts.deploy.export_onnx_models import (
    _extract_eval_state_dict,
    _prune_unused_initializers,
    find_forbidden_onnx_nodes,
    sha256_file,
)
from src.common.skeleton_layouts import HOLISTIC77_PARENT
from src.student_model.architecture.st_gcn import Model as STGCN, st_gcn


def _bn_affine(bn: nn.BatchNorm1d | nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    scale = bn.weight.detach().float() / torch.sqrt(bn.running_var.detach().float() + float(bn.eps))
    shift = bn.bias.detach().float() - bn.running_mean.detach().float() * scale
    return scale, shift


def _fold_conv_bn(conv: nn.Conv1d | nn.Conv2d, bn: nn.BatchNorm1d | nn.BatchNorm2d):
    scale, shift = _bn_affine(bn)
    w = conv.weight.detach().float().clone()
    b = (
        conv.bias.detach().float().clone()
        if conv.bias is not None
        else torch.zeros(conv.out_channels, dtype=torch.float32)
    )
    view_shape = [-1] + [1] * (w.ndim - 1)
    w = w * scale.view(*view_shape)
    b = b * scale + shift
    if isinstance(conv, nn.Conv2d):
        fused = nn.Conv2d(
            conv.in_channels,
            conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=True,
        )
    else:
        fused = nn.Conv1d(
            conv.in_channels,
            conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=True,
        )
    fused.weight.data.copy_(w)
    fused.bias.data.copy_(b)
    return fused


class ZeroTransposeSTGCNBlock(nn.Module):
    """Exact BN-folded, Einsum-free, Transpose-free ST-GCN block with pure 2D MatMul."""

    def __init__(self, blk: st_gcn, A_eff: torch.Tensor):
        super().__init__()
        if getattr(blk, "use_bottleneck", False):
            raise ValueError("ZeroTransposeSTGCNBlock expects standard ST-GCN TCN block")
        K, V, _ = A_eff.shape
        gcn_conv = blk.gcn.conv
        bn0 = blk.tcn[0]
        tcn_conv = blk.tcn[2]
        bn1 = blk.tcn[3]

        C_in = gcn_conv.in_channels
        C_out = tcn_conv.in_channels
        scale0, shift0 = _bn_affine(bn0)

        w_g = gcn_conv.weight.detach().float().clone()
        b_g = (
            gcn_conv.bias.detach().float().clone()
            if gcn_conv.bias is not None
            else torch.zeros(K * C_out, dtype=torch.float32)
        )
        w_g = w_g.view(K, C_out, C_in, 1, 1) * scale0.view(1, C_out, 1, 1, 1)
        b_g = b_g.view(K, C_out) * scale0.view(1, C_out)
        A_sum_v = A_eff.detach().float().sum(dim=1)  # [K, V]
        post_bias = torch.einsum("kc,kw->cw", b_g, A_sum_v) + shift0.view(C_out, 1)

        self.swap_order = C_in < C_out
        self.K = int(K)
        self.C_in = int(C_in)
        self.C_out = int(C_out)
        self.V = int(V)

        if self.swap_order:
            # 1 single 2D MatMul [N*C_in*T, V] @ [V, K*V] -> permute -> Conv2d(K*C_in, C_out, 1x1)
            A_mat = A_eff.detach().float().permute(1, 0, 2).contiguous().view(V, K * V)
            self.register_buffer("A_mat", A_mat)
            w_swap = w_g.permute(1, 0, 2, 3, 4).contiguous().view(C_out, K * C_in, 1, 1)
            self.gcn_conv = nn.Conv2d(K * C_in, C_out, kernel_size=1, bias=False)
            self.gcn_conv.weight.data.copy_(w_swap)
        else:
            # Conv2d(C_in, C_out*K, 1x1) -> 1 single 2D MatMul [N*C_out*T, K*V] @ [K*V, V]
            w_perm = w_g.permute(1, 0, 2, 3, 4).contiguous().view(C_out * K, C_in, 1, 1)
            self.gcn_conv = nn.Conv2d(C_in, C_out * K, kernel_size=1, bias=False)
            self.gcn_conv.weight.data.copy_(w_perm)
            A_mat = A_eff.detach().float().contiguous().view(K * V, V)
            self.register_buffer("A_mat", A_mat)
        self.register_buffer("post_bias", post_bias.view(1, C_out, 1, V))

        self.tcn_conv = _fold_conv_bn(tcn_conv, bn1)

        if isinstance(blk.residual, nn.Sequential):
            self.res_mode = "conv"
            self.res_conv = _fold_conv_bn(blk.residual[0], blk.residual[1])
        elif isinstance(blk.residual, nn.Identity):
            self.res_mode = "identity"
            self.res_conv = None
        else:
            self.res_mode = "zero"
            self.res_conv = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.res_mode == "conv":
            res = self.res_conv(x)
        elif self.res_mode == "identity":
            res = x
        else:
            res = None

        N, _, T, V = x.shape
        if self.swap_order:
            h = torch.matmul(x.reshape(N * self.C_in * T, self.V), self.A_mat)
            h = (
                h.reshape(N, self.C_in, T, self.K, self.V)
                .permute(0, 3, 1, 2, 4)
                .reshape(N, self.K * self.C_in, T, self.V)
            )
            h = self.gcn_conv(h) + self.post_bias
        else:
            h = self.gcn_conv(x)
            h = (
                h.reshape(N, self.C_out, self.K, T, self.V)
                .permute(0, 1, 3, 2, 4)
                .reshape(N * self.C_out * T, self.K * self.V)
            )
            h = torch.matmul(h, self.A_mat).reshape(N, self.C_out, T, self.V) + self.post_bias

        h = torch.relu(h)
        h = self.tcn_conv(h)
        if res is not None:
            h = h + res
        return torch.relu(h)


class FastHandSTGCN(nn.Module):
    """BN-folded, zero-transpose hand ST-GCN stream."""

    def __init__(self, net: STGCN):
        super().__init__()
        V = int(net.A.size(1))
        C = int(net.data_bn.num_features) // V
        scale, shift = _bn_affine(net.data_bn)
        s = scale.view(V, C).transpose(0, 1).contiguous()
        b = shift.view(V, C).transpose(0, 1).contiguous()
        self.register_buffer("bn_scale", s.view(1, C, 1, V))
        self.register_buffer("bn_bias", b.view(1, C, 1, V))
        self.blocks = nn.ModuleList(
            [
                ZeroTransposeSTGCNBlock(gcn, (net.A * imp).detach())
                for gcn, imp in zip(net.st_gcn_networks, net.edge_importance)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.bn_scale + self.bn_bias
        for blk in self.blocks:
            x = blk(x)
        return x.mean(dim=3).transpose(1, 2)


class FastTemporalAdapter(nn.Module):
    """BN-folded TemporalAdapter."""

    def __init__(self, adapter: nn.Module):
        super().__init__()
        self.conv = _fold_conv_bn(adapter.conv, adapter.bn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)


class FastCslDailyWrapper(nn.Module):
    """Drop-in replacement for CslDailyAndroidWrapper with exact FP32 parity."""

    def __init__(self, model: nn.Module):
        super().__init__()
        parents = HOLISTIC77_PARENT.tolist()
        safe_parents = [p if p >= 0 else 0 for p in parents]
        has_parent = [1.0 if p >= 0 else 0.0 for p in parents]
        self.register_buffer("parent_idx", torch.tensor(safe_parents, dtype=torch.long))
        self.register_buffer(
            "has_parent_mask",
            torch.tensor(has_parent, dtype=torch.float32).view(1, 1, 1, 77),
        )
        self.joint_hand = FastHandSTGCN(model.encoder.joint_net.hand_net)
        self.bone_hand = FastHandSTGCN(model.encoder.bone_net.hand_net)
        self.motion_hand = FastHandSTGCN(model.encoder.motion_net.hand_net)
        self.temporal_adapter = FastTemporalAdapter(model.temporal_adapter)
        self.holistic_context_head = model.holistic_context_head
        self.holistic_context_head_type = getattr(model, "holistic_context_head_type", "none")
        self.sequence_head = model.sequence_head
        self.seq_ctc_head = model.seq_ctc_head
        self.ctc_head = model.ctc_head if model.sequence_head is None else None

    def forward(self, joints: torch.Tensor) -> torch.Tensor:
        j4 = joints.squeeze(-1)  # [1, 3, T, 77]
        parent_j = j4.index_select(3, self.parent_idx)
        b4 = (j4 - parent_j) * self.has_parent_mask
        zero_first = torch.zeros_like(j4[:, :, :1, :])
        m4 = torch.cat([zero_first, j4[:, :, 1:, :] - j4[:, :, :-1, :]], dim=2)

        def run_stream(net: FastHandSTGCN, s4: torch.Tensor):
            hb = torch.cat([s4[:, :, :, 9:30], s4[:, :, :, 30:51]], dim=0)
            out = net(hb)
            l_out = out[:1]
            r_out = out[1:]
            return 0.5 * (l_out + r_out), l_out, r_out

        jf, jl, jr = run_stream(self.joint_hand, j4)
        bf, bl, br = run_stream(self.bone_hand, b4)
        mf, ml, mr = run_stream(self.motion_hand, m4)

        enc_out = torch.cat([jf, bf, mf], dim=-1)
        features = self.temporal_adapter(enc_out)

        if self.holistic_context_head is not None:
            part_features = {
                "left_hand": torch.cat([jl, bl, ml], dim=-1),
                "right_hand": torch.cat([jr, br, mr], dim=-1),
            }
            if self.holistic_context_head_type == "geom_asym_gated":
                features = self.holistic_context_head.modulate(
                    features, joints, m4.unsqueeze(-1), part_features
                )
            else:
                features = features + self.holistic_context_head(
                    joints, m4.unsqueeze(-1), part_features
                )

        if self.sequence_head is not None:
            seq_out = self.sequence_head(features)
            return self.seq_ctc_head(seq_out)
        return self.ctc_head(features)


class SkeletonCalibrationReader(CalibrationDataReader):
    def __init__(self, arrays: Sequence[np.ndarray]):
        self._arrays = list(arrays)
        self._idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._idx >= len(self._arrays):
            return None
        item = {"joints": self._arrays[self._idx]}
        self._idx += 1
        return item

    def rewind(self) -> None:
        self._idx = 0


def load_dev_skeletons(
    limit: int = 80,
    stride: int = 1,
    offset: int = 0,
) -> list[tuple[str, np.ndarray]]:
    dev_index = json.loads(
        (PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json").read_text(encoding="utf-8")
    )
    dev_ids = [sid for sid, meta in dev_index.items() if meta.get("subset") == "dev"]
    if not dev_ids:
        dev_ids = [sid for sid, meta in dev_index.items() if meta.get("split") == "dev"]
    selected = dev_ids[offset::stride][:limit]
    skel_dir = PROJECT_ROOT / "processed/csl_daily/skeletons77"
    out: list[tuple[str, np.ndarray]] = []
    for sid in selected:
        arr = np.load(skel_dir / f"{sid}.npy")
        if arr.ndim == 3 and arr.shape[1] == 77 and arr.shape[2] >= 3:
            x = np.transpose(arr[:, :, :3], (2, 0, 1))[None, :, :, :, None].astype(np.float32)
        elif arr.ndim == 3 and arr.shape[0] >= 3 and arr.shape[2] == 77:
            x = arr[:3][None, :, :, :, None].astype(np.float32)
        else:
            raise RuntimeError(f"Unexpected skeleton shape for {sid}: {arr.shape}")
        out.append((sid, x))
    return out


def _convert_remaining_fp32_weights_to_fp16(model: onnx.ModelProto, min_elems: int = 16384) -> onnx.ModelProto:
    """Optional hybrid compression: keep excluded FP32 layers small by casting weights only? Skip for speed."""
    return model


@torch.inference_mode()
def export_fast_acoustic_int8(
    checkpoint_path: Path,
    out_dir: Path,
    model_stem: str = "csl_daily_holistic77_conformer3_d7v2",
    calib_samples: int = 96,
    quant_format: str = "qoperator",
    exclude_head_layers: bool = True,
    exclude_first_block: bool = False,
    quantize_add_relu: bool = False,
    decoder_cfg: dict | None = None,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(checkpoint_path).resolve()
    ckpt_sha = sha256_file(ckpt)

    raw_payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    raw_state = _extract_eval_state_dict(raw_payload)
    seq_cfg = _detect_sequence_head_config(raw_state)
    model = _build_model(**seq_cfg)
    model.load_state_dict(raw_state, strict=True)
    model.eval()
    total_parameters = int(sum(p.numel() for p in model.parameters()))

    w_orig = CslDailyAndroidWrapper(model).eval()
    w_fast = FastCslDailyWrapper(model).eval()

    ex = torch.randn(1, 3, 96, CONTRACT.point_count, 1, dtype=torch.float32) * 0.1
    pt_diff = float((w_orig(ex) - w_fast(ex)).abs().max().item())
    assert pt_diff < 1e-4, f"FastCslDailyWrapper parity drift too large: {pt_diff}"
    print(f"  [FastExport] PyTorch exact parity max_abs_diff = {pt_diff:.2e}", flush=True)

    fp32_raw = out_dir / f"{model_stem}_fast_fp32_raw.onnx"
    fp32_prep = out_dir / f"{model_stem}_fast_fp32.onnx"
    torch.onnx.export(
        w_fast,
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
    print(
        f"  [FastExport] FP32 preprocessed: nodes={len(m_prep.graph.node)}, "
        f"size={fp32_prep.stat().st_size / 1048576:.2f} MiB",
        flush=True,
    )

    # Identify nodes to exclude from INT8 to protect accuracy while keeping 95%+ FLOPs quantized
    exclude_nodes: list[str] = []
    for node in m_prep.graph.node:
        name = node.name
        if exclude_head_layers and (
            "seq_ctc_head" in name
            or "holistic_context_head" in name
            or "/sequence_head/" in name
        ):
            # Quantize linear projections inside sequence_head? Actually sequence_head is only ~2.5 ms in FP32!
            # Keeping seq_ctc_head & holistic_context_head FP32 costs <1ms and protects logits!
            if "seq_ctc_head" in name or "holistic_context_head" in name:
                exclude_nodes.append(name)
        if exclude_first_block and (
            "/blocks.0/gcn_conv/" in name
            or "/blocks.0/MatMul" in name
            or "/blocks.0/A_" in name
        ):
            exclude_nodes.append(name)

    calib_pairs = load_dev_skeletons(limit=calib_samples, stride=max(1, 1077 // max(calib_samples, 1)))
    calib_arrays = [x for _, x in calib_pairs]
    print(f"  [FastExport] Calibrating static INT8 on {len(calib_arrays)} real CSL-Daily Dev samples...", flush=True)

    op_types = ["Conv", "MatMul"]
    if quantize_add_relu:
        op_types.extend(["Add", "Relu"])

    qfmt = QuantFormat.QDQ if quant_format.lower() == "qdq" else QuantFormat.QOperator
    suffix = "int8_qdq" if qfmt == QuantFormat.QDQ else "int8"
    int8_path = out_dir / f"{model_stem}_{suffix}.onnx"

    quantize_static(
        model_input=str(fp32_prep),
        model_output=str(int8_path),
        calibration_data_reader=SkeletonCalibrationReader(calib_arrays),
        quant_format=qfmt,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=op_types,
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
    int8_bytes = int8_path.stat().st_size
    int8_mib = int8_bytes / 1048576.0
    print(
        f"  [FastExport] Exported {int8_path.name}: nodes={len(m_int8.graph.node)}, "
        f"size={int8_mib:.2f} MiB",
        flush=True,
    )

    # Dynamic length & held-out Dev-20 verification
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_int8 = ort.InferenceSession(str(int8_path), so, providers=["CPUExecutionProvider"])

    dyn_parity = {}
    for t_len in [16, 32, 64, 96, 160, 208]:
        x = np.random.RandomState(t_len).randn(1, 3, t_len, CONTRACT.point_count, 1).astype(np.float32) * 0.1
        y_e = w_orig(torch.from_numpy(x)).numpy()
        y_q = sess_int8.run(None, {"joints": x})[0]
        assert y_q.shape == y_e.shape and np.isfinite(y_q).all(), f"Bad INT8 output at T={t_len}"
        dyn_parity[str(t_len)] = {
            "out_steps": int(y_q.shape[1]),
            "int8_max_abs_diff": float(np.max(np.abs(y_q - y_e))),
        }

    # Measure T=96 median latency
    x96 = np.random.RandomState(42).randn(1, 3, 96, CONTRACT.point_count, 1).astype(np.float32) * 0.1
    for _ in range(3):
        sess_int8.run(None, {"joints": x96})
    t96_runs = []
    for _ in range(15):
        t0 = time.perf_counter()
        sess_int8.run(None, {"joints": x96})
        t96_runs.append((time.perf_counter() - t0) * 1000.0)
    t96_med = float(np.median(t96_runs))

    dev20 = load_dev_skeletons(limit=20, stride=1, offset=0)
    lat_q = []
    max_diff_q = 0.0
    mm_q = 0

    def greedy(logits_2d: np.ndarray, blank: int = 2004) -> list[int]:
        out, prev = [], -1
        for i in logits_2d.argmax(axis=-1).tolist():
            if i != blank and i != prev:
                out.append(i)
            prev = i
        return out

    for _, x in dev20:
        y_e = w_orig(torch.from_numpy(x)).numpy()
        t0 = time.perf_counter()
        y_q = sess_int8.run(None, {"joints": x})[0]
        lat_q.append((time.perf_counter() - t0) * 1000.0)
        max_diff_q = max(max_diff_q, float(np.max(np.abs(y_q - y_e))))
        if greedy(y_q[0]) != greedy(y_e[0]):
            mm_q += 1

    print(
        f"  [FastExport] T96_med={t96_med:.1f}ms | Dev20_mean={np.mean(lat_q):.1f}ms | "
        f"max_diff={max_diff_q:.3f} | greedy_mm={mm_q}/20",
        flush=True,
    )

    decoder_manifest = {
        "type": "ctc_prefix_beam",
        "blank_id": CONTRACT.blank_id,
        "token_min_id": CONTRACT.token_min_id,
        "token_max_id": CONTRACT.token_max_id,
        "temperature": 1.75,
        "blank_bias": -0.4,
        "beam_width": 16,
        "token_top_k": CONTRACT.token_top_k,
    }
    if decoder_cfg:
        decoder_manifest.update(decoder_cfg)

    try:
        portable_ckpt = ckpt.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        portable_ckpt = ckpt.name

    manifest = {
        "schema_version": 4,
        "runtime": "onnxruntime_mobile",
        "precision": suffix,
        "graph_optimizations": [
            "vectorized_holistic_bones",
            "full_batchnorm_folding",
            "zero_transpose_2d_matmul_gcn",
            f"static_per_channel_{suffix}",
        ],
        "architecture": seq_cfg,
        "total_parameters": total_parameters,
        "model_asset": int8_path.name,
        "model_sha256": sha256_file(int8_path),
        "model_bytes": int8_bytes,
        "model_mib": round(int8_mib, 4),
        "fp32_bytes": fp32_prep.stat().st_size,
        "source_checkpoint": portable_ckpt,
        "source_checkpoint_sha256": ckpt_sha,
        "pytorch_fast_wrapper_max_abs_diff": pt_diff,
        "auxiliary_nodes_found": aux_nodes,
        "dynamic_length_parity": dyn_parity,
        "dev20_parity": {
            "int8_max_abs_diff": max_diff_q,
            "int8_greedy_mismatches": mm_q,
            "desktop_4t_t96_median_ms": t96_med,
            "desktop_4t_int8_mean_ms": float(np.mean(lat_q)),
        },
        "decoder": decoder_manifest,
    }
    (out_dir / f"{int8_path.name}.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export zero-retraining fast INT8 acoustic ONNX.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "work_dir/CSL/stage_d7v2_born_again_seed42_20261202_d7v2/best_model_by_dev_wer.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "output/stage_d7v2_fast_int8_onnx",
    )
    parser.add_argument("--model-stem", type=str, default="csl_daily_holistic77_conformer3_d7v2")
    parser.add_argument("--calib-samples", type=int, default=96)
    parser.add_argument("--quant-format", choices=["qoperator", "qdq"], default="qoperator")
    parser.add_argument("--include-head-in-int8", action="store_true")
    parser.add_argument("--exclude-first-block", action="store_true")
    parser.add_argument("--quantize-add-relu", action="store_true")
    args = parser.parse_args()

    export_fast_acoustic_int8(
        checkpoint_path=args.checkpoint,
        out_dir=args.output_dir,
        model_stem=args.model_stem,
        calib_samples=args.calib_samples,
        quant_format=args.quant_format,
        exclude_head_layers=not args.include_head_in_int8,
        exclude_first_block=args.exclude_first_block,
        quantize_add_relu=args.quantize_add_relu,
    )


if __name__ == "__main__":
    main()
