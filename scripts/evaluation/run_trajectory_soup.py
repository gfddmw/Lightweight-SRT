#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate same-trajectory late Checkpoint Soup + Clean-Train BN recalibration.

Protocol & guardrails:
- Strictly enforces single-trajectory lineage via ``verify_same_trajectory``.
- Evaluates ``best_model_by_dev_wer.pt`` (anchor) and 4 trajectory soup recipes
  (``top2_uniform``, ``top3_uniform``, ``top5_uniform``, ``top5_rank_weighted``)
  across two BatchNorm buffer regimes:
    1. ``ema_bn``: FP64 trajectory-blended EMA parameters + co-adapted EMA BN
       running statistics (preserves cross-signer variance and LayerNorm scale).
    2. ``b1_recal``: FP64 trajectory-blended EMA parameters + Clean-Train
       ``recalibrate_batchnorm_stats`` on unaugmented ``train`` clips at
       ``batch_size=1`` (plus a refined 4096/full pass on the top ``b1_recal``
       recipe).
- Evaluates all models on ``dev`` (1,077 sentences) under:
    1. Fixed anchor calibration ``(T=1.8, blank_bias=-0.30, beam=10, top_k=12)``
    2. Strict Nested 2-Fold Dev OOF over ``T in (1.7, 1.8, 1.9)`` and
       ``blank_bias in (-0.35, -0.30, -0.25, -0.20)`` (``fold0`` even, ``fold1`` odd)
  with paired bootstrap 95% confidence intervals (``seed=42``).
- NEVER accesses ``subset='test'``.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Sequence

import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluation.evaluate_cslt_generalization_gap import (
    file_sha256,
    paired_bootstrap_wer_diff,
)
from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.common.teacher_cache import atomic_write_json
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.four_part_stgcn import FourPartMultiStreamSTGCN
from src.student_model.architecture.holistic_early_fusion import HolisticEarlyFusionEncoder
from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.bn_recalibration import (
    parameter_state_sha256,
    recalibrate_batchnorm_stats,
)
from src.student_model.evaluate_cslt import (
    calibrate_ctc_logits,
    prepare_evaluation_input,
    resolve_checkpoint_path,
    resolve_encoder_arch,
    resolve_holistic_context_head_config,
    resolve_holistic_parts_mode,
    resolve_sequence_head_config,
    resolve_skeleton_config,
    resolve_temporal_adapter_config,
    set_holistic77_part_mode,
    set_holistic77_residual_scale,
)
from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_decode
from src.student_model.evaluation.error_analysis import (
    compare_predictions,
    sentence_errors,
    summarize_errors,
)
from src.student_model.tools.trajectory_soup import (
    blend_trajectory_state_dicts,
    discover_top_trajectory_epochs,
    extract_eval_state_dict,
    verify_same_trajectory,
)

FIXED_ANCHOR_TEMP = 1.8
FIXED_ANCHOR_BLANK_BIAS = -0.30
OOF_TEMPERATURES: tuple[float, ...] = (1.7, 1.8, 1.9)
OOF_BLANK_BIASES: tuple[float, ...] = (-0.35, -0.30, -0.25, -0.20)
BLANK_ID = 2004


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def enforce_laptop_runtime_discipline() -> torch.device:
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.75)
        return torch.device("cuda")
    return torch.device("cpu")


def build_candidate_soup_recipes(top_records: Sequence[dict]) -> list[dict]:
    """Construct standard trajectory soup candidates from ranked top epochs."""
    if len(top_records) < 2:
        raise ValueError(
            f"Need at least 2 ranked epochs to construct trajectory soups, got {len(top_records)}"
        )
    recipes: list[dict] = [
        {
            "name": "top2_uniform",
            "records": list(top_records[:2]),
            "weights": [1.0, 1.0],
        }
    ]
    if len(top_records) >= 3:
        recipes.append(
            {
                "name": "top3_uniform",
                "records": list(top_records[:3]),
                "weights": [1.0, 1.0, 1.0],
            }
        )
    if len(top_records) >= 5:
        recipes.append(
            {
                "name": "top5_uniform",
                "records": list(top_records[:5]),
                "weights": [1.0, 1.0, 1.0, 1.0, 1.0],
            }
        )
        recipes.append(
            {
                "name": "top5_rank_weighted",
                "records": list(top_records[:5]),
                "weights": [5.0, 4.0, 3.0, 2.0, 1.0],
            }
        )
    elif len(top_records) > 2:
        k = len(top_records)
        if k != 3:
            recipes.append(
                {
                    "name": f"top{k}_uniform",
                    "records": list(top_records[:k]),
                    "weights": [1.0] * k,
                }
            )
        recipes.append(
            {
                "name": f"top{k}_rank_weighted",
                "records": list(top_records[:k]),
                "weights": [float(w) for w in range(k, 0, -1)],
            }
        )
    return recipes


def resolve_effective_skeleton_config(
    run_metadata: dict,
    *,
    skeleton_dir_override: str | None = None,
    hand42_dir_override: str | None = None,
) -> dict:
    cfg = resolve_skeleton_config(
        requested_layout="auto",
        requested_dir=skeleton_dir_override,
        requested_hand42_dir=hand42_dir_override,
        run_metadata=run_metadata,
    )
    sk_dir = cfg["skeleton_dir"]
    if sk_dir is not None and not Path(sk_dir).exists():
        candidate = PROJECT_ROOT / sk_dir
        if candidate.exists():
            sk_dir = str(candidate.resolve())
        elif cfg["layout"] == "holistic77" and (PROJECT_ROOT / "processed/csl_daily/skeletons77").exists():
            sk_dir = str((PROJECT_ROOT / "processed/csl_daily/skeletons77").resolve())
    elif sk_dir is None and cfg["layout"] == "holistic77":
        default_h77 = PROJECT_ROOT / "processed/csl_daily/skeletons77"
        if default_h77.exists():
            sk_dir = str(default_h77.resolve())
    cfg["skeleton_dir"] = sk_dir
    return cfg


def build_cslt_model_from_state(
    state_dict: dict[str, torch.Tensor],
    run_metadata: dict,
) -> tuple[CSLTModel, dict]:
    """Instantiate CSLTModel with exact adapter, head, and holistic part scales."""
    skeleton_layout = run_metadata.get("skeleton_layout", "hand42")
    adapter_cfg = resolve_temporal_adapter_config(
        "auto",
        checkpoint_state=state_dict,
        run_metadata=run_metadata,
    )
    seq_cfg = resolve_sequence_head_config(
        "auto",
        checkpoint_state=state_dict,
        run_metadata=run_metadata,
    )
    ctx_cfg = resolve_holistic_context_head_config(
        "auto",
        checkpoint_state=state_dict,
        run_metadata=run_metadata,
    )
    encoder_arch = resolve_encoder_arch(
        checkpoint_state=state_dict,
        run_metadata=run_metadata,
    )
    holistic_parts_mode = resolve_holistic_parts_mode(
        "auto",
        skeleton_layout=skeleton_layout,
        run_metadata=run_metadata,
    )

    if encoder_arch == "holistic_early_fusion":
        encoder = HolisticEarlyFusionEncoder(in_channels=3, out_channels=768)
    elif skeleton_layout == "holistic77":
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

    model = CSLTModel(
        encoder=encoder,
        in_channels=768,
        out_channels=1024,
        num_classes=2005,
        temporal_adapter_type=adapter_cfg["type"],
        temporal_adapter_bottleneck_channels=adapter_cfg["bottleneck_channels"],
        temporal_adapter_dropout=adapter_cfg["dropout"],
        sequence_head=seq_cfg["type"],
        seq_hidden=seq_cfg["hidden"],
        seq_layers=seq_cfg["layers"],
        seq_dropout=seq_cfg["dropout"],
        holistic_context_head=ctx_cfg["type"],
        holistic_context_dropout=ctx_cfg["dropout"],
    )
    model.load_state_dict(state_dict, strict=True)
    set_holistic77_residual_scale(model, 1.0)
    set_holistic77_part_mode(model, holistic_parts_mode)
    arch_info = {
        "skeleton_layout": skeleton_layout,
        "encoder_arch": encoder_arch,
        "holistic_parts": holistic_parts_mode,
        "temporal_adapter": adapter_cfg,
        "sequence_head": seq_cfg,
        "holistic_context_head": ctx_cfg,
        "total_parameters": int(sum(p.numel() for p in model.parameters())),
    }
    return model, arch_info


@torch.no_grad()
def cache_dev_logits_for_model(
    model: CSLTModel,
    dev_loader: DataLoader,
    device: torch.device,
    skeleton_layout: str,
) -> list[dict]:
    """Run one FP32 forward pass over Dev and cache valid-length frame logits on CPU."""
    model.eval()
    cached: list[dict] = []
    for batch in dev_loader:
        joints, bones, motion, input_lengths, gloss_ids, gloss_lengths = prepare_evaluation_input(
            batch,
            device,
            skeleton_layout=skeleton_layout,
        )
        output_lengths = (input_lengths - 1) // 4 + 1
        if getattr(model, "supports_output_lengths", False):
            logits = model(
                joints=joints,
                bones=bones,
                motion=motion,
                output_lengths=output_lengths,
            )["ctc_logits"]
        else:
            logits = model(joints=joints, bones=bones, motion=motion)["ctc_logits"]
        logits_cpu = logits.detach().float().cpu()
        for idx in range(logits_cpu.size(0)):
            valid_t = int(output_lengths[idx].item())
            true_len = int(gloss_lengths[idx].item())
            cached.append(
                {
                    "vid": batch["vids"][idx],
                    "logits": logits_cpu[idx, :valid_t].clone(),
                    "ref_ids": gloss_ids[idx, :true_len].tolist(),
                    "input_len": int(input_lengths[idx].item()),
                }
            )
    return cached


def _compact_error_summary(summary: dict) -> dict:
    return {
        k: v
        for k, v in summary.items()
        if k not in ("top_substitutions", "top_deletions", "top_insertions")
    }


def decode_dev_items_at_calibration(
    cached_dev: Sequence[dict],
    id_to_gloss: dict[int, str],
    *,
    temperature: float,
    blank_bias: float,
    beam_width: int = 10,
    token_top_k: int = 12,
    allowed_token_ids: set[int] | None = None,
) -> list[dict]:
    rows: list[dict] = []
    for item in cached_dev:
        cal_logits = calibrate_ctc_logits(
            item["logits"],
            blank_id=BLANK_ID,
            temperature=temperature,
            blank_bias=blank_bias,
        )
        pred_ids = ctc_prefix_beam_decode(
            cal_logits,
            blank_id=BLANK_ID,
            beam_width=beam_width,
            token_top_k=token_top_k,
            allowed_token_ids=allowed_token_ids,
        )
        rows.append(
            sentence_errors(
                item["vid"],
                item["ref_ids"],
                pred_ids,
                id_to_gloss,
                item["input_len"],
            )
        )
    return rows


def evaluate_cached_dev_logits(
    cached_dev: Sequence[dict],
    id_to_gloss: dict[int, str],
    *,
    beam_width: int = 10,
    token_top_k: int = 12,
    allowed_token_ids: set[int] | None = None,
    temperatures: Sequence[float] = OOF_TEMPERATURES,
    blank_biases: Sequence[float] = OOF_BLANK_BIASES,
    fixed_temp: float = FIXED_ANCHOR_TEMP,
    fixed_blank_bias: float = FIXED_ANCHOR_BLANK_BIAS,
) -> dict:
    """Evaluate uncalibrated (1.0, 0.0), fixed (1.8, -0.3), and strict 2-fold Dev OOF."""
    n_dev = len(cached_dev)
    if n_dev < 2:
        raise ValueError(f"Need at least 2 Dev sentences for 2-fold OOF, got {n_dev}")

    fold0 = [i for i in range(n_dev) if i % 2 == 0]
    fold1 = [i for i in range(n_dev) if i % 2 == 1]

    uncal_rows = decode_dev_items_at_calibration(
        cached_dev,
        id_to_gloss,
        temperature=1.0,
        blank_bias=0.0,
        beam_width=beam_width,
        token_top_k=token_top_k,
        allowed_token_ids=allowed_token_ids,
    )
    uncal_summary = summarize_errors(uncal_rows)

    rows_by_cfg: dict[tuple[float, float], list[dict]] = {}
    grid_records: list[dict] = []
    ref_f0 = sum(int(len(cached_dev[i]["ref_ids"])) for i in fold0)
    ref_f1 = sum(int(len(cached_dev[i]["ref_ids"])) for i in fold1)
    ref_all = ref_f0 + ref_f1

    for temp in temperatures:
        for bias in blank_biases:
            key = (round(float(temp), 4), round(float(bias), 4))
            rows = decode_dev_items_at_calibration(
                cached_dev,
                id_to_gloss,
                temperature=float(temp),
                blank_bias=float(bias),
                beam_width=beam_width,
                token_top_k=token_top_k,
                allowed_token_ids=allowed_token_ids,
            )
            rows_by_cfg[key] = rows
            err_f0 = sum(int(rows[i]["errors"]) for i in fold0)
            err_f1 = sum(int(rows[i]["errors"]) for i in fold1)
            err_all = err_f0 + err_f1
            grid_records.append(
                {
                    "temperature": float(temp),
                    "blank_bias": float(bias),
                    "wer": 100.0 * err_all / ref_all,
                    "errors": err_all,
                    "fold0_wer": 100.0 * err_f0 / ref_f0,
                    "fold0_errors": err_f0,
                    "fold1_wer": 100.0 * err_f1 / ref_f1,
                    "fold1_errors": err_f1,
                }
            )

    fixed_key = (round(float(fixed_temp), 4), round(float(fixed_blank_bias), 4))
    if fixed_key in rows_by_cfg:
        fixed_rows = rows_by_cfg[fixed_key]
    else:
        fixed_rows = decode_dev_items_at_calibration(
            cached_dev,
            id_to_gloss,
            temperature=float(fixed_temp),
            blank_bias=float(fixed_blank_bias),
            beam_width=beam_width,
            token_top_k=token_top_k,
            allowed_token_ids=allowed_token_ids,
        )
    fixed_summary = summarize_errors(fixed_rows)

    def _anchor_dist(rec: dict) -> float:
        return abs(rec["temperature"] - float(fixed_temp)) + abs(
            rec["blank_bias"] - float(fixed_blank_bias)
        )

    best_f0 = min(
        grid_records,
        key=lambda r: (r["fold0_errors"], _anchor_dist(r), r["temperature"], r["blank_bias"]),
    )
    best_f1 = min(
        grid_records,
        key=lambda r: (r["fold1_errors"], _anchor_dist(r), r["temperature"], r["blank_bias"]),
    )
    key_f0 = (round(best_f0["temperature"], 4), round(best_f0["blank_bias"], 4))
    key_f1 = (round(best_f1["temperature"], 4), round(best_f1["blank_bias"], 4))

    oof_rows: list[dict | None] = [None] * n_dev
    # Fit on fold0 -> predict fold1; fit on fold1 -> predict fold0
    for idx in fold1:
        oof_rows[idx] = rows_by_cfg[key_f0][idx]
    for idx in fold0:
        oof_rows[idx] = rows_by_cfg[key_f1][idx]
    oof_rows_clean = [r for r in oof_rows if r is not None]
    oof_summary = summarize_errors(oof_rows_clean)

    oracle_grid_best = min(
        grid_records,
        key=lambda r: (r["errors"], _anchor_dist(r), r["temperature"], r["blank_bias"]),
    )

    return {
        "uncalibrated_1p0_0p0": _compact_error_summary(uncal_summary),
        "fixed_1p8_m0p3": {
            "temperature": float(fixed_temp),
            "blank_bias": float(fixed_blank_bias),
            "summary": _compact_error_summary(fixed_summary),
        },
        "oof_2fold": {
            "fold0_fit_for_fold1": {
                "temperature": best_f0["temperature"],
                "blank_bias": best_f0["blank_bias"],
                "fit_wer": best_f0["fold0_wer"],
                "fit_errors": best_f0["fold0_errors"],
                "eval_wer_on_fold1": best_f0["fold1_wer"],
                "eval_errors_on_fold1": best_f0["fold1_errors"],
            },
            "fold1_fit_for_fold0": {
                "temperature": best_f1["temperature"],
                "blank_bias": best_f1["blank_bias"],
                "fit_wer": best_f1["fold1_wer"],
                "fit_errors": best_f1["fold1_errors"],
                "eval_wer_on_fold0": best_f1["fold0_wer"],
                "eval_errors_on_fold0": best_f1["fold0_errors"],
            },
            "summary": _compact_error_summary(oof_summary),
        },
        "oracle_12pt_grid_best": oracle_grid_best,
        "calibration_grid_12pt": grid_records,
        "fixed_rows": fixed_rows,
        "oof_rows": oof_rows_clean,
    }


def summarize_paired_vs_anchor(
    anchor_rows: list[dict],
    candidate_rows: list[dict],
    *,
    bootstrap_seed: int = 42,
) -> dict:
    diff = compare_predictions(anchor_rows, candidate_rows)
    boot = paired_bootstrap_wer_diff(anchor_rows, candidate_rows, seed=bootstrap_seed)
    return {
        "delta_errors": int(diff["delta_errors"]),
        "improved_sentences": int(diff["improved_sentences"]),
        "regressed_sentences": int(diff["regressed_sentences"]),
        "unchanged_error_sentences": int(diff["unchanged_error_sentences"]),
        "incorrect_to_correct_count": len(diff["incorrect_to_correct"]),
        "correct_to_incorrect_count": len(diff["correct_to_incorrect"]),
        "bootstrap": boot,
    }


def load_lightweight_epoch_record(record: dict) -> dict:
    """Load epoch checkpoint on CPU, retain lineage metadata + EMA state_dict, drop optimizer."""
    ckpt_path: Path = record["ckpt_path"]
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict checkpoint at {ckpt_path}")
    eval_sd = extract_eval_state_dict(raw)
    meta = raw.get("run_metadata")
    eval_cfg = raw.get("evaluation_config")
    del raw
    gc.collect()
    return {
        "epoch": int(record["epoch"]),
        "dev_wer": float(record["dev_wer"]),
        "ckpt_path": ckpt_path,
        "ckpt_sha256": file_sha256(ckpt_path),
        "run_metadata": meta,
        "evaluation_config": eval_cfg,
        "eval_state_dict": eval_sd,
    }


def build_bn_recal_loader(
    train_dataset: CSLTDataset,
    shuffled_indices: Sequence[int],
    num_samples: int,
) -> DataLoader:
    effective_n = min(int(num_samples), len(shuffled_indices))
    subset = Subset(train_dataset, list(shuffled_indices[:effective_n]))
    return DataLoader(
        subset,
        batch_size=1,
        shuffle=False,
        collate_fn=cslt_collate_fn,
        num_workers=0,
    )


def build_and_save_soup_candidate(
    *,
    name: str,
    bn_regime: str,
    loaded_epochs: Sequence[dict],
    weights: Sequence[float],
    anchor_meta_stub: dict,
    bn_loader: DataLoader | None,
    device: torch.device,
    out_ckpt_path: Path,
) -> tuple[CSLTModel, dict]:
    """Verify lineage, blend EMA weights in FP64, apply BN regime, and save .pt."""
    if bn_regime not in ("ema_bn_blended", "b1_train_bn_recal"):
        raise ValueError(f"Unsupported bn_regime: {bn_regime}")

    verify_same_trajectory([{"run_metadata": ep["run_metadata"]} for ep in loaded_epochs])
    verify_same_trajectory(
        [anchor_meta_stub, *({"run_metadata": ep["run_metadata"]} for ep in loaded_epochs)]
    )

    total_w = float(sum(weights))
    norm_weights = [float(w) / total_w for w in weights]
    blended_sd = blend_trajectory_state_dicts(
        [ep["eval_state_dict"] for ep in loaded_epochs],
        weights=norm_weights,
    )

    ref_meta = copy.deepcopy(loaded_epochs[0]["run_metadata"])
    ref_eval_cfg = copy.deepcopy(loaded_epochs[0].get("evaluation_config") or {})
    model, arch_info = build_cslt_model_from_state(blended_sd, ref_meta)
    model.to(device).eval()

    if bn_regime == "b1_train_bn_recal":
        if bn_loader is None:
            raise ValueError("bn_loader is required when bn_regime='b1_train_bn_recal'")
        t_bn = time.perf_counter()
        bn_report = recalibrate_batchnorm_stats(
            model,
            bn_loader,
            device,
            skeleton_layout=arch_info["skeleton_layout"],
        )
        bn_report["elapsed_sec"] = round(time.perf_counter() - t_bn, 3)
    else:
        bn_report = {
            "mode": "ema_bn_blended_fp64",
            "num_samples": 0,
            "param_sha256": parameter_state_sha256(model),
            "elapsed_sec": 0.0,
        }

    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    recal_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    soup_payload = {
        "epoch": max(ep["epoch"] for ep in loaded_epochs),
        "model_state_dict": recal_state_cpu,
        "run_metadata": ref_meta,
        "evaluation_config": ref_eval_cfg,
        "soup_recipe": {
            "name": name,
            "bn_regime": bn_regime,
            "epochs": [ep["epoch"] for ep in loaded_epochs],
            "epoch_dev_wers": [ep["dev_wer"] for ep in loaded_epochs],
            "raw_weights": [float(w) for w in weights],
            "normalized_weights": norm_weights,
            "source_checkpoints": [str(ep["ckpt_path"]) for ep in loaded_epochs],
            "source_checkpoint_sha256": [ep["ckpt_sha256"] for ep in loaded_epochs],
            "bn_recalibration": bn_report,
        },
    }
    tmp_ckpt = out_ckpt_path.with_suffix(".tmp.pt")
    torch.save(soup_payload, tmp_ckpt)
    tmp_ckpt.replace(out_ckpt_path)

    recipe_meta = {
        "name": name,
        "bn_regime": bn_regime,
        "checkpoint_path": str(out_ckpt_path),
        "checkpoint_sha256": file_sha256(out_ckpt_path),
        "epochs": [ep["epoch"] for ep in loaded_epochs],
        "epoch_dev_wers": [ep["dev_wer"] for ep in loaded_epochs],
        "normalized_weights": norm_weights,
        "bn_recalibration": bn_report,
    }
    return model, recipe_meta


def evaluate_soup_candidate_entry(
    *,
    recipe_name: str,
    bn_regime: str,
    loaded_epochs: Sequence[dict],
    weights: Sequence[float],
    anchor_meta_stub: dict,
    bn_loader: DataLoader | None,
    dev_loader: DataLoader,
    device: torch.device,
    out_ckpt_path: Path,
    id_to_gloss: dict[int, str],
    allowed_token_ids: set[int],
    beam_width: int,
    token_top_k: int,
    anchor_eval: dict,
) -> dict:
    t_cand = time.perf_counter()
    soup_model, recipe_meta = build_and_save_soup_candidate(
        name=recipe_name,
        bn_regime=bn_regime,
        loaded_epochs=loaded_epochs,
        weights=weights,
        anchor_meta_stub=anchor_meta_stub,
        bn_loader=bn_loader,
        device=device,
        out_ckpt_path=out_ckpt_path,
    )
    skeleton_layout = loaded_epochs[0]["run_metadata"].get("skeleton_layout", "hand42")
    cand_logits = cache_dev_logits_for_model(
        soup_model,
        dev_loader,
        device,
        skeleton_layout=skeleton_layout,
    )
    del soup_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cand_eval = evaluate_cached_dev_logits(
        cand_logits,
        id_to_gloss,
        beam_width=beam_width,
        token_top_k=token_top_k,
        allowed_token_ids=allowed_token_ids,
    )
    del cand_logits

    paired_fixed = summarize_paired_vs_anchor(
        anchor_eval["fixed_rows"],
        cand_eval["fixed_rows"],
        bootstrap_seed=42,
    )
    paired_oof = summarize_paired_vs_anchor(
        anchor_eval["oof_rows"],
        cand_eval["oof_rows"],
        bootstrap_seed=42,
    )
    entry = {
        **recipe_meta,
        "uncalibrated_1p0_0p0": cand_eval["uncalibrated_1p0_0p0"],
        "fixed_1p8_m0p3": cand_eval["fixed_1p8_m0p3"],
        "oof_2fold": cand_eval["oof_2fold"],
        "oracle_12pt_grid_best": cand_eval["oracle_12pt_grid_best"],
        "calibration_grid_12pt": cand_eval["calibration_grid_12pt"],
        "paired_fixed_vs_anchor": paired_fixed,
        "paired_oof_vs_anchor": paired_oof,
        "elapsed_sec": round(time.perf_counter() - t_cand, 3),
        "_fixed_rows": cand_eval["fixed_rows"],
        "_oof_rows": cand_eval["oof_rows"],
        "_raw_weights": list(weights),
    }
    print(
        f"[Soup {recipe_name:18s} | {bn_regime:17s}] epochs={recipe_meta['epochs']} | "
        f"uncal={entry['uncalibrated_1p0_0p0']['wer']:.4f}% | "
        f"fixed(1.8,-0.3)={entry['fixed_1p8_m0p3']['summary']['wer']:.4f}% "
        f"(Δ={paired_fixed['bootstrap']['observed_diff_pp']:+.4f}pp, "
        f"95%CI=[{paired_fixed['bootstrap']['ci95_low_pp']:+.4f}, {paired_fixed['bootstrap']['ci95_high_pp']:+.4f}]) | "
        f"2fold_OOF={entry['oof_2fold']['summary']['wer']:.4f}% "
        f"(Δ={paired_oof['bootstrap']['observed_diff_pp']:+.4f}pp, "
        f"95%CI=[{paired_oof['bootstrap']['ci95_low_pp']:+.4f}, {paired_oof['bootstrap']['ci95_high_pp']:+.4f}], "
        f"P_imp={paired_oof['bootstrap']['prob_improved']:.3f}) "
        f"[{entry['elapsed_sec']:.1f}s]",
        flush=True,
    )
    return entry


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="Training work_dir containing best_model_by_dev_wer.pt and epoch_<N>_loss_*.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for recalibrated soup checkpoints and soup_summary.json",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-epoch", type=int, default=8)
    parser.add_argument(
        "--bn-mode",
        choices=("both", "ema_bn", "b1_recal"),
        default="both",
        help="Evaluate EMA-blended BN stats, batch=1 Clean-Train BN recalibration, or both (default: both)",
    )
    parser.add_argument(
        "--bn-recal-samples",
        type=int,
        default=2048,
        help="Number of deterministic seed=42 unaugmented Train clips at batch_size=1 for candidate screening",
    )
    parser.add_argument(
        "--winner-bn-recal-samples",
        type=int,
        default=4096,
        help="Larger Clean-Train BN recalibration sample count run on the top b1_recal soup (0 disables extra pass)",
    )
    parser.add_argument(
        "--full-bn-recal",
        action="store_true",
        help="Recalibrate BN over all 18,401 unaugmented Train clips at batch_size=1",
    )
    parser.add_argument("--bn-seed", type=int, default=42)
    parser.add_argument(
        "--global-index-path",
        type=Path,
        default=Path("data/csl_daily/vocabularies/global_index.json"),
    )
    parser.add_argument(
        "--gloss-vocab-path",
        type=Path,
        default=Path("data/csl_daily/vocabularies/gloss_vocab.json"),
    )
    parser.add_argument("--skeleton-dir", type=str, default=None)
    parser.add_argument("--hand42-skeleton-dir", type=str, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--token-top-k", type=int, default=12)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    t_start = time.perf_counter()
    args = parse_args(argv)
    device = enforce_laptop_runtime_discipline()

    work_dir = args.work_dir.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir == work_dir:
        raise ValueError("--output-dir must be distinct from --work-dir")
    output_dir.mkdir(parents=True, exist_ok=True)

    global_index_path = (
        args.global_index_path
        if args.global_index_path.is_absolute()
        else (PROJECT_ROOT / args.global_index_path)
    ).resolve()
    vocab_path = (
        args.gloss_vocab_path
        if args.gloss_vocab_path.is_absolute()
        else (PROJECT_ROOT / args.gloss_vocab_path)
    ).resolve()

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))["vocab"]
    id_to_gloss = {int(v): k for k, v in vocab.items()}
    allowed_token_ids = {tid for tid in id_to_gloss if tid >= 4}

    anchor_path = resolve_checkpoint_path(work_dir)
    if not anchor_path.is_file():
        raise FileNotFoundError(f"Anchor checkpoint not found: {anchor_path}")
    print(f"[TrajectorySoup] Device={device} | Anchor={anchor_path.name}", flush=True)

    anchor_raw = torch.load(anchor_path, map_location="cpu", weights_only=False)
    run_metadata = anchor_raw.get("run_metadata") if isinstance(anchor_raw, dict) else None
    if not isinstance(run_metadata, dict) or not run_metadata:
        meta_file = work_dir / "run_metadata.json"
        if meta_file.is_file():
            run_metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    if not isinstance(run_metadata, dict) or not run_metadata:
        raise ValueError(f"Could not load run_metadata from {anchor_path} or {work_dir / 'run_metadata.json'}")
    anchor_meta_stub = {"run_metadata": run_metadata}
    anchor_sd = extract_eval_state_dict(anchor_raw)
    anchor_epoch = anchor_raw.get("epoch") if isinstance(anchor_raw, dict) else None
    del anchor_raw

    top_records = discover_top_trajectory_epochs(
        work_dir,
        top_k=args.top_k,
        min_epoch=args.min_epoch,
    )
    print(
        "[TrajectorySoup] Top trajectory epochs: "
        + ", ".join(f"ep{r['epoch']} ({r['dev_wer']:.4f}%)" for r in top_records),
        flush=True,
    )

    skeleton_cfg = resolve_effective_skeleton_config(
        run_metadata,
        skeleton_dir_override=args.skeleton_dir,
        hand42_dir_override=args.hand42_skeleton_dir,
    )

    # Strictly load ONLY train (unaugmented, for BN recalibration) and dev (1,077 sentences)
    train_dataset = CSLTDataset(
        global_index_path=str(global_index_path),
        subset="train",
        in_channels=3,
        skeleton_dir=skeleton_cfg["skeleton_dir"],
        hand42_skeleton_dir=skeleton_cfg["hand42_skeleton_dir"],
        expected_num_points=skeleton_cfg["expected_num_points"],
        load_teacher=False,
        transform=None,
        cache_limit=0,
        num_prefetch_threads=1,
    )
    dev_dataset = CSLTDataset(
        global_index_path=str(global_index_path),
        subset="dev",
        in_channels=3,
        skeleton_dir=skeleton_cfg["skeleton_dir"],
        hand42_skeleton_dir=skeleton_cfg["hand42_skeleton_dir"],
        expected_num_points=skeleton_cfg["expected_num_points"],
        load_teacher=False,
        transform=None,
        cache_limit=0,
        num_prefetch_threads=1,
    )
    assert train_dataset.subset == "train" and dev_dataset.subset == "dev"
    print(
        f"[TrajectorySoup] Loaded unaugmented Train ({len(train_dataset)}) "
        f"& Dev ({len(dev_dataset)}) | layout={skeleton_cfg['layout']}",
        flush=True,
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=cslt_collate_fn,
        num_workers=0,
    )

    rng = random.Random(args.bn_seed)
    shuffled_train_indices = list(range(len(train_dataset)))
    rng.shuffle(shuffled_train_indices)

    screen_bn_samples = (
        len(train_dataset)
        if args.full_bn_recal
        else min(int(args.bn_recal_samples), len(train_dataset))
    )
    screen_bn_loader = build_bn_recal_loader(
        train_dataset,
        shuffled_train_indices,
        screen_bn_samples,
    )

    # 1. Evaluate Anchor (best_model_by_dev_wer.pt)
    t_anc = time.perf_counter()
    anchor_model, arch_info = build_cslt_model_from_state(anchor_sd, run_metadata)
    del anchor_sd
    anchor_model.to(device).eval()
    anchor_dev_logits = cache_dev_logits_for_model(
        anchor_model,
        dev_loader,
        device,
        skeleton_layout=arch_info["skeleton_layout"],
    )
    del anchor_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    anchor_eval = evaluate_cached_dev_logits(
        anchor_dev_logits,
        id_to_gloss,
        beam_width=args.beam_width,
        token_top_k=args.token_top_k,
        allowed_token_ids=allowed_token_ids,
    )
    del anchor_dev_logits
    print(
        f"[Anchor best_model_by_dev_wer.pt (ep={anchor_epoch})] "
        f"uncal(1.0,0.0)={anchor_eval['uncalibrated_1p0_0p0']['wer']:.4f}% ({anchor_eval['uncalibrated_1p0_0p0']['errors']} err) | "
        f"fixed(1.8,-0.3)={anchor_eval['fixed_1p8_m0p3']['summary']['wer']:.4f}% ({anchor_eval['fixed_1p8_m0p3']['summary']['errors']} err) | "
        f"2fold_OOF={anchor_eval['oof_2fold']['summary']['wer']:.4f}% ({anchor_eval['oof_2fold']['summary']['errors']} err) "
        f"[{time.perf_counter() - t_anc:.1f}s]",
        flush=True,
    )

    # 2. Load top-K epoch EMA weights once into CPU memory (dropping optimizer states)
    loaded_by_epoch: dict[int, dict] = {}
    for rec in top_records:
        loaded_by_epoch[rec["epoch"]] = load_lightweight_epoch_record(rec)

    recipes = build_candidate_soup_recipes(top_records)
    candidates_dir = output_dir / "candidates"
    ema_bn_results: list[dict] = []
    b1_recal_results: list[dict] = []

    if args.bn_mode in ("both", "ema_bn"):
        for recipe in recipes:
            cand_name = recipe["name"]
            cand_epochs = [loaded_by_epoch[r["epoch"]] for r in recipe["records"]]
            cand_ckpt_path = candidates_dir / f"{cand_name}_ema_bn.pt"
            ema_bn_results.append(
                evaluate_soup_candidate_entry(
                    recipe_name=cand_name,
                    bn_regime="ema_bn_blended",
                    loaded_epochs=cand_epochs,
                    weights=recipe["weights"],
                    anchor_meta_stub=anchor_meta_stub,
                    bn_loader=None,
                    dev_loader=dev_loader,
                    device=device,
                    out_ckpt_path=cand_ckpt_path,
                    id_to_gloss=id_to_gloss,
                    allowed_token_ids=allowed_token_ids,
                    beam_width=args.beam_width,
                    token_top_k=args.token_top_k,
                    anchor_eval=anchor_eval,
                )
            )

    b1_winner_refined_pass: dict | None = None
    target_winner_bn = (
        len(train_dataset)
        if args.full_bn_recal
        else min(int(args.winner_bn_recal_samples), len(train_dataset))
    )
    if args.bn_mode in ("both", "b1_recal"):
        for recipe in recipes:
            cand_name = recipe["name"]
            cand_epochs = [loaded_by_epoch[r["epoch"]] for r in recipe["records"]]
            cand_ckpt_path = candidates_dir / f"{cand_name}_b1_bn_recal.pt"
            b1_recal_results.append(
                evaluate_soup_candidate_entry(
                    recipe_name=cand_name,
                    bn_regime="b1_train_bn_recal",
                    loaded_epochs=cand_epochs,
                    weights=recipe["weights"],
                    anchor_meta_stub=anchor_meta_stub,
                    bn_loader=screen_bn_loader,
                    dev_loader=dev_loader,
                    device=device,
                    out_ckpt_path=cand_ckpt_path,
                    id_to_gloss=id_to_gloss,
                    allowed_token_ids=allowed_token_ids,
                    beam_width=args.beam_width,
                    token_top_k=args.token_top_k,
                    anchor_eval=anchor_eval,
                )
            )

        best_b1_screen = min(
            b1_recal_results,
            key=lambda c: (
                c["oof_2fold"]["summary"]["wer"],
                c["fixed_1p8_m0p3"]["summary"]["wer"],
                c["uncalibrated_1p0_0p0"]["wer"],
            ),
        )
        if target_winner_bn > screen_bn_samples:
            win_b1_name = best_b1_screen["name"]
            win_b1_epochs = [loaded_by_epoch[ep] for ep in best_b1_screen["epochs"]]
            refined_ckpt_path = candidates_dir / f"{win_b1_name}_b1_bn_recal_{target_winner_bn}.pt"
            refined_loader = build_bn_recal_loader(
                train_dataset,
                shuffled_train_indices,
                target_winner_bn,
            )
            ref_entry = evaluate_soup_candidate_entry(
                recipe_name=f"{win_b1_name}_bn{target_winner_bn}",
                bn_regime="b1_train_bn_recal",
                loaded_epochs=win_b1_epochs,
                weights=best_b1_screen["_raw_weights"],
                anchor_meta_stub=anchor_meta_stub,
                bn_loader=refined_loader,
                dev_loader=dev_loader,
                device=device,
                out_ckpt_path=refined_ckpt_path,
                id_to_gloss=id_to_gloss,
                allowed_token_ids=allowed_token_ids,
                beam_width=args.beam_width,
                token_top_k=args.token_top_k,
                anchor_eval=anchor_eval,
            )
            b1_adopted = (
                ref_entry["oof_2fold"]["summary"]["wer"],
                ref_entry["fixed_1p8_m0p3"]["summary"]["wer"],
            ) <= (
                best_b1_screen["oof_2fold"]["summary"]["wer"],
                best_b1_screen["fixed_1p8_m0p3"]["summary"]["wer"],
            )
            ref_entry["adopted_over_2048_screen"] = b1_adopted
            b1_winner_refined_pass = ref_entry

    del loaded_by_epoch
    gc.collect()

    all_evaluated = list(ema_bn_results) + list(b1_recal_results)
    if b1_winner_refined_pass is not None:
        all_evaluated.append(b1_winner_refined_pass)

    winning_entry = min(
        all_evaluated,
        key=lambda c: (
            c["oof_2fold"]["summary"]["wer"],
            c["fixed_1p8_m0p3"]["summary"]["wer"],
            c["uncalibrated_1p0_0p0"]["wer"],
        ),
    )

    # Also save best b1_recal checkpoint separately when evaluated
    best_b1_summary: dict | None = None
    if b1_recal_results:
        b1_pool = list(b1_recal_results) + (
            [b1_winner_refined_pass] if b1_winner_refined_pass is not None else []
        )
        best_b1 = min(
            b1_pool,
            key=lambda c: (
                c["oof_2fold"]["summary"]["wer"],
                c["fixed_1p8_m0p3"]["summary"]["wer"],
                c["uncalibrated_1p0_0p0"]["wer"],
            ),
        )
        best_b1_ckpt = output_dir / "best_b1_bn_recal_soup.pt"
        tmp_b1 = best_b1_ckpt.with_suffix(".tmp.pt")
        shutil.copy2(Path(best_b1["checkpoint_path"]), tmp_b1)
        tmp_b1.replace(best_b1_ckpt)
        best_b1_summary = {
            "selected_recipe": best_b1["name"],
            "checkpoint": str(best_b1_ckpt),
            "checkpoint_sha256": file_sha256(best_b1_ckpt),
            "metrics": {k: v for k, v in best_b1.items() if not k.startswith("_")},
        }

    # Export overall winning soup checkpoint and Dev prediction JSONs
    final_soup_ckpt = output_dir / "best_trajectory_soup_bn_recal.pt"
    tmp_final = final_soup_ckpt.with_suffix(".tmp.pt")
    shutil.copy2(Path(winning_entry["checkpoint_path"]), tmp_final)
    tmp_final.replace(final_soup_ckpt)
    final_soup_sha256 = file_sha256(final_soup_ckpt)

    atomic_write_json(output_dir / "dev_predictions_anchor_fixed_1p8_m0p3.json", anchor_eval["fixed_rows"])
    atomic_write_json(output_dir / "dev_predictions_anchor_oof.json", anchor_eval["oof_rows"])
    atomic_write_json(
        output_dir / "dev_predictions_best_soup_fixed_1p8_m0p3.json",
        winning_entry["_fixed_rows"],
    )
    atomic_write_json(
        output_dir / "dev_predictions_best_soup_oof.json",
        winning_entry["_oof_rows"],
    )

    def _strip_internal(rows: Sequence[dict]) -> list[dict]:
        return [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]

    adopted_over_anchor = (
        winning_entry["oof_2fold"]["summary"]["wer"]
        < anchor_eval["oof_2fold"]["summary"]["wer"]
    )

    summary_payload = {
        "schema_version": 2,
        "created_at_utc": utc_now(),
        "work_dir": str(work_dir),
        "output_dir": str(output_dir),
        "device": str(device),
        "test_split_accessed": False,
        "architecture": arch_info,
        "protocol": {
            "top_k": int(args.top_k),
            "min_epoch": int(args.min_epoch),
            "bn_mode": args.bn_mode,
            "bn_recal_seed": int(args.bn_seed),
            "screening_bn_recal_samples": int(screen_bn_samples),
            "winner_bn_recal_samples": int(target_winner_bn),
            "full_bn_recal": bool(args.full_bn_recal),
            "dev_sentences": len(dev_dataset),
            "beam_width": int(args.beam_width),
            "token_top_k": int(args.token_top_k),
            "fixed_calibration": {
                "temperature": FIXED_ANCHOR_TEMP,
                "blank_bias": FIXED_ANCHOR_BLANK_BIAS,
            },
            "oof_grid": {
                "folds": 2,
                "fold_assignment": "fold0=even_indices, fold1=odd_indices",
                "temperatures": list(OOF_TEMPERATURES),
                "blank_biases": list(OOF_BLANK_BIASES),
            },
            "bootstrap_seed": 42,
        },
        "discovered_top_epochs": [
            {
                "epoch": r["epoch"],
                "dev_wer": r["dev_wer"],
                "ckpt_path": str(r["ckpt_path"]),
            }
            for r in top_records
        ],
        "anchor": {
            "checkpoint": str(anchor_path),
            "checkpoint_sha256": file_sha256(anchor_path),
            "epoch": anchor_epoch,
            "uncalibrated_1p0_0p0": anchor_eval["uncalibrated_1p0_0p0"],
            "fixed_1p8_m0p3": anchor_eval["fixed_1p8_m0p3"],
            "oof_2fold": anchor_eval["oof_2fold"],
            "oracle_12pt_grid_best": anchor_eval["oracle_12pt_grid_best"],
            "calibration_grid_12pt": anchor_eval["calibration_grid_12pt"],
        },
        "ema_bn_candidates": _strip_internal(ema_bn_results),
        "b1_bn_recal_candidates": _strip_internal(b1_recal_results),
        "b1_winner_refined_bn_pass": (
            {k: v for k, v in b1_winner_refined_pass.items() if not k.startswith("_")}
            if b1_winner_refined_pass is not None
            else None
        ),
        "best_b1_bn_recal_soup": best_b1_summary,
        "winning_soup": {
            "selected_recipe": winning_entry["name"],
            "selected_bn_regime": winning_entry["bn_regime"],
            "adopted_over_anchor": adopted_over_anchor,
            "best_checkpoint": str(final_soup_ckpt),
            "best_checkpoint_sha256": final_soup_sha256,
            "metrics": {k: v for k, v in winning_entry.items() if not k.startswith("_")},
        },
        "total_elapsed_sec": round(time.perf_counter() - t_start, 3),
    }
    atomic_write_json(output_dir / "soup_summary.json", summary_payload)
    print(
        f"[TrajectorySoup] Saved winning soup ({winning_entry['name']} / {winning_entry['bn_regime']}, "
        f"adopted_over_anchor={adopted_over_anchor}) -> {final_soup_ckpt} "
        f"| total={summary_payload['total_elapsed_sec']:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
