#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage D7 Single-Shot Frozen CSL-Daily Blind Test-1176 Evaluation (Strictly Fail-Closed).

Guardrails:
1. Requires explicit ``--confirm-single-blind-test`` flag.
2. Requires a completed ``--oof-summary <nested_oof_summary.json>`` containing frozen
   ``frozen_acoustic_config`` and ``frozen_pocket_lm_config`` (zero Test tuning!).
3. Refuses to execute if ``--output-dir`` already exists (prevents repeated blind Test runs).
4. Evaluates strictly two systems on ``subset="test"`` (1,176 sentences / 9,002 tokens):
   - ``d7_conformer_v2_single_acoustic`` (single recognizer + optional FP16 ONNX parity check)
   - ``d7_conformer_v2_single_plus_pocket_lm_mbr`` (using actual exported ``gloss_lm_fp16.onnx``)
5. Runs 20,000-sample paired sentence-level bootstrap (``seed=42``) against Stage D5 Anchor
   (``output/stage_e_final_delivery_20261128/test_predictions_d5_conformer3_single_beam10.json``).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time
from typing import Sequence

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.teacher_cache import atomic_write_json

GLOBAL_INDEX = PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json"
VOCAB_PATH = PROJECT_ROOT / "data/csl_daily/vocabularies/gloss_vocab.json"
SKELETONS77_DIR = PROJECT_ROOT / "processed/csl_daily/skeletons77"
DEFAULT_LM_ONNX = PROJECT_ROOT / "output/stage_d7_p1_gloss_lm_onnx/gloss_lm_fp16.onnx"
DEFAULT_LM_MANIFEST = PROJECT_ROOT / "output/stage_d7_p1_gloss_lm_onnx/gloss_lm_onnx_manifest.json"
DEFAULT_D5_TEST_ANCHOR = (
    PROJECT_ROOT / "output/stage_e_final_delivery_20261128/test_predictions_d5_conformer3_single_beam10.json"
)
BLANK_ID = 2004

REQUIRED_ACOUSTIC_KEYS = ("temperature", "blank_bias", "beam_width", "token_top_k")
REQUIRED_LM_KEYS = (
    "temperature",
    "blank_bias",
    "beam_width",
    "nbest_size",
    "token_top_k",
    "lm_weight",
    "word_bonus",
    "posterior_scale",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_frozen_test_guards(
    *,
    confirm_single_blind_test: bool,
    oof_summary_path: Path,
    output_dir: Path,
    d7_checkpoint: Path | None,
    lm_onnx: Path,
    lm_manifest: Path,
    d7_onnx_fp16: Path | None = None,
) -> tuple[dict, Path]:
    """Fail-closed validation before any access to ``subset='test'``."""
    if not confirm_single_blind_test:
        raise RuntimeError(
            "Refusing to run blind Test-1176 evaluation without --confirm-single-blind-test."
        )
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to run blind Test-1176 into existing output directory (prevents repeated test tuning): "
            f"{output_dir}"
        )
    if oof_summary_path is None or not oof_summary_path.is_file():
        raise FileNotFoundError(
            f"Completed nested OOF summary file (--oof-summary) not found: {oof_summary_path}"
        )

    oof_data = json.loads(oof_summary_path.read_text(encoding="utf-8"))
    if not isinstance(oof_data, dict):
        raise ValueError(f"Expected JSON object in {oof_summary_path}")

    ac_cfg = oof_data.get("frozen_acoustic_config")
    lm_cfg = oof_data.get("frozen_pocket_lm_config")
    if not isinstance(ac_cfg, dict) or any(k not in ac_cfg for k in REQUIRED_ACOUSTIC_KEYS):
        raise ValueError(
            f"oof_summary missing required frozen_acoustic_config keys {REQUIRED_ACOUSTIC_KEYS}"
        )
    if not isinstance(lm_cfg, dict) or any(k not in lm_cfg for k in REQUIRED_LM_KEYS):
        raise ValueError(
            f"oof_summary missing required frozen_pocket_lm_config keys {REQUIRED_LM_KEYS}"
        )

    resolved_ckpt = d7_checkpoint
    if resolved_ckpt is None:
        raw_ckpt = oof_data.get("winning_checkpoint")
        if not raw_ckpt:
            raise ValueError("Neither --d7-checkpoint nor oof_summary['winning_checkpoint'] was provided")
        resolved_ckpt = Path(raw_ckpt)
    resolved_ckpt = resolved_ckpt.resolve()
    if not resolved_ckpt.is_file():
        raise FileNotFoundError(f"Stage D7 checkpoint not found: {resolved_ckpt}")

    if d7_onnx_fp16 is not None and not d7_onnx_fp16.is_file():
        raise FileNotFoundError(f"Requested --d7-onnx-fp16 not found: {d7_onnx_fp16}")

    if not lm_onnx.is_file():
        raise FileNotFoundError(f"Pocket ONNX Gloss LM model not found: {lm_onnx}")
    if not lm_manifest.is_file():
        raise FileNotFoundError(f"Pocket ONNX Gloss LM manifest not found: {lm_manifest}")

    return oof_data, resolved_ckpt


def _load_joint_only_tensor(skel_dir: Path, sid: str) -> np.ndarray:
    arr = np.load(skel_dir / f"{sid}.npy")
    if arr.ndim == 3 and arr.shape[1] == 77 and arr.shape[2] >= 3:
        return np.transpose(arr[:, :, :3], (2, 0, 1))[None, :, :, :, None].astype(np.float32)
    if arr.ndim == 3 and arr.shape[0] >= 3 and arr.shape[2] == 77:
        return arr[:3][None, :, :, :, None].astype(np.float32)
    raise RuntimeError(f"Unexpected skeleton shape for {sid}: {arr.shape}")


@torch.no_grad()
def _cache_test_logits_for_checkpoint(
    ckpt_path: Path,
    *,
    global_index_path: Path,
    device: torch.device,
    batch_size: int = 8,
    onnx_parity_count: int = 0,
) -> tuple[list[dict], dict, list[tuple[str, np.ndarray, np.ndarray]]]:
    from scripts.deploy.export_for_android import CslDailyAndroidWrapper
    from scripts.evaluation.run_trajectory_soup import (
        build_cslt_model_from_state,
        resolve_effective_skeleton_config,
    )
    from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
    from src.student_model.evaluate_cslt import prepare_evaluation_input
    from src.student_model.tools.trajectory_soup import extract_eval_state_dict

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict checkpoint at {ckpt_path}")
    run_metadata = dict(raw.get("run_metadata") or {})
    if not run_metadata:
        meta_file = ckpt_path.parent / "run_metadata.json"
        if meta_file.is_file():
            run_metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    state_dict = extract_eval_state_dict(raw)
    del raw
    gc.collect()

    sk_cfg = resolve_effective_skeleton_config(run_metadata)
    layout = sk_cfg["layout"]
    resolved_skel_dir = Path(sk_cfg["skeleton_dir"]) if sk_cfg.get("skeleton_dir") else SKELETONS77_DIR
    test_ds = CSLTDataset(
        global_index_path=str(global_index_path),
        subset="test",
        in_channels=3,
        skeleton_dir=str(resolved_skel_dir),
        hand42_skeleton_dir=sk_cfg.get("hand42_skeleton_dir"),
        expected_num_points=sk_cfg["expected_num_points"],
        load_teacher=False,
        cache_limit=0,
        num_prefetch_threads=1,
    )
    loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=cslt_collate_fn,
        num_workers=0,
    )

    model, arch_info = build_cslt_model_from_state(state_dict, run_metadata)
    model.to(device).eval()

    cached: list[dict] = []
    for batch in loader:
        joints, bones, motion, input_lengths, gloss_ids, gloss_lengths = prepare_evaluation_input(
            batch, device, skeleton_layout=layout
        )
        output_lengths = (input_lengths - 1) // 4 + 1
        if getattr(model, "supports_output_lengths", False):
            logits = model(
                joints=joints, bones=bones, motion=motion, output_lengths=output_lengths
            )["ctc_logits"]
        else:
            logits = model(joints=joints, bones=bones, motion=motion)["ctc_logits"]
        logits_cpu = logits.detach().float().cpu()
        for idx in range(logits_cpu.size(0)):
            vt = int(output_lengths[idx].item())
            gl = int(gloss_lengths[idx].item())
            cached.append(
                {
                    "vid": batch["vids"][idx],
                    "logits": logits_cpu[idx, :vt].clone(),
                    "ref_ids": gloss_ids[idx, :gl].tolist(),
                    "input_len": int(input_lengths[idx].item()),
                }
            )

    unpadded_refs: list[tuple[str, np.ndarray, np.ndarray]] = []
    if onnx_parity_count > 0:
        # Match export_onnx_models.py exactly: unpadded batch_size=1 via CslDailyAndroidWrapper on CPU FP32
        model.to("cpu").eval()
        wrapper = CslDailyAndroidWrapper(model).eval()
        for item in cached[:onnx_parity_count]:
            sid = item["vid"]
            x = _load_joint_only_tensor(resolved_skel_dir, sid)
            y_ref = wrapper(torch.from_numpy(x)).detach().float().cpu().numpy()[0]
            unpadded_refs.append((sid, x, y_ref))
        del wrapper

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cached, arch_info, unpadded_refs


def _audit_onnx_fp16_parity_on_test20(
    onnx_fp16_path: Path,
    unpadded_refs: Sequence[tuple[str, np.ndarray, np.ndarray]],
) -> dict:
    """Verify FP16 ONNX recognizer parity against unpadded batch_size=1 FP32 PyTorch references."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_fp16_path), opts, providers=["CPUExecutionProvider"])

    def _greedy_collapse(logits_2d: np.ndarray, blank: int = BLANK_ID) -> list[int]:
        ids = logits_2d.argmax(axis=-1).tolist()
        out, prev = [], -1
        for i in ids:
            if i != blank and i != prev:
                out.append(i)
            prev = i
        return out

    max_abs_diff = 0.0
    greedy_mismatches = 0
    latencies_ms: list[float] = []
    checked = 0
    for sid, x, y_pt in unpadded_refs:
        t0 = time.perf_counter()
        y_onnx = sess.run(None, {"joints": x})[0][0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert np.isfinite(y_onnx).all(), f"Non-finite FP16 ONNX output on Test sample {sid}"
        assert y_onnx.shape == y_pt.shape, f"Shape mismatch on {sid}: {y_onnx.shape} vs {y_pt.shape}"
        max_abs_diff = max(max_abs_diff, float(np.max(np.abs(y_onnx - y_pt))))
        if _greedy_collapse(y_onnx) != _greedy_collapse(y_pt):
            greedy_mismatches += 1
        checked += 1

    return {
        "onnx_fp16_path": str(onnx_fp16_path.resolve()),
        "reference_mode": "unpadded_batch1_pytorch_fp32_android_wrapper",
        "samples_checked": checked,
        "fp16_vs_fp32_max_abs_diff": max_abs_diff,
        "fp16_greedy_mismatches": greedy_mismatches,
        "desktop_4t_mean_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
    }


def _compact_summary(summary: dict) -> dict:
    return {
        k: v
        for k, v in summary.items()
        if k not in ("top_substitutions", "top_deletions", "top_insertions")
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm-single-blind-test",
        action="store_true",
        help="Required explicit confirmation to execute the single-shot blind Test-1176 evaluation.",
    )
    parser.add_argument("--oof-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--d7-checkpoint", type=Path, default=None)
    parser.add_argument("--d7-onnx-fp16", type=Path, default=None)
    parser.add_argument("--lm-onnx", type=Path, default=DEFAULT_LM_ONNX)
    parser.add_argument("--lm-manifest", type=Path, default=DEFAULT_LM_MANIFEST)
    parser.add_argument("--d5-anchor-test-predictions", type=Path, default=DEFAULT_D5_TEST_ANCHOR)
    parser.add_argument("--global-index-path", type=Path, default=GLOBAL_INDEX)
    parser.add_argument("--vocab-path", type=Path, default=VOCAB_PATH)
    args = parser.parse_args(argv)

    oof_data, d7_ckpt = validate_frozen_test_guards(
        confirm_single_blind_test=args.confirm_single_blind_test,
        oof_summary_path=args.oof_summary,
        output_dir=args.output_dir,
        d7_checkpoint=args.d7_checkpoint,
        lm_onnx=args.lm_onnx,
        lm_manifest=args.lm_manifest,
        d7_onnx_fp16=args.d7_onnx_fp16,
    )

    from scripts.deploy.export_neural_gloss_lm_onnx import ort_score_sequences, sha256_file
    from scripts.evaluation.evaluate_cslt_generalization_gap import (
        compute_train_token_frequencies,
        paired_bootstrap_wer_diff,
        summarize_frequency_buckets,
    )
    from src.student_model.evaluate_cslt import calibrate_ctc_logits
    from src.student_model.evaluation.ctc_decoder import (
        ctc_prefix_beam_decode,
        ctc_prefix_beam_nbest_decode,
    )
    from src.student_model.evaluation.error_analysis import (
        compare_predictions,
        sentence_errors,
        summarize_errors,
    )
    from src.student_model.evaluation.neural_gloss_lm import (
        precompute_nbest_edit_distances,
        rescore_nbest_hypotheses,
        rescore_nbest_mbr,
    )

    t0 = time.perf_counter()
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.75)
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # Create output directory strictly after all fail-closed checks have passed
    args.output_dir.mkdir(parents=True, exist_ok=False)

    global_index = json.loads(args.global_index_path.read_text(encoding="utf-8"))
    train_freq = compute_train_token_frequencies(global_index)
    vocab = json.loads(args.vocab_path.read_text(encoding="utf-8"))["vocab"]
    id_to_gloss = {int(v): k for k, v in vocab.items()}
    allowed = {tid for tid in id_to_gloss if tid >= 4}

    ac_cfg = dict(oof_data["frozen_acoustic_config"])
    lm_cfg = dict(oof_data["frozen_pocket_lm_config"])

    print(f"[Stage D7 Frozen Test] Caching Test-1176 logits for {d7_ckpt.name}...", flush=True)
    test_items, arch_info, unpadded_refs = _cache_test_logits_for_checkpoint(
        d7_ckpt,
        global_index_path=args.global_index_path,
        device=device,
        onnx_parity_count=20 if args.d7_onnx_fp16 is not None else 0,
    )
    num_sentences = len(test_items)
    num_ref_tokens = sum(len(it["ref_ids"]) for it in test_items)
    assert num_sentences == 1176, f"Expected 1176 CSL-Daily Test sentences, got {num_sentences}"
    assert num_ref_tokens == 9002, f"Expected 9002 CSL-Daily Test tokens, got {num_ref_tokens}"

    onnx_parity = None
    if args.d7_onnx_fp16 is not None:
        onnx_parity = _audit_onnx_fp16_parity_on_test20(args.d7_onnx_fp16, unpadded_refs)
        del unpadded_refs
        gc.collect()
        print(
            f"[Stage D7 Frozen Test] ONNX FP16 vs unpadded b=1 FP32 Test-20 parity: "
            f"max_diff={onnx_parity['fp16_vs_fp32_max_abs_diff']:.2e}, "
            f"greedy_mm={onnx_parity['fp16_greedy_mismatches']}/20",
            flush=True,
        )

    # ── System 1: d7_conformer_v2_single_acoustic ──
    ac_rows: list[dict] = []
    for it in test_items:
        cal = calibrate_ctc_logits(
            it["logits"],
            blank_id=BLANK_ID,
            temperature=float(ac_cfg["temperature"]),
            blank_bias=float(ac_cfg["blank_bias"]),
        )
        hyp = ctc_prefix_beam_decode(
            cal,
            blank_id=BLANK_ID,
            beam_width=int(ac_cfg["beam_width"]),
            token_top_k=int(ac_cfg["token_top_k"]),
            allowed_token_ids=allowed,
        )
        ac_rows.append(sentence_errors(it["vid"], it["ref_ids"], hyp, id_to_gloss, it["input_len"]))
    ac_summary = summarize_errors(ac_rows)

    # ── System 2: d7_conformer_v2_single_plus_pocket_lm_mbr (actual ONNX gloss_lm_fp16.onnx) ──
    lm_manifest = json.loads(args.lm_manifest.read_text(encoding="utf-8"))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_lm = ort.InferenceSession(str(args.lm_onnx), opts, providers=["CPUExecutionProvider"])

    bos_id = int(lm_manifest["bos_id"])
    eos_id = int(lm_manifest["eos_id"])
    pad_id = int(lm_manifest["pad_id"])
    max_len = int(lm_manifest["max_len"])

    lm_rows: list[dict] = []
    lm_latencies_ms: list[float] = []
    lm_weight = float(lm_cfg["lm_weight"])
    word_bonus = float(lm_cfg["word_bonus"])
    posterior_scale = float(lm_cfg["posterior_scale"])
    for it in test_items:
        cal = calibrate_ctc_logits(
            it["logits"],
            blank_id=BLANK_ID,
            temperature=float(lm_cfg["temperature"]),
            blank_bias=float(lm_cfg["blank_bias"]),
        )
        nb = ctc_prefix_beam_nbest_decode(
            cal,
            blank_id=BLANK_ID,
            beam_width=int(lm_cfg["beam_width"]),
            nbest_size=int(lm_cfg["nbest_size"]),
            token_top_k=int(lm_cfg["token_top_k"]),
            allowed_token_ids=allowed,
        )
        cand_seqs = [c["tokens"] for c in nb]
        t_lm = time.perf_counter()
        lm_scores = ort_score_sequences(
            sess_lm, cand_seqs, bos_id=bos_id, eos_id=eos_id, pad_id=pad_id, max_len=max_len
        )
        lm_latencies_ms.append((time.perf_counter() - t_lm) * 1000.0)
        if posterior_scale <= 0.0:
            hyp_lm = rescore_nbest_hypotheses(nb, lm_scores, lm_weight=lm_weight, word_bonus=word_bonus)
        else:
            emat = precompute_nbest_edit_distances(nb)
            hyp_lm = rescore_nbest_mbr(
                nb,
                lm_scores,
                emat,
                lm_weight=lm_weight,
                word_bonus=word_bonus,
                posterior_scale=posterior_scale,
            )
        lm_rows.append(sentence_errors(it["vid"], it["ref_ids"], hyp_lm, id_to_gloss, it["input_len"]))
    lm_summary = summarize_errors(lm_rows)

    d5_anchor_rows = (
        json.loads(args.d5_anchor_test_predictions.read_text(encoding="utf-8"))
        if args.d5_anchor_test_predictions.is_file()
        else None
    )

    def _package_system(name: str, cfg: dict, rows: list[dict], summary_obj: dict) -> dict:
        entry = {
            "config": cfg,
            "summary": _compact_summary(summary_obj),
            "train_frequency_buckets": summarize_frequency_buckets(rows, train_freq),
        }
        if d5_anchor_rows is not None:
            entry["bootstrap_vs_d5_anchor_test"] = paired_bootstrap_wer_diff(
                d5_anchor_rows, rows, seed=42
            )
            entry["paired_vs_d5_anchor_test"] = {
                k: v for k, v in compare_predictions(d5_anchor_rows, rows).items() if k != "sentences"
            }
        atomic_write_json(args.output_dir / f"test_predictions_{name}.json", rows)
        boot = entry.get("bootstrap_vs_d5_anchor_test", {})
        diff_str = (
            f" | vs D5 Test: {boot['observed_diff_pp']:+.4f}pp "
            f"95%CI=[{boot['ci95_low_pp']:+.4f}, {boot['ci95_high_pp']:+.4f}] "
            f"(P_imp={boot['prob_improved']:.4f})"
            if boot
            else ""
        )
        print(
            f"[BLIND TEST-1176] {name:42s} | WER={summary_obj['wer']:.4f}% "
            f"(err={summary_obj['errors']} S={summary_obj['substitutions']} "
            f"D={summary_obj['deletions']} I={summary_obj['insertions']}){diff_str}",
            flush=True,
        )
        return entry

    systems = {
        "d7_conformer_v2_single_acoustic": _package_system(
            "d7_conformer_v2_single_acoustic", ac_cfg, ac_rows, ac_summary
        ),
        "d7_conformer_v2_single_plus_pocket_lm_mbr": _package_system(
            "d7_conformer_v2_single_plus_pocket_lm_mbr", lm_cfg, lm_rows, lm_summary
        ),
    }
    systems["d7_conformer_v2_single_plus_pocket_lm_mbr"]["bootstrap_vs_d7_single_acoustic"] = (
        paired_bootstrap_wer_diff(ac_rows, lm_rows, seed=42)
    )

    final_payload = {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "evaluation_protocol": "single_shot_frozen_blind_test_zero_test_tuning",
        "dataset_split": "test",
        "num_sentences": num_sentences,
        "reference_tokens": num_ref_tokens,
        "oof_summary_source": str(args.oof_summary.resolve()),
        "d7_checkpoint": str(d7_ckpt),
        "d7_checkpoint_sha256": sha256_file(d7_ckpt),
        "architecture": arch_info,
        "onnx_fp16_test20_parity": onnx_parity,
        "pocket_lm_onnx": {
            "path": str(args.lm_onnx.resolve()),
            "sha256": sha256_file(args.lm_onnx),
            "bytes": args.lm_onnx.stat().st_size,
            "test1176_nbest_latency_4t_ms": {
                "mean_ms": float(np.mean(lm_latencies_ms)),
                "p50_ms": float(np.median(lm_latencies_ms)),
                "p95_ms": float(np.percentile(lm_latencies_ms, 95)),
            },
        },
        "d5_anchor_test_predictions": (
            str(args.d5_anchor_test_predictions.resolve())
            if d5_anchor_rows is not None
            else None
        ),
        "systems": systems,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(args.output_dir / "frozen_test_d7_summary.json", final_payload)
    print(
        f"\n[Stage D7 Frozen Test DONE] Saved to {args.output_dir / 'frozen_test_d7_summary.json'} "
        f"in {final_payload['elapsed_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
