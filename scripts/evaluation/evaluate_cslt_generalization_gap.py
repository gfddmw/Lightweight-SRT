#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate Train-1000 vs full Dev generalization gap, buckets, and paired CI."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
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
from src.student_model.architecture.four_part_stgcn import FourPartMultiStreamSTGCN
from src.student_model.architecture.holistic_early_fusion import HolisticEarlyFusionEncoder
from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.evaluate_cslt import (
    calibrate_ctc_logits,
    evaluate_model,
    prepare_evaluation_input,
    resolve_encoder_arch,
    resolve_holistic_context_head_config,
    resolve_sequence_head_config,
    resolve_temporal_adapter_config,
)
from src.student_model.evaluation.ctc_decoder import (
    KneserNeyLanguageModel,
    build_train_gloss_lm,
    ctc_prefix_beam_decode,
)
from src.student_model.evaluation.error_analysis import (
    compare_predictions,
    sentence_errors,
    summarize_errors,
)


TRAIN_SUBSET_SEED = 20261123
TRAIN_SUBSET_SIZE = 1000
BOOTSTRAP_SAMPLES = 20000


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_fixed_train_subset_ids(global_index: dict, size: int = TRAIN_SUBSET_SIZE, seed: int = TRAIN_SUBSET_SEED):
    train_ids = sorted(
        vid for vid, meta in global_index.items() if meta.get("subset") == "train"
    )
    if len(train_ids) < size:
        raise ValueError(f"Requested {size} train samples, only {len(train_ids)} available")
    rng = random.Random(seed)
    return sorted(rng.sample(train_ids, size))


def compute_train_token_frequencies(global_index: dict) -> Counter:
    counts = Counter()
    for meta in global_index.values():
        if meta.get("subset") == "train":
            counts.update(meta["gloss_ids"])
    return counts


def summarize_frequency_buckets(prediction_rows: list[dict], train_freq: Counter) -> dict:
    buckets = [
        ("0", 0, 0),
        ("1-10", 1, 10),
        ("11-50", 11, 50),
        ("51-200", 51, 200),
        (">200", 201, float("inf")),
    ]
    stats = {
        name: {"reference_tokens": 0, "substitutions": 0, "deletions": 0}
        for name, _, _ in buckets
    }
    for row in prediction_rows:
        for op in row["alignment"]:
            ref = op["reference"]
            if ref is None:
                continue
            freq = train_freq.get(ref, 0)
            for name, lo, hi in buckets:
                if lo <= freq <= hi:
                    stats[name]["reference_tokens"] += 1
                    if op["operation"] == "substitution":
                        stats[name]["substitutions"] += 1
                    elif op["operation"] == "deletion":
                        stats[name]["deletions"] += 1
                    break
    for name, entry in stats.items():
        n = entry["reference_tokens"]
        entry["sub_plus_del_rate"] = (
            100.0 * (entry["substitutions"] + entry["deletions"]) / n if n else None
        )
    return stats


def paired_bootstrap_wer_diff(anchor_rows: list[dict], candidate_rows: list[dict], seed: int = 20261123):
    left = {r["sample_id"]: r for r in anchor_rows}
    right = {r["sample_id"]: r for r in candidate_rows}
    if left.keys() != right.keys():
        raise ValueError("Paired bootstrap requires matching sample IDs")
    ids = sorted(left.keys())
    ref_lens = np.array([left[i]["reference_length"] for i in ids], dtype=np.float64)
    anchor_errs = np.array([left[i]["errors"] for i in ids], dtype=np.float64)
    cand_errs = np.array([right[i]["errors"] for i in ids], dtype=np.float64)
    n = len(ids)
    rng = np.random.default_rng(seed)
    diffs = np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
    for b in range(BOOTSTRAP_SAMPLES):
        idx = rng.integers(0, n, size=n)
        denom = ref_lens[idx].sum()
        diffs[b] = 100.0 * (cand_errs[idx].sum() - anchor_errs[idx].sum()) / denom
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    observed = 100.0 * (cand_errs.sum() - anchor_errs.sum()) / ref_lens.sum()
    return {
        "observed_diff_pp": float(observed),
        "ci95_low_pp": float(lo),
        "ci95_high_pp": float(hi),
        "prob_improved": float((diffs < 0.0).mean()),
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "seed": seed,
    }


def load_student_from_checkpoint(checkpoint_path: Path, skeleton_layout: str = "hand42", run_metadata: dict | None = None):
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(payload, dict):
        run_metadata = run_metadata or payload.get("run_metadata") or {}
        state = payload.get("model_state_dict") or payload.get("state_dict") or payload
    else:
        run_metadata = run_metadata or {}
        state = payload
    state = {k.removeprefix("module."): v for k, v in state.items()}

    adapter_cfg = resolve_temporal_adapter_config("auto", checkpoint_state=state, run_metadata=run_metadata)
    seq_cfg = resolve_sequence_head_config("auto", checkpoint_state=state, run_metadata=run_metadata)
    ctx_cfg = resolve_holistic_context_head_config("auto", checkpoint_state=state, run_metadata=run_metadata)
    enc_arch = resolve_encoder_arch(checkpoint_state=state, run_metadata=run_metadata)
    if enc_arch == "holistic_early_fusion":
        encoder = HolisticEarlyFusionEncoder(in_channels=3, out_channels=768)
    elif skeleton_layout == "holistic77":
        encoder = FourPartMultiStreamSTGCN(num_class=10, in_channels=3, edge_importance_weighting=True)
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
    model.load_state_dict(state, strict=True)
    return model, adapter_cfg, seq_cfg


def calibrate_on_cached_dev(model, dataloader, device, id_to_gloss, skeleton_layout="hand42",
                            beam_width=10, token_top_k=12):
    """Cache FP32 Dev logits once and search a small (temperature, blank_bias) grid."""
    model.eval()
    cached = []
    with torch.no_grad():
        for batch in dataloader:
            joints, bones, motion, input_lengths, gloss_ids, gloss_lengths = prepare_evaluation_input(
                batch, device, skeleton_layout=skeleton_layout
            )
            output_lengths = (input_lengths - 1) // 4 + 1
            if getattr(model, "supports_output_lengths", False):
                logits = model(joints=joints, bones=bones, motion=motion, output_lengths=output_lengths)["ctc_logits"]
            else:
                logits = model(joints=joints, bones=bones, motion=motion)["ctc_logits"]
            logits_cpu = logits.detach().float().cpu()
            for idx in range(logits_cpu.size(0)):
                valid_steps = int(output_lengths[idx].item())
                true_len = int(gloss_lengths[idx].item())
                cached.append((
                    batch["vids"][idx],
                    logits_cpu[idx, :valid_steps].clone(),
                    gloss_ids[idx, :true_len].tolist(),
                    int(input_lengths[idx].item()),
                ))

    temps = [0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 1.9, 2.0, 2.2]
    biases = [-0.30, -0.20, -0.12, -0.05, 0.0, 0.05, 0.15]
    best = None
    grid_results = []
    for temp in temps:
        for bias in biases:
            rows = []
            for vid, logits, ref_ids, inp_len in cached:
                cal = calibrate_ctc_logits(logits, blank_id=2004, temperature=temp, blank_bias=bias)
                pred_ids = ctc_prefix_beam_decode(cal, blank_id=2004, beam_width=beam_width, token_top_k=token_top_k)
                rows.append(sentence_errors(vid, ref_ids, pred_ids, id_to_gloss, inp_len))
            summary = summarize_errors(rows)
            entry = {
                "temperature": temp,
                "blank_bias": bias,
                "wer": summary["wer"],
                "errors": summary["errors"],
                "substitutions": summary["substitutions"],
                "deletions": summary["deletions"],
                "insertions": summary["insertions"],
            }
            grid_results.append(entry)
            if best is None or summary["wer"] < best["summary"]["wer"]:
                best = {"config": entry, "summary": summary, "rows": rows}
    return best, grid_results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--global-index-path", default="data/csl_daily/vocabularies/global_index.json")
    parser.add_argument("--gloss-vocab-path", default="data/csl_daily/vocabularies/gloss_vocab.json")
    parser.add_argument("--skeleton-layout", choices=("hand42", "holistic77"), default="hand42")
    parser.add_argument("--skeleton-dir", type=str, default=None)
    parser.add_argument("--eval-3gram-lm", action="store_true",
                        help="Also evaluate Tier-3 calibrated + Train-only 3-gram Kneser-Ney LM shallow fusion")
    parser.add_argument("--lm-weight", type=float, default=0.05)
    parser.add_argument("--word-bonus", type=float, default=0.30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-limit", type=int, default=0)
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--token-top-k", type=int, default=12)
    parser.add_argument("--ctc-temperature", type=float, default=1.0)
    parser.add_argument("--ctc-blank-bias", type=float, default=0.0)
    parser.add_argument("--also-eval-calibrated", action="store_true",
                        help="Also evaluate at legacy (T=1.9, blank_bias=-0.12) on Dev & Train-1000")
    parser.add_argument("--calibrate-grid", action="store_true",
                        help="Run post-training (temperature, blank_bias) grid search on Dev")
    parser.add_argument("--anchor-predictions", type=Path,
                        help="Optional Dev predictions JSON for paired comparison & bootstrap CI")
    parser.add_argument("--train-subset-size", type=int, default=TRAIN_SUBSET_SIZE)
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    global_index_path = Path(args.global_index_path)
    if not global_index_path.is_absolute():
        global_index_path = PROJECT_ROOT / global_index_path
    with global_index_path.open("r", encoding="utf-8") as f:
        global_index = json.load(f)
    vocab_path = Path(args.gloss_vocab_path)
    if not vocab_path.is_absolute():
        vocab_path = PROJECT_ROOT / vocab_path
    with vocab_path.open("r", encoding="utf-8") as f:
        vocab = json.load(f)["vocab"]
    id_to_gloss = {v: k for k, v in vocab.items()}

    train_freq = compute_train_token_frequencies(global_index)
    train_subset_ids = select_fixed_train_subset_ids(global_index, size=args.train_subset_size)
    atomic_write_json(args.output_dir / "train_subset_ids.json", {
        "seed": TRAIN_SUBSET_SEED,
        "size": len(train_subset_ids),
        "ids": train_subset_ids,
    })

    expected_points = 77 if args.skeleton_layout == "holistic77" else 42
    default_sk_dir = "processed/csl_daily/skeletons77" if (args.skeleton_layout == "holistic77" and not args.skeleton_dir) else args.skeleton_dir
    dev_dataset = CSLTDataset(
        global_index_path=str(global_index_path),
        subset="dev",
        in_channels=3,
        skeleton_dir=default_sk_dir,
        expected_num_points=expected_points,
        load_teacher=False,
        cache_limit=args.cache_limit,
    )
    train_full = CSLTDataset(
        global_index_path=str(global_index_path),
        subset="train",
        in_channels=3,
        skeleton_dir=default_sk_dir,
        expected_num_points=expected_points,
        load_teacher=False,
        cache_limit=args.cache_limit,
    )
    id_to_idx = {vid: i for i, vid in enumerate(train_full.sample_ids)}
    train_subset = Subset(train_full, [id_to_idx[vid] for vid in train_subset_ids])

    dev_loader = DataLoader(dev_dataset, batch_size=args.batch_size, shuffle=False,
                            collate_fn=cslt_collate_fn, num_workers=args.num_workers, pin_memory=True)
    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=False,
                              collate_fn=cslt_collate_fn, num_workers=args.num_workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, adapter_cfg, seq_cfg = load_student_from_checkpoint(args.checkpoint, args.skeleton_layout)
    model.to(device).eval()

    def run_eval(loader, label, temp, bias):
        rows = []
        metrics = evaluate_model(
            model=model,
            dataloader=loader,
            device=device,
            id_to_gloss=id_to_gloss,
            fp16=False,
            show_progress=True,
            description=label,
            decoder="beam",
            decoder_options={"beam_width": args.beam_width, "token_top_k": args.token_top_k},
            skeleton_layout=args.skeleton_layout,
            ctc_temperature=temp,
            ctc_blank_bias=bias,
            prediction_records=rows,
        )
        summary = summarize_errors(rows)
        freq_buckets = summarize_frequency_buckets(rows, train_freq)
        return {
            "metrics": metrics,
            "summary": {k: v for k, v in summary.items() if k not in ("top_substitutions", "top_deletions", "top_insertions")},
            "frequency_buckets": freq_buckets,
            "top_substitutions": summary["top_substitutions"][:15],
        }, rows

    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "skeleton_layout": args.skeleton_layout,
        "adapter_config": adapter_cfg,
        "sequence_head_config": seq_cfg,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "evaluations": {},
    }

    configs = [("primary", args.ctc_temperature, args.ctc_blank_bias)]
    if args.also_eval_calibrated and (args.ctc_temperature != 1.9 or args.ctc_blank_bias != -0.12):
        configs.append(("legacy_calibrated", 1.9, -0.12))

    anchor_rows = None
    if args.anchor_predictions is not None:
        anchor_rows = json.loads(args.anchor_predictions.read_text(encoding="utf-8"))

    for tag, temp, bias in configs:
        dev_res, dev_rows = run_eval(dev_loader, f"Dev ({tag} T={temp} b={bias})", temp, bias)
        train_res, train_rows = run_eval(train_loader, f"Train-1000 ({tag} T={temp} b={bias})", temp, bias)
        atomic_write_json(args.output_dir / f"dev_predictions_{tag}.json", dev_rows)
        atomic_write_json(args.output_dir / f"train1000_predictions_{tag}.json", train_rows)
        gap = dev_res["summary"]["wer"] - train_res["summary"]["wer"]
        entry = {
            "temperature": temp,
            "blank_bias": bias,
            "dev": dev_res,
            "train_1000": train_res,
            "generalization_gap_pp": gap,
        }
        if anchor_rows is not None:
            paired = compare_predictions(anchor_rows, dev_rows)
            entry["paired_vs_anchor"] = {k: v for k, v in paired.items() if k != "sentences"}
            entry["bootstrap_vs_anchor"] = paired_bootstrap_wer_diff(anchor_rows, dev_rows)
        report["evaluations"][tag] = entry
        print(
            f"[{tag} T={temp} b={bias}] Train-1000 WER={train_res['summary']['wer']:.4f}% "
            f"| Dev WER={dev_res['summary']['wer']:.4f}% "
            f"(S={dev_res['summary']['substitutions']}, D={dev_res['summary']['deletions']}, I={dev_res['summary']['insertions']}) "
            f"| Gap={gap:.4f} pp",
            flush=True,
        )

    if args.calibrate_grid:
        best, grid = calibrate_on_cached_dev(
            model, dev_loader, device, id_to_gloss,
            skeleton_layout=args.skeleton_layout,
            beam_width=args.beam_width,
            token_top_k=args.token_top_k,
        )
        atomic_write_json(args.output_dir / "dev_predictions_calibrated_grid_best.json", best["rows"])
        cal_entry = {
            "best": best["config"],
            "best_length_buckets": best["summary"]["reference_length_buckets"],
            "best_frequency_buckets": summarize_frequency_buckets(best["rows"], train_freq),
            "grid": grid,
        }
        if anchor_rows is not None:
            paired = compare_predictions(anchor_rows, best["rows"])
            cal_entry["paired_vs_anchor"] = {k: v for k, v in paired.items() if k != "sentences"}
            cal_entry["bootstrap_vs_anchor"] = paired_bootstrap_wer_diff(anchor_rows, best["rows"])
        report["calibration_grid"] = cal_entry
        print(
            f"[Grid Best] T={best['config']['temperature']} b={best['config']['blank_bias']} "
            f"Dev WER={best['config']['wer']:.4f}% (errors={best['config']['errors']})",
            flush=True,
        )

    if args.eval_3gram_lm:
        cal_temp = (
            report["calibration_grid"]["best"]["temperature"]
            if "calibration_grid" in report
            else args.ctc_temperature
        )
        cal_bias = (
            report["calibration_grid"]["best"]["blank_bias"]
            if "calibration_grid" in report
            else args.ctc_blank_bias
        )
        allowed_ids = {tid for tid in id_to_gloss if tid >= 4}
        lm_3g = build_train_gloss_lm(
            global_index, order=3, smoothing="kneser_ney", discount=0.75, vocab_tokens=allowed_ids
        )
        lm_rows = []
        lm_metrics = evaluate_model(
            model=model,
            dataloader=dev_loader,
            device=device,
            id_to_gloss=id_to_gloss,
            fp16=False,
            show_progress=True,
            description=f"Dev Tier-3 (T={cal_temp} b={cal_bias} 3gram LM={args.lm_weight} wb={args.word_bonus})",
            decoder="beam",
            decoder_options={
                "beam_width": args.beam_width,
                "token_top_k": args.token_top_k,
                "allowed_token_ids": allowed_ids,
                "language_model": lm_3g,
                "lm_weight": args.lm_weight,
                "word_bonus": args.word_bonus,
            },
            skeleton_layout=args.skeleton_layout,
            ctc_temperature=cal_temp,
            ctc_blank_bias=cal_bias,
            prediction_records=lm_rows,
        )
        lm_summary = summarize_errors(lm_rows)
        atomic_write_json(args.output_dir / "dev_predictions_tier3_3gram_lm.json", lm_rows)
        tier3_entry = {
            "config": {
                "temperature": cal_temp,
                "blank_bias": cal_bias,
                "lm_weight": args.lm_weight,
                "word_bonus": args.word_bonus,
            },
            "metrics": lm_metrics,
            "wer": lm_summary["wer"],
            "errors": lm_summary["errors"],
            "substitutions": lm_summary["substitutions"],
            "deletions": lm_summary["deletions"],
            "insertions": lm_summary["insertions"],
            "length_buckets": lm_summary["reference_length_buckets"],
            "frequency_buckets": summarize_frequency_buckets(lm_rows, train_freq),
            "top_substitutions": lm_summary["top_substitutions"][:15],
        }
        if anchor_rows is not None:
            paired = compare_predictions(anchor_rows, lm_rows)
            tier3_entry["paired_vs_anchor"] = {k: v for k, v in paired.items() if k != "sentences"}
            tier3_entry["bootstrap_vs_anchor"] = paired_bootstrap_wer_diff(anchor_rows, lm_rows)
        report["tier3_3gram_ikn_lm"] = tier3_entry
        print(
            f"[Tier-3 3gram LM] Dev WER={lm_summary['wer']:.4f}% "
            f"(S={lm_summary['substitutions']}, D={lm_summary['deletions']}, I={lm_summary['insertions']})",
            flush=True,
        )

    atomic_write_json(args.output_dir / "summary.json", report)
    print(f"Saved report to {args.output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
