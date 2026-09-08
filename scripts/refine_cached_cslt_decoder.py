#!/usr/bin/env python
"""Jointly refine blank/temperature calibration and beam decoding."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.teacher_cache import atomic_write_json
from src.student_model.tools.cslt_ensemble_search import (
    evaluate_beam_candidate,
    evaluate_greedy_candidate,
    select_best_record,
)
from src.student_model.tools.cslt_logit_cache import load_logit_cache


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Refine cached CSLT blank calibration and beam decoding"
    )
    parser.add_argument("--cache-manifest", required=True)
    parser.add_argument("--ensemble-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--gloss-vocab-path",
        default="data/csl_daily/vocabularies/gloss_vocab.json",
    )
    parser.add_argument("--target-wer", type=float, default=38.6517)
    parser.add_argument("--beam-top-n", type=int, default=5)
    return parser.parse_args(argv)


def calibration_values():
    temperatures = [round(0.6 + 0.1 * index, 2) for index in range(5)]
    blank_biases = [round(-1.6 + 0.1 * index, 2) for index in range(13)]
    return temperatures, blank_biases


def main(argv=None):
    args = parse_args(argv)
    if args.beam_top_n <= 0:
        raise ValueError("--beam-top-n must be positive")
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "decoder_refine_results.json"
    best_path = output_dir / "best_decoder_refined.json"

    manifest = json.loads(
        Path(args.cache_manifest).read_text(encoding="utf-8")
    )
    config = json.loads(
        Path(args.ensemble_config).read_text(encoding="utf-8")
    )
    records_by_label = {
        record["label"]: record for record in manifest["records"]
    }
    labels = list(config["labels"])
    weights = [float(value) for value in config["weights"]]
    caches = [
        load_logit_cache(records_by_label[label]["cache_path"])
        for label in labels
    ]
    vocab = json.loads(
        Path(args.gloss_vocab_path).read_text(encoding="utf-8")
    )["vocab"]
    id_to_gloss = {int(value): key for key, value in vocab.items()}
    allowed_token_ids = sorted(
        token_id for token_id in id_to_gloss if token_id >= 4
    )

    if results_path.is_file():
        payload = json.loads(results_path.read_text(encoding="utf-8"))
        results = list(payload.get("results", []))
    else:
        results = []
    known = {
        (
            record["decoder"],
            round(float(record["temperature"]), 4),
            round(float(record["blank_bias"]), 4),
            int(record.get("beam_width", 0)),
            int(record.get("token_top_k", 0)),
        ): record
        for record in results
    }

    def persist():
        atomic_write_json(
            results_path,
            {
                "target_wer": args.target_wer,
                "labels": labels,
                "weights": weights,
                "results": results,
            },
        )

    def evaluate(
        *,
        decoder,
        temperature,
        blank_bias,
        phase,
        beam_width=0,
        token_top_k=0,
    ):
        key = (
            decoder,
            round(float(temperature), 4),
            round(float(blank_bias), 4),
            int(beam_width),
            int(token_top_k),
        )
        if key in known:
            return known[key]
        started = time.perf_counter()
        if decoder == "greedy":
            metrics = evaluate_greedy_candidate(
                caches,
                weights=weights,
                id_to_gloss=id_to_gloss,
                blank_bias=blank_bias,
                temperature=temperature,
            )
        else:
            metrics = evaluate_beam_candidate(
                caches,
                weights=weights,
                id_to_gloss=id_to_gloss,
                blank_bias=blank_bias,
                temperature=temperature,
                beam_width=beam_width,
                token_top_k=token_top_k,
                allowed_token_ids=allowed_token_ids,
            )
        record = {
            "phase": phase,
            "decoder": decoder,
            "temperature": float(temperature),
            "blank_bias": float(blank_bias),
            "beam_width": int(beam_width),
            "token_top_k": int(token_top_k),
            **metrics,
            "seconds": time.perf_counter() - started,
        }
        results.append(record)
        known[key] = record
        persist()
        print(
            f"[{len(results):03d}] {phase:16s} "
            f"T={temperature:.2f} blank={blank_bias:.2f} "
            f"beam={beam_width}/{token_top_k} "
            f"WER={record['wer']:.4f}% ({record['seconds']:.2f}s)",
            flush=True,
        )
        return record

    temperatures, blank_biases = calibration_values()
    greedy_records = []
    for temperature in temperatures:
        for blank_bias in blank_biases:
            greedy_records.append(
                evaluate(
                    decoder="greedy",
                    temperature=temperature,
                    blank_bias=blank_bias,
                    phase="greedy_grid",
                )
            )
    greedy_records.sort(
        key=lambda record: (
            record["wer"],
            -record["bleu_4"],
            -record["rouge_l"],
        )
    )

    beam_records = []
    for calibration in greedy_records[: args.beam_top_n]:
        beam_records.append(
            evaluate(
                decoder="beam",
                temperature=calibration["temperature"],
                blank_bias=calibration["blank_bias"],
                phase="beam_calibration",
                beam_width=10,
                token_top_k=15,
            )
        )
    current = select_best_record(beam_records)

    beam_shape_records = []
    for beam_width in (5, 10, 15):
        for token_top_k in (10, 15, 25):
            beam_shape_records.append(
                evaluate(
                    decoder="beam",
                    temperature=current["temperature"],
                    blank_bias=current["blank_bias"],
                    phase="beam_shape",
                    beam_width=beam_width,
                    token_top_k=token_top_k,
                )
            )
    current = select_best_record([current] + beam_shape_records)

    fine_records = []
    for delta in (-0.15, -0.1, -0.05, 0.05, 0.1, 0.15):
        fine_records.append(
            evaluate(
                decoder="beam",
                temperature=current["temperature"],
                blank_bias=current["blank_bias"] + delta,
                phase="blank_fine",
                beam_width=current["beam_width"],
                token_top_k=current["token_top_k"],
            )
        )
    for delta in (-0.1, -0.05, 0.05, 0.1):
        temperature = current["temperature"] + delta
        if temperature <= 0:
            continue
        fine_records.append(
            evaluate(
                decoder="beam",
                temperature=temperature,
                blank_bias=current["blank_bias"],
                phase="temperature_fine",
                beam_width=current["beam_width"],
                token_top_k=current["token_top_k"],
            )
        )
    current = select_best_record([current] + fine_records)
    final = {
        "labels": labels,
        "weights": weights,
        **current,
        "target_wer": args.target_wer,
        "target_met": float(current["wer"]) <= args.target_wer,
    }
    atomic_write_json(best_path, final)
    print(json.dumps(final, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved refined decoder: {best_path}", flush=True)


if __name__ == "__main__":
    main()
