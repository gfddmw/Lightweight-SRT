#!/usr/bin/env python
"""Search decoder calibration across several cached single CSLT checkpoints."""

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
        description="Search calibration and beam settings for cached single models"
    )
    parser.add_argument("--cache-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--gloss-vocab-path",
        default="data/csl_daily/vocabularies/gloss_vocab.json",
    )
    parser.add_argument("--target-wer", type=float, default=38.6517)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "single_decoder_search_results.json"
    best_path = output_dir / "best_single_decoder.json"

    manifest = json.loads(Path(args.cache_manifest).read_text(encoding="utf-8"))
    records = manifest["records"]
    vocab = json.loads(
        Path(args.gloss_vocab_path).read_text(encoding="utf-8")
    )["vocab"]
    id_to_gloss = {int(value): key for key, value in vocab.items()}
    allowed_token_ids = sorted(
        token_id for token_id in id_to_gloss if token_id >= 4
    )
    caches = {
        record["label"]: load_logit_cache(record["cache_path"])
        for record in records
    }

    if results_path.is_file():
        payload = json.loads(results_path.read_text(encoding="utf-8"))
        results = list(payload.get("results", []))
    else:
        results = []
    known = {
        (
            record["label"],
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
            {"target_wer": args.target_wer, "results": results},
        )

    def evaluate(
        *,
        label,
        decoder,
        temperature,
        blank_bias,
        phase,
        beam_width=0,
        token_top_k=0,
    ):
        key = (
            label,
            decoder,
            round(float(temperature), 4),
            round(float(blank_bias), 4),
            int(beam_width),
            int(token_top_k),
        )
        if key in known:
            return known[key]
        started = time.perf_counter()
        cache_list = [caches[label]]
        if decoder == "greedy":
            metrics = evaluate_greedy_candidate(
                cache_list,
                weights=[1.0],
                id_to_gloss=id_to_gloss,
                blank_bias=blank_bias,
                temperature=temperature,
            )
        else:
            metrics = evaluate_beam_candidate(
                cache_list,
                weights=[1.0],
                id_to_gloss=id_to_gloss,
                blank_bias=blank_bias,
                temperature=temperature,
                beam_width=beam_width,
                token_top_k=token_top_k,
                allowed_token_ids=allowed_token_ids,
            )
        record = {
            "label": label,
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
            f"[{len(results):03d}] {label} {phase:14s} "
            f"T={temperature:.2f} blank={blank_bias:.2f} "
            f"beam={beam_width}/{token_top_k} "
            f"WER={record['wer']:.4f}% ({record['seconds']:.2f}s)",
            flush=True,
        )
        return record

    best_greedy_by_label = {}
    blank_biases = [round(-1.6 + 0.1 * index, 2) for index in range(25)]
    for label in caches:
        label_records = [
            evaluate(
                label=label,
                decoder="greedy",
                temperature=1.0,
                blank_bias=blank_bias,
                phase="greedy_blank",
            )
            for blank_bias in blank_biases
        ]
        best_greedy_by_label[label] = select_best_record(label_records)

    screen_records = []
    for label, greedy_best in best_greedy_by_label.items():
        for temperature in (0.6, 0.8, 1.0, 1.2, 1.4):
            screen_records.append(
                evaluate(
                    label=label,
                    decoder="beam",
                    temperature=temperature,
                    blank_bias=greedy_best["blank_bias"],
                    phase="model_temp",
                    beam_width=10,
                    token_top_k=15,
                )
            )
    current = select_best_record(screen_records)

    shape_records = []
    for beam_width in (5, 10, 15):
        for token_top_k in (10, 15, 25):
            shape_records.append(
                evaluate(
                    label=current["label"],
                    decoder="beam",
                    temperature=current["temperature"],
                    blank_bias=current["blank_bias"],
                    phase="beam_shape",
                    beam_width=beam_width,
                    token_top_k=token_top_k,
                )
            )
    current = select_best_record([current] + shape_records)

    fine_records = []
    for delta in (-0.2, -0.1, -0.05, 0.05, 0.1, 0.2):
        fine_records.append(
            evaluate(
                label=current["label"],
                decoder="beam",
                temperature=current["temperature"],
                blank_bias=current["blank_bias"] + delta,
                phase="blank_fine",
                beam_width=current["beam_width"],
                token_top_k=current["token_top_k"],
            )
        )
    for delta in (-0.2, -0.1, -0.05, 0.05, 0.1, 0.2):
        temperature = current["temperature"] + delta
        if temperature <= 0:
            continue
        fine_records.append(
            evaluate(
                label=current["label"],
                decoder="beam",
                temperature=temperature,
                blank_bias=current["blank_bias"],
                phase="temperature_fine",
                beam_width=current["beam_width"],
                token_top_k=current["token_top_k"],
            )
        )
    current = select_best_record([current] + fine_records)

    cross_records = []
    for temperature in (1.4, 1.45, 1.5, 1.55, 1.6):
        for blank_bias in (-0.4, -0.35, -0.3, -0.25, -0.2):
            cross_records.append(
                evaluate(
                    label=current["label"],
                    decoder="beam",
                    temperature=temperature,
                    blank_bias=blank_bias,
                    phase="calibration_cross",
                    beam_width=current["beam_width"],
                    token_top_k=current["token_top_k"],
                )
            )
    current = select_best_record([current] + cross_records)

    extended_records = []
    for temperature in (1.6, 1.7, 1.8, 1.9, 2.0):
        for blank_bias in (-0.2, -0.1, 0.0, 0.1):
            extended_records.append(
                evaluate(
                    label=current["label"],
                    decoder="beam",
                    temperature=temperature,
                    blank_bias=blank_bias,
                    phase="calibration_extend",
                    beam_width=current["beam_width"],
                    token_top_k=current["token_top_k"],
                )
            )
    current = select_best_record([current] + extended_records)

    boundary_fine_records = []
    for temperature in (1.85, 1.875, 1.9, 1.925, 1.95):
        for blank_bias in (-0.16, -0.14, -0.12, -0.1, -0.08):
            boundary_fine_records.append(
                evaluate(
                    label=current["label"],
                    decoder="beam",
                    temperature=temperature,
                    blank_bias=blank_bias,
                    phase="boundary_fine",
                    beam_width=current["beam_width"],
                    token_top_k=current["token_top_k"],
                )
            )
    current = select_best_record([current] + boundary_fine_records)

    shape_fine_records = []
    for beam_width in (8, 9, 10, 11, 12):
        for token_top_k in (8, 9, 10, 11, 12):
            shape_fine_records.append(
                evaluate(
                    label=current["label"],
                    decoder="beam",
                    temperature=current["temperature"],
                    blank_bias=current["blank_bias"],
                    phase="beam_shape_fine",
                    beam_width=beam_width,
                    token_top_k=token_top_k,
                )
            )
    current = select_best_record([current] + shape_fine_records)
    final = {
        **current,
        "target_wer": float(args.target_wer),
        "target_met": float(current["wer"]) <= float(args.target_wer),
    }
    atomic_write_json(best_path, final)
    print(json.dumps(final, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved best single decoder: {best_path}", flush=True)


if __name__ == "__main__":
    main()
