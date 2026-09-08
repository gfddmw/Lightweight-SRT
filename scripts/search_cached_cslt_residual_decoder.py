#!/usr/bin/env python
"""Run a bounded local beam-calibration grid over cached CSLT logits."""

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
    select_best_record,
)
from src.student_model.tools.cslt_logit_cache import load_logit_cache


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Search a bounded local decoder grid for cached CSLT logits"
    )
    parser.add_argument("--cache-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--gloss-vocab-path",
        default="data/csl_daily/vocabularies/gloss_vocab.json",
    )
    parser.add_argument(
        "--temperatures",
        type=float,
        nargs="+",
        default=(1.7, 1.9, 2.1),
    )
    parser.add_argument(
        "--blank-biases",
        type=float,
        nargs="+",
        default=(-0.16, -0.12, -0.08),
    )
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--token-top-k", type=int, default=12)
    parser.add_argument("--target-wer", type=float, default=38.6272)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.beam_width <= 0 or args.token_top_k <= 0:
        raise ValueError("beam width and token top-k must be positive")
    if any(value <= 0 for value in args.temperatures):
        raise ValueError("temperatures must be positive")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "residual_decoder_search_results.json"
    best_path = output_dir / "best_residual_decoder.json"
    manifest = json.loads(
        Path(args.cache_manifest).read_text(encoding="utf-8")
    )
    vocab = json.loads(
        Path(args.gloss_vocab_path).read_text(encoding="utf-8")
    )["vocab"]
    id_to_gloss = {int(value): key for key, value in vocab.items()}
    allowed_token_ids = sorted(
        token_id for token_id in id_to_gloss if token_id >= 4
    )

    results = []
    if results_path.is_file():
        results = list(
            json.loads(results_path.read_text(encoding="utf-8")).get(
                "results", []
            )
        )
    known = {
        (
            record["label"],
            round(float(record["temperature"]), 6),
            round(float(record["blank_bias"]), 6),
            int(record["beam_width"]),
            int(record["token_top_k"]),
        ): record
        for record in results
    }

    records = manifest.get("records", [])
    if not records:
        raise ValueError("cache manifest contains no records")
    for cache_record in records:
        label = cache_record["label"]
        cache = load_logit_cache(cache_record["cache_path"])
        for temperature in args.temperatures:
            for blank_bias in args.blank_biases:
                key = (
                    label,
                    round(float(temperature), 6),
                    round(float(blank_bias), 6),
                    args.beam_width,
                    args.token_top_k,
                )
                if key in known:
                    continue
                started = time.perf_counter()
                metrics = evaluate_beam_candidate(
                    [cache],
                    weights=[1.0],
                    id_to_gloss=id_to_gloss,
                    temperature=temperature,
                    blank_bias=blank_bias,
                    beam_width=args.beam_width,
                    token_top_k=args.token_top_k,
                    allowed_token_ids=allowed_token_ids,
                )
                result = {
                    "label": label,
                    "decoder": "beam",
                    "temperature": float(temperature),
                    "blank_bias": float(blank_bias),
                    "beam_width": args.beam_width,
                    "token_top_k": args.token_top_k,
                    **metrics,
                    "seconds": time.perf_counter() - started,
                }
                results.append(result)
                known[key] = result
                atomic_write_json(
                    results_path,
                    {"target_wer": args.target_wer, "results": results},
                )
                print(
                    f"[{len(results):02d}] {label} T={temperature:g} "
                    f"blank={blank_bias:g} WER={result['wer']:.4f}% "
                    f"({result['seconds']:.1f}s)",
                    flush=True,
                )

    best = dict(select_best_record(results))
    best["target_wer"] = float(args.target_wer)
    best["target_met"] = float(best["wer"]) < float(args.target_wer)
    atomic_write_json(best_path, best)
    print(json.dumps(best, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved best decoder: {best_path}", flush=True)


if __name__ == "__main__":
    main()
