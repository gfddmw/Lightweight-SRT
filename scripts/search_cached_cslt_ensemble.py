#!/usr/bin/env python
"""Search cached CSLT frame-log-probability ensembles and decoders."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.teacher_cache import atomic_write_json
from src.student_model.evaluation.ctc_decoder import NGramLanguageModel
from src.student_model.tools.cslt_ensemble_search import (
    evaluate_beam_candidate,
    evaluate_greedy_candidate,
    select_best_record,
)
from src.student_model.tools.cslt_logit_cache import load_logit_cache


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Search cached CSLT logit ensembles and CTC calibration"
    )
    parser.add_argument("--cache-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--gloss-vocab-path",
        default="data/csl_daily/vocabularies/gloss_vocab.json",
    )
    parser.add_argument(
        "--global-index-path",
        default="data/csl_daily/vocabularies/global_index.json",
    )
    parser.add_argument("--target-wer", type=float, default=38.6517)
    parser.add_argument("--max-members", type=int, default=4)
    parser.add_argument("--shortlist-per-family", type=int, default=2)
    parser.add_argument("--skip-beam", action="store_true")
    return parser.parse_args(argv)


def candidate_key(
    *,
    labels,
    weights,
    decoder,
    blank_bias,
    temperature,
    decoder_options=None,
):
    return json.dumps(
        {
            "labels": list(labels),
            "weights": [round(float(value), 8) for value in weights],
            "decoder": decoder,
            "blank_bias": round(float(blank_bias), 8),
            "temperature": round(float(temperature), 8),
            "decoder_options": decoder_options or {},
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def main(argv=None):
    args = parse_args(argv)
    if args.max_members < 1:
        raise ValueError("--max-members must be positive")
    if args.shortlist_per_family < 1:
        raise ValueError("--shortlist-per-family must be positive")

    manifest_path = Path(args.cache_manifest).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "ensemble_search_results.json"
    best_path = output_dir / "best_ensemble.json"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cache_paths = {
        record["label"]: Path(record["cache_path"])
        for record in manifest["records"]
    }
    print(f"Loading {len(cache_paths)} logit caches...", flush=True)
    caches = {
        label: load_logit_cache(path)
        for label, path in cache_paths.items()
    }
    vocab = json.loads(
        Path(args.gloss_vocab_path).read_text(encoding="utf-8")
    )["vocab"]
    id_to_gloss = {int(value): key for key, value in vocab.items()}

    if results_path.is_file():
        saved = json.loads(results_path.read_text(encoding="utf-8"))
        records = list(saved.get("results", []))
    else:
        records = []
    known = {record["candidate_key"]: record for record in records}

    def persist():
        atomic_write_json(
            results_path,
            {
                "target_wer": args.target_wer,
                "cache_manifest": str(manifest_path),
                "results": records,
            },
        )

    def evaluate(
        *,
        labels,
        weights,
        phase,
        blank_bias=0.0,
        temperature=1.0,
        decoder="greedy",
        decoder_options=None,
        language_model=None,
    ):
        labels = list(labels)
        weights = [float(value) for value in weights]
        decoder_options = dict(decoder_options or {})
        key = candidate_key(
            labels=labels,
            weights=weights,
            decoder=decoder,
            blank_bias=blank_bias,
            temperature=temperature,
            decoder_options=decoder_options,
        )
        if key in known:
            return known[key]
        started = time.perf_counter()
        selected = [caches[label] for label in labels]
        if decoder == "greedy":
            metrics = evaluate_greedy_candidate(
                selected,
                weights=weights,
                id_to_gloss=id_to_gloss,
                blank_bias=blank_bias,
                temperature=temperature,
            )
        elif decoder == "beam":
            call_options = dict(decoder_options)
            call_options.pop("lm_order", None)
            metrics = evaluate_beam_candidate(
                selected,
                weights=weights,
                id_to_gloss=id_to_gloss,
                blank_bias=blank_bias,
                temperature=temperature,
                language_model=language_model,
                **call_options,
            )
        else:
            raise ValueError(f"unsupported decoder: {decoder}")
        record = {
            "candidate_key": key,
            "phase": phase,
            "labels": labels,
            "weights": weights,
            "blank_bias": float(blank_bias),
            "temperature": float(temperature),
            "decoder": decoder,
            "decoder_options": decoder_options,
            **metrics,
            "seconds": time.perf_counter() - started,
        }
        records.append(record)
        known[key] = record
        persist()
        print(
            f"[{len(records):04d}] {phase:18s} "
            f"{'+'.join(labels)} WER={record['wer']:.4f}% "
            f"({record['seconds']:.2f}s)",
            flush=True,
        )
        return record

    single_records = []
    for label in caches:
        single_records.append(
            evaluate(
                labels=[label],
                weights=[1.0],
                phase="single",
            )
        )
    single_records.sort(
        key=lambda record: (
            record["wer"],
            -record["bleu_4"],
            -record["rouge_l"],
        )
    )
    by_family = defaultdict(list)
    for record in single_records:
        by_family[record["labels"][0][0]].append(record)
    shortlist = []
    for family in sorted(by_family):
        shortlist.extend(
            record["labels"][0]
            for record in by_family[family][: args.shortlist_per_family]
        )
    print(f"Pair-search shortlist: {shortlist}", flush=True)

    pair_records = []
    for left_index, left in enumerate(shortlist):
        for right in shortlist[left_index + 1 :]:
            for left_weight in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
                pair_records.append(
                    evaluate(
                        labels=[left, right],
                        weights=[left_weight, 1.0 - left_weight],
                        phase="pair_coarse",
                    )
                )
    current = select_best_record(single_records + pair_records)

    while len(current["labels"]) < args.max_members:
        additions = []
        for label in caches:
            if label in current["labels"]:
                continue
            for alpha in (0.1, 0.2, 0.3, 0.4):
                additions.append(
                    evaluate(
                        labels=current["labels"] + [label],
                        weights=[
                            (1.0 - alpha) * value
                            for value in current["weights"]
                        ]
                        + [alpha],
                        phase="forward_add",
                    )
                )
        proposed = select_best_record(additions)
        if proposed["wer"] >= current["wer"]:
            break
        current = proposed

    for _ in range(2):
        neighbours = [current]
        member_count = len(current["labels"])
        for source in range(member_count):
            for target in range(member_count):
                if source == target:
                    continue
                for delta in (0.025, 0.05, 0.075, 0.1):
                    weights = list(current["weights"])
                    if weights[source] + 1e-12 < delta:
                        continue
                    weights[source] -= delta
                    weights[target] += delta
                    neighbours.append(
                        evaluate(
                            labels=current["labels"],
                            weights=weights,
                            phase="weight_fine",
                        )
                    )
        proposed = select_best_record(neighbours)
        if proposed["candidate_key"] == current["candidate_key"]:
            break
        current = proposed

    calibration_records = []
    for temperature in (0.8, 1.0, 1.2):
        for blank_bias in (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0):
            calibration_records.append(
                evaluate(
                    labels=current["labels"],
                    weights=current["weights"],
                    phase="calibration",
                    blank_bias=blank_bias,
                    temperature=temperature,
                )
            )
    current = select_best_record([current] + calibration_records)

    if not args.skip_beam:
        allowed_token_ids = sorted(
            token_id for token_id in id_to_gloss if token_id >= 4
        )
        beam_records = []
        for beam_width in (5, 10):
            for token_top_k in (15, 25):
                options = {
                    "beam_width": beam_width,
                    "token_top_k": token_top_k,
                    "allowed_token_ids": allowed_token_ids,
                    "lm_weight": 0.0,
                    "word_bonus": 0.0,
                }
                beam_records.append(
                    evaluate(
                        labels=current["labels"],
                        weights=current["weights"],
                        phase="beam_no_lm",
                        blank_bias=current["blank_bias"],
                        temperature=current["temperature"],
                        decoder="beam",
                        decoder_options=options,
                    )
                )

        global_index = json.loads(
            Path(args.global_index_path).read_text(encoding="utf-8")
        )
        train_sequences = [
            value["gloss_ids"]
            for value in global_index.values()
            if value.get("subset") == "train"
        ]
        for order in (2, 3):
            language_model = NGramLanguageModel.from_sequences(
                train_sequences,
                order=order,
                alpha=0.1,
            )
            for lm_weight in (0.05, 0.1, 0.2):
                for word_bonus in (-0.1, 0.0, 0.1):
                    options = {
                        "beam_width": 5,
                        "token_top_k": 25,
                        "allowed_token_ids": allowed_token_ids,
                        "lm_weight": lm_weight,
                        "word_bonus": word_bonus,
                        "lm_order": order,
                    }
                    record = evaluate(
                        labels=current["labels"],
                        weights=current["weights"],
                        phase=f"beam_lm{order}",
                        blank_bias=current["blank_bias"],
                        temperature=current["temperature"],
                        decoder="beam",
                        decoder_options=options,
                        language_model=language_model,
                    )
                    beam_records.append(record)
        current = select_best_record([current] + beam_records)

    final = dict(current)
    final["target_wer"] = args.target_wer
    final["target_met"] = float(final["wer"]) <= args.target_wer
    atomic_write_json(best_path, final)
    print(json.dumps(final, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved best ensemble: {best_path}", flush=True)


if __name__ == "__main__":
    main()
