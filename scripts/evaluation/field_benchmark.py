#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Multi-scenario smartphone field benchmark aggregator & regression gate.

Evaluates real-world smartphone captures (varied lighting, cluttered backgrounds,
handheld motion, camera distances, and continuous multi-utterance endpointing)
by combining a field manifest with Android evaluation JSONL results.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluation.android_run_contract import validate_lifecycle_record
from scripts.evaluation.csl_daily_device_metrics import edit_counts, summarize_device_results


SLICE_DIMENSIONS = ("lighting", "background", "camera_motion", "distance", "signer")


def load_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        return [dict(item) for item in payload["samples"]]
    if isinstance(payload, list):
        return [dict(item) for item in payload]
    raise ValueError("field benchmark manifest must be a JSON list or an object containing 'samples'")


def load_results_jsonl(results_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(Path(results_path).read_text(encoding="utf-8").splitlines(), start=1):
        text = raw.strip()
        if not text:
            continue
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError(f"Line {line_no} in {results_path} must be a JSON object")
        rows.append(parsed)
    return rows


def summarize_field_benchmark(
    manifest_samples: Sequence[Mapping[str, Any]],
    result_records: Sequence[Mapping[str, Any]],
    *,
    evaluation_semantics: str | None = None,
    strict_lifecycle: bool = False,
) -> dict[str, Any]:
    """Join field manifest metadata with device results and compute overall + sliced metrics."""
    meta_by_id = {str(item["sample_id"]): dict(item) for item in manifest_samples}
    if not result_records:
        raise ValueError("result_records must not be empty")

    enriched: list[dict[str, Any]] = []
    lifecycle_checked = 0
    for rec in result_records:
        sample_id = str(rec.get("sample_id", ""))
        merged = dict(meta_by_id.get(sample_id, {}))
        merged.update(rec)
        if "reference" not in merged and "reference_gloss" in merged:
            merged["reference"] = merged["reference_gloss"]
        if strict_lifecycle or "camera_or_decoder_frames" in merged:
            validate_lifecycle_record(merged, evaluation_semantics=evaluation_semantics)
            lifecycle_checked += 1
        enriched.append(merged)

    overall = summarize_device_results(enriched)

    # Endpoint segmentation & framing diagnostics (when present on field records)
    seg_errors: list[int] = []
    exact_splits = 0
    framing_warn_rates: list[float] = []
    for rec in enriched:
        if rec.get("error"):
            continue
        exp_seg = rec.get("expected_segments")
        pred_seg = rec.get("predicted_segments")
        if exp_seg is not None and pred_seg is not None:
            diff = abs(int(pred_seg) - int(exp_seg))
            seg_errors.append(diff)
            if diff == 0:
                exact_splits += 1
        warn_frames = rec.get("framing_warning_frames")
        total_frames = rec.get("sampled_frames") or rec.get("task_callbacks")
        if warn_frames is not None and total_frames and int(total_frames) > 0:
            framing_warn_rates.append(float(warn_frames) / float(total_frames))

    if seg_errors:
        overall["endpoint_segmentation"] = {
            "evaluated_clips": len(seg_errors),
            "segment_count_mae": sum(seg_errors) / len(seg_errors),
            "exact_segment_count_rate": exact_splits / len(seg_errors),
        }
    if framing_warn_rates:
        overall["framing_warning_rate_mean"] = sum(framing_warn_rates) / len(framing_warn_rates)
    overall["lifecycle_records_validated"] = lifecycle_checked

    slices: dict[str, dict[str, Any]] = {}
    for dim in SLICE_DIMENSIONS:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in enriched:
            val = rec.get(dim)
            if val is not None and str(val).strip():
                grouped[str(val).strip()].append(rec)
        if not grouped:
            continue
        dim_summary: dict[str, Any] = {}
        for bucket, items in sorted(grouped.items()):
            successful = [r for r in items if not r.get("error")]
            if not successful:
                dim_summary[bucket] = {
                    "samples": len(items),
                    "successful": 0,
                    "failure_rate": 1.0,
                    "wer": None,
                }
                continue
            subs = dels = ins = ref_toks = exact = 0
            for r in successful:
                ref = str(r.get("reference", ""))
                pred = str(r.get("prediction", ""))
                c = edit_counts(ref, pred)
                subs += c["substitutions"]
                dels += c["deletions"]
                ins += c["insertions"]
                ref_toks += len(ref.strip().split())
                exact += int(ref.strip().split() == pred.strip().split())
            dim_summary[bucket] = {
                "samples": len(items),
                "successful": len(successful),
                "failure_rate": (len(items) - len(successful)) / len(items),
                "wer": (subs + dels + ins) / ref_toks if ref_toks > 0 else None,
                "exact_rate": exact / len(successful),
                "s_d_i": f"{subs}/{dels}/{ins}",
            }
        slices[dim] = dim_summary

    return {
        "overall": overall,
        "slices": slices,
    }


def check_regression_gates(
    report: Mapping[str, Any],
    *,
    max_wer: float | None = None,
    max_failure_rate: float | None = None,
    max_p95_rtf: float | None = None,
) -> list[str]:
    overall = report["overall"]
    failures: list[str] = []
    if max_wer is not None and float(overall["wer"]) > max_wer:
        failures.append(f"WER {overall['wer']:.4f} exceeded gate {max_wer:.4f}")
    if max_failure_rate is not None and float(overall["failure_rate"]) > max_failure_rate:
        failures.append(
            f"failure_rate {overall['failure_rate']:.4f} exceeded gate {max_failure_rate:.4f}"
        )
    if max_p95_rtf is not None:
        rtf = overall.get("real_time_factor")
        if isinstance(rtf, Mapping) and float(rtf["p95"]) > max_p95_rtf:
            failures.append(f"p95 RTF {rtf['p95']:.4f} exceeded gate {max_p95_rtf:.4f}")
    return failures


def render_markdown_report(report: Mapping[str, Any]) -> str:
    overall = report["overall"]
    lines = [
        "# Smartphone Field Benchmark Summary",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Samples (Success / Total) | {overall['successful_samples']} / {overall['total_samples']} |",
        f"| Failure Rate | {overall['failure_rate'] * 100:.2f}% |",
        f"| WER | {overall['wer'] * 100:.2f}% |",
        f"| S / D / I | {overall['substitutions']} / {overall['deletions']} / {overall['insertions']} |",
        f"| Exact Sentence Accuracy | {overall['evaluated_exact_sentence_accuracy'] * 100:.2f}% |",
        f"| Latency p50 / p95 (ms) | {overall['latency_ms']['p50']:.1f} / {overall['latency_ms']['p95']:.1f} |",
    ]
    if "real_time_factor" in overall:
        rtf = overall["real_time_factor"]
        lines.append(f"| Real-Time Factor p50 / p95 | {rtf['p50']:.3f} / {rtf['p95']:.3f} |")
    if "endpoint_segmentation" in overall:
        seg = overall["endpoint_segmentation"]
        lines.append(
            f"| Endpoint Split Exact Rate / MAE | "
            f"{seg['exact_segment_count_rate'] * 100:.1f}% / {seg['segment_count_mae']:.2f} |"
        )
    if "framing_warning_rate_mean" in overall:
        lines.append(f"| Mean Framing Warning Frame Rate | {overall['framing_warning_rate_mean'] * 100:.1f}% |")

    slices = report.get("slices") or {}
    for dim, buckets in slices.items():
        lines.extend(
            [
                "",
                f"## Slice: `{dim}`",
                "",
                "| Bucket | Samples | WER | Exact | S / D / I | Failure Rate |",
                "| :--- | ---: | ---: | ---: | :---: | ---: |",
            ]
        )
        for bucket, stats in buckets.items():
            wer_str = f"{stats['wer'] * 100:.2f}%" if stats["wer"] is not None else "N/A"
            exact_str = f"{stats.get('exact_rate', 0.0) * 100:.1f}%" if stats["successful"] else "N/A"
            sdi = stats.get("s_d_i", "-")
            lines.append(
                f"| `{bucket}` | {stats['successful']}/{stats['samples']} | {wer_str} | "
                f"{exact_str} | `{sdi}` | {stats['failure_rate'] * 100:.1f}% |"
            )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Field benchmark manifest JSON")
    parser.add_argument("--results", type=Path, required=True, help="Device evaluation JSONL output")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--evaluation-semantics", choices=["quality_whole_clip", "realtime_replay"], default=None)
    parser.add_argument("--strict-lifecycle", action="store_true")
    parser.add_argument("--max-wer", type=float, default=None)
    parser.add_argument("--max-failure-rate", type=float, default=None)
    parser.add_argument("--max-p95-rtf", type=float, default=None)
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    records = load_results_jsonl(args.results)
    report = summarize_field_benchmark(
        manifest,
        records,
        evaluation_semantics=args.evaluation_semantics,
        strict_lifecycle=args.strict_lifecycle,
    )
    markdown = render_markdown_report(report)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(markdown, encoding="utf-8")
    print(markdown, end="")

    gate_failures = check_regression_gates(
        report,
        max_wer=args.max_wer,
        max_failure_rate=args.max_failure_rate,
        max_p95_rtf=args.max_p95_rtf,
    )
    if gate_failures:
        for msg in gate_failures:
            print(f"[GATE FAILED] {msg}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
