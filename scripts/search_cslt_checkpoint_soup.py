#!/usr/bin/env python
"""Search a three-source CSLT checkpoint soup on the dev split."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader

from src.common.checkpoint_soup import _load_state_dict, _sha256
from src.common.checkpoint_soup_search import (
    generate_local_simplex_grid,
    generate_simplex_grid,
    search_candidates,
    weighted_average_state_dicts,
)
from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.common.teacher_cache import atomic_write_json
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.evaluate_cslt import evaluate_model


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Coarse-to-fine dev-WER search for Logits/Hint/Aux "
            "checkpoint soups"
        )
    )
    parser.add_argument("--logits-checkpoint", required=True)
    parser.add_argument("--hint-checkpoint", required=True)
    parser.add_argument("--aux-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--global-index-path",
        default="data/csl_daily/vocabularies/global_index.json",
    )
    parser.add_argument(
        "--gloss-vocab-path",
        default="data/csl_daily/vocabularies/gloss_vocab.json",
    )
    parser.add_argument("--skeleton-dir", default=None)
    parser.add_argument("--coarse-step", type=float, default=0.1)
    parser.add_argument("--fine-step", type=float, default=0.025)
    parser.add_argument("--fine-radius", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--canonical-top-k", type=int, default=10)
    parser.add_argument("--canonical-batch-size", type=int, default=8)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative")
    if args.canonical_top_k < 0:
        raise ValueError("--canonical-top-k must be non-negative")
    if args.canonical_batch_size <= 0:
        raise ValueError("--canonical-batch-size must be positive")

    names = ("logits", "hint", "aux")
    source_paths = [
        Path(args.logits_checkpoint).expanduser().resolve(),
        Path(args.hint_checkpoint).expanduser().resolve(),
        Path(args.aux_checkpoint).expanduser().resolve(),
    ]
    for path in source_paths:
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "search_results.json"
    best_path = output_dir / "best_model_by_dev_wer.pt"
    best_metrics_path = output_dir / "best_dev_metrics.json"
    metadata_path = output_dir / "run_metadata.json"

    source_metadata = [
        {
            "name": name,
            "path": str(path),
            "sha256": _sha256(path),
        }
        for name, path in zip(names, source_paths)
    ]
    metadata = {
        "method": "three_source_checkpoint_soup_coarse_to_fine",
        "sources": source_metadata,
        "coarse_step": args.coarse_step,
        "fine_step": args.fine_step,
        "fine_radius": args.fine_radius,
        "decoder": "ctc_greedy",
        "subset": "dev",
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "fp16": args.fp16,
        "canonical_top_k": args.canonical_top_k,
        "canonical_batch_size": args.canonical_batch_size,
    }
    if metadata_path.is_file():
        with metadata_path.open("r", encoding="utf-8") as handle:
            previous_metadata = json.load(handle)
        if previous_metadata.get("sources") != source_metadata:
            raise ValueError(
                "output directory already belongs to different checkpoints"
            )
    atomic_write_json(metadata_path, metadata)

    print("Loading source checkpoints...", flush=True)
    state_dicts = [_load_state_dict(path) for path in source_paths]
    weighted_average_state_dicts(
        state_dicts,
        weights=(1.0 / 3.0,) * 3,
    )

    with Path(args.gloss_vocab_path).open("r", encoding="utf-8") as handle:
        gloss_vocab = json.load(handle)["vocab"]
    id_to_gloss = {value: key for key, value in gloss_vocab.items()}

    dataset = CSLTDataset(
        global_index_path=args.global_index_path,
        subset="dev",
        in_channels=3,
        skeleton_dir=args.skeleton_dir,
        expected_num_points=42,
        load_teacher=False,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=cslt_collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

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
        temporal_adapter_type="legacy",
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    print(
        f"Loaded {len(dataset)} dev samples; device={device}; "
        f"batch_size={args.batch_size}",
        flush=True,
    )

    previous_results = []
    if results_path.is_file():
        with results_path.open("r", encoding="utf-8") as handle:
            previous_results = json.load(handle).get("results", [])
        print(
            f"Resuming {len(previous_results)} completed candidates",
            flush=True,
        )

    current_phase = "coarse"

    def evaluate_with_loader(candidate_state, loader):
        started = time.perf_counter()
        model.load_state_dict(candidate_state, strict=True)
        metrics = evaluate_model(
            model=model,
            dataloader=loader,
            device=device,
            id_to_gloss=id_to_gloss,
            fp16=args.fp16,
            show_progress=False,
            description="Soup dev",
            decoder="greedy",
            skeleton_layout="hand42",
        )
        metrics["seconds"] = time.perf_counter() - started
        return metrics

    def evaluate(candidate_state, weights):
        return evaluate_with_loader(candidate_state, dataloader)

    def record_result(record, results, improved):
        record["phase"] = current_phase
        atomic_write_json(
            results_path,
            {
                "sources": source_metadata,
                "results": results,
            },
        )
        marker = " BEST" if improved else ""
        print(
            f"[{len(results):03d}] {current_phase:6s} "
            f"L/H/A={record['weights']} "
            f"WER={record['wer']:.4f}% "
            f"({record['seconds']:.1f}s){marker}",
            flush=True,
        )
        if improved:
            best_state = weighted_average_state_dicts(
                state_dicts,
                record["weights"],
            )
            temporary_path = best_path.with_suffix(".pt.tmp")
            torch.save(best_state, temporary_path)
            os.replace(temporary_path, best_path)
            atomic_write_json(
                best_metrics_path,
                {
                    "weights": dict(zip(names, record["weights"])),
                    "wer": record["wer"],
                    "bleu_4": record["bleu_4"],
                    "rouge_l": record["rouge_l"],
                    "phase": current_phase,
                },
            )

    seeded = [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.46, 0.34, 0.20),
    ]
    coarse_candidates = list(
        dict.fromkeys(
            seeded
            + generate_simplex_grid(
                step=args.coarse_step,
                dimensions=3,
            )
        )
    )
    print(
        f"Coarse phase: {len(coarse_candidates)} candidates",
        flush=True,
    )
    all_results, coarse_best = search_candidates(
        state_dicts=state_dicts,
        candidates=coarse_candidates,
        evaluate_fn=evaluate,
        previous_results=previous_results,
        on_result=record_result,
    )

    current_phase = "fine"
    fine_candidates = generate_local_simplex_grid(
        center=coarse_best["weights"],
        step=args.fine_step,
        radius=args.fine_radius,
    )
    print(
        f"Fine phase around {coarse_best['weights']}: "
        f"{len(fine_candidates)} candidates",
        flush=True,
    )
    all_results, final_best = search_candidates(
        state_dicts=state_dicts,
        candidates=fine_candidates,
        evaluate_fn=evaluate,
        previous_results=all_results,
        on_result=record_result,
    )

    if args.canonical_top_k:
        if args.canonical_batch_size == args.batch_size:
            canonical_loader = dataloader
        else:
            canonical_loader = DataLoader(
                dataset,
                batch_size=args.canonical_batch_size,
                shuffle=False,
                collate_fn=cslt_collate_fn,
                num_workers=args.num_workers,
                pin_memory=True,
                persistent_workers=args.num_workers > 0,
            )
        top_results = sorted(
            all_results,
            key=lambda record: record["wer"],
        )[:args.canonical_top_k]
        canonical_results = []
        print(
            f"Canonical recheck: top {len(top_results)} candidates "
            f"with batch_size={args.canonical_batch_size}",
            flush=True,
        )
        for index, search_record in enumerate(top_results, start=1):
            candidate_state = weighted_average_state_dicts(
                state_dicts,
                search_record["weights"],
            )
            metrics = evaluate_with_loader(
                candidate_state,
                canonical_loader,
            )
            canonical_record = {
                "weights": search_record["weights"],
                "search_wer": search_record["wer"],
                **metrics,
            }
            canonical_results.append(canonical_record)
            print(
                f"[{index:02d}/{len(top_results):02d}] canonical "
                f"L/H/A={canonical_record['weights']} "
                f"WER={canonical_record['wer']:.4f}%",
                flush=True,
            )
        canonical_results.sort(key=lambda record: record["wer"])
        atomic_write_json(
            output_dir / "canonical_recheck_results.json",
            {"results": canonical_results},
        )
        final_best = canonical_results[0]

    final_state = weighted_average_state_dicts(
        state_dicts,
        final_best["weights"],
    )
    temporary_path = best_path.with_suffix(".pt.tmp")
    torch.save(final_state, temporary_path)
    os.replace(temporary_path, best_path)
    final_metrics = {
        "weights": dict(zip(names, final_best["weights"])),
        "wer": final_best["wer"],
        "bleu_4": final_best["bleu_4"],
        "rouge_l": final_best["rouge_l"],
        "evaluated_candidates": len(all_results),
    }
    if args.canonical_top_k:
        final_metrics.update(
            {
                "canonical_batch_size": args.canonical_batch_size,
                "canonical_top_k_rechecked": len(canonical_results),
                "search_wer": final_best["search_wer"],
            }
        )
    else:
        final_metrics["phase"] = final_best.get("phase")
    atomic_write_json(best_metrics_path, final_metrics)
    print(
        "Search complete: "
        f"weights={final_best['weights']}, "
        f"WER={final_best['wer']:.4f}%",
        flush=True,
    )
    print(f"Saved best checkpoint: {best_path}", flush=True)


if __name__ == "__main__":
    main()
