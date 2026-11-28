#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage D4 Wide-Boundary Strict Nested 2-Fold OOF Ensemble & D2-v2 Beam-24 Probe.

Expands D2-v2 (Conformer-lite, 35.31% single) ensemble weight from [0.20..0.30] up to
[0.35..0.60] and blank_bias from [-0.40..-0.20] down to [-0.65..-0.35], evaluating:
  1. D2-v2 single model at beam=24 (pure acoustic + Neural Gloss LM 2-fold OOF).
  2. Full zero-leakage nested 2-fold OOF across wide-boundary 3/4/5-model ensembles
     (Tier 1 Pure Acoustic beam=24, Tier 2 + Neural Gloss LM MAP).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluation.evaluate_cslt_generalization_gap import paired_bootstrap_wer_diff
from scripts.train.train_neural_gloss_lm import (
    build_logprob_ensemble,
    cache_dev_logits,
    load_neural_lm,
)
from src.common.teacher_cache import atomic_write_json
from src.student_model.evaluate_cslt import calibrate_ctc_logits
from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_nbest_decode
from src.student_model.evaluation.cslt_metrics import calculate_wer
from src.student_model.evaluation.error_analysis import (
    compare_predictions,
    sentence_errors,
    summarize_errors,
)
from src.student_model.evaluation.neural_gloss_lm import rescore_nbest_hypotheses

E0_CKPT = PROJECT_ROOT / "work_dir/CSL/local_gloss_20261113/local/best_model_by_dev_wer.pt"
E0_PREDS = PROJECT_ROOT / "work_dir/CSL/local_gloss_20261113/local/dev_predictions_epoch_6.json"
E2_CKPT = PROJECT_ROOT / "work_dir/CSL/e2_bilstm_vac_seed42_20261123_lowram/best_model_by_dev_wer.pt"
STAGE_C_S42_CKPT = PROJECT_ROOT / "work_dir/CSL/stage_c_hybrid_kd_seed42_20261126_lowram/best_model_by_dev_wer.pt"
STAGE_C_S42_PREDS = PROJECT_ROOT / "output/stage_c_eval_seed42_20261126_lowram/dev_predictions_calibrated_grid_best.json"
D2V2_CKPT = PROJECT_ROOT / "work_dir/CSL/stage_d2v2_conformer_seed42_20261127_v2_lowram/best_model_by_dev_wer.pt"
D2V2_CAL_PREDS = PROJECT_ROOT / "output/stage_d2v2_conformer_eval_20261127_v2_lowram/dev_predictions_calibrated_grid_best.json"
D3_CKPT = PROJECT_ROOT / "work_dir/CSL/stage_d3_stage_c_seed123_20261127_v2_lowram/best_model_by_dev_wer.pt"
LM_CKPT = PROJECT_ROOT / "work_dir/CSL/stage_d1_neural_gloss_lm_20261127_lowram/best_neural_gloss_lm.pt"

SKELETONS77_DIR = PROJECT_ROOT / "processed/csl_daily/skeletons77"
GLOBAL_INDEX = PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json"
VOCAB_PATH = PROJECT_ROOT / "data/csl_daily/vocabularies/gloss_vocab.json"
OUT_DIR = PROJECT_ROOT / "output/stage_d4_wide_nested_oof_20261128"


def decode_and_score_pool_entry(
    *,
    cfg_id: str,
    ens_items: list[dict],
    weights: list[float],
    temps: list[float],
    blank_bias: float,
    lm,
    device: torch.device,
    allowed: set[int],
    refs: list[list[int]],
    fold0: list[int],
    fold1: list[int],
) -> dict:
    nbests = []
    flat_seqs = []
    offsets = []
    for it in ens_items:
        cal = calibrate_ctc_logits(it["logits"], blank_id=2004, temperature=1.0, blank_bias=blank_bias)
        nb = ctc_prefix_beam_nbest_decode(
            cal,
            blank_id=2004,
            beam_width=24,
            nbest_size=24,
            token_top_k=15,
            allowed_token_ids=allowed,
        )
        nbests.append(nb)
        s_idx = len(flat_seqs)
        for cand in nb:
            flat_seqs.append(cand["tokens"])
        offsets.append((s_idx, len(flat_seqs)))

    flat_lm = []
    for s in range(0, len(flat_seqs), 512):
        flat_lm.extend(lm.score_sequences(flat_seqs[s : s + 512], device))
    lm_scores = [flat_lm[a:b] for a, b in offsets]

    ac_hyps = [nb[0]["tokens"] for nb in nbests]
    oracle_hyps = [min(nb, key=lambda c: calculate_wer([r], [c["tokens"]]))["tokens"] for r, nb in zip(refs, nbests)]
    ac_wer_f0 = float(calculate_wer([refs[i] for i in fold0], [ac_hyps[i] for i in fold0]))
    ac_wer_f1 = float(calculate_wer([refs[i] for i in fold1], [ac_hyps[i] for i in fold1]))
    ac_wer_all = float(calculate_wer(refs, ac_hyps))
    oracle_wer = float(calculate_wer(refs, oracle_hyps))
    print(
        f"[Wide Pool] {cfg_id:24s} b={blank_bias:+.2f} | ac_all={ac_wer_all:.4f}% "
        f"(f0={ac_wer_f0:.4f}%, f1={ac_wer_f1:.4f}%) | oracle@24={oracle_wer:.4f}%",
        flush=True,
    )
    return {
        "cfg_id": cfg_id,
        "weights": weights,
        "temps": temps,
        "blank_bias": blank_bias,
        "nbests": nbests,
        "lm_scores": lm_scores,
        "ac_hyps": ac_hyps,
        "ac_wer_f0": ac_wer_f0,
        "ac_wer_f1": ac_wer_f1,
        "ac_wer_all": ac_wer_all,
        "oracle_wer": oracle_wer,
    }


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.75)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))["vocab"]
    id_to_gloss = {v: k for k, v in vocab.items()}
    allowed = {tid for tid in id_to_gloss if tid >= 4}
    e0_rows = json.loads(E0_PREDS.read_text(encoding="utf-8"))
    sc_rows = json.loads(STAGE_C_S42_PREDS.read_text(encoding="utf-8"))
    d2_cal_rows = json.loads(D2V2_CAL_PREDS.read_text(encoding="utf-8"))

    print("[Wide D4] Caching Dev-1077 logits for 5 models...", flush=True)
    d2_items = cache_dev_logits(D2V2_CKPT, "holistic77", str(SKELETONS77_DIR), GLOBAL_INDEX, device)
    sc42_items = cache_dev_logits(STAGE_C_S42_CKPT, "holistic77", str(SKELETONS77_DIR), GLOBAL_INDEX, device)
    d3_items = cache_dev_logits(D3_CKPT, "holistic77", str(SKELETONS77_DIR), GLOBAL_INDEX, device)
    e2_items = cache_dev_logits(E2_CKPT, "hand42", None, GLOBAL_INDEX, device)
    e0_items = cache_dev_logits(E0_CKPT, "hand42", None, GLOBAL_INDEX, device)
    lm = load_neural_lm(LM_CKPT, device)

    n_samples = len(d2_items)
    refs = [it["ref_ids"] for it in d2_items]
    fold0 = [i for i in range(n_samples) if i % 2 == 0]
    fold1 = [i for i in range(n_samples) if i % 2 == 1]

    lm_weights = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)
    word_bonuses = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2)

    def run_nested_oof_over_pool(pool_entries: list[dict], tag: str) -> dict:
        # Tier 1: Pure Acoustic Nested 2-Fold OOF
        best_ac_f0 = min(pool_entries, key=lambda e: e["ac_wer_f0"])
        best_ac_f1 = min(pool_entries, key=lambda e: e["ac_wer_f1"])
        oof_ac_hyps = [None] * n_samples
        for i in fold1:
            oof_ac_hyps[i] = best_ac_f0["ac_hyps"][i]
        for i in fold0:
            oof_ac_hyps[i] = best_ac_f1["ac_hyps"][i]
        oof_ac_rows = [sentence_errors(it["vid"], it["ref_ids"], h, id_to_gloss, it["input_len"]) for it, h in zip(d2_items, oof_ac_hyps)]
        oof_ac_summary = summarize_errors(oof_ac_rows)

        # Tier 2: Joint Nested 2-Fold OOF + Neural Gloss LM MAP
        def fit_map_on_fold(train_idx: list[int]) -> dict:
            r_tr = [refs[i] for i in train_idx]
            best = None
            for entry in pool_entries:
                nbs = entry["nbests"]
                lms = entry["lm_scores"]
                for lmw in lm_weights:
                    for wb in word_bonuses:
                        hyps = [
                            rescore_nbest_hypotheses(nbs[i], lms[i], lm_weight=lmw, word_bonus=wb)
                            for i in train_idx
                        ]
                        w = float(calculate_wer(r_tr, hyps))
                        if best is None or w < best["fit_wer"]:
                            best = {
                                "entry": entry,
                                "cfg_id": entry["cfg_id"],
                                "weights": entry["weights"],
                                "blank_bias": entry["blank_bias"],
                                "lm_weight": lmw,
                                "word_bonus": wb,
                                "fit_wer": w,
                            }
            return best

        fit_f0 = fit_map_on_fold(fold0)
        fit_f1 = fit_map_on_fold(fold1)
        oof_map_hyps = [None] * n_samples
        for i in fold1:
            oof_map_hyps[i] = rescore_nbest_hypotheses(
                fit_f0["entry"]["nbests"][i], fit_f0["entry"]["lm_scores"][i],
                lm_weight=fit_f0["lm_weight"], word_bonus=fit_f0["word_bonus"],
            )
        for i in fold0:
            oof_map_hyps[i] = rescore_nbest_hypotheses(
                fit_f1["entry"]["nbests"][i], fit_f1["entry"]["lm_scores"][i],
                lm_weight=fit_f1["lm_weight"], word_bonus=fit_f1["word_bonus"],
            )
        oof_map_rows = [sentence_errors(it["vid"], it["ref_ids"], h, id_to_gloss, it["input_len"]) for it, h in zip(d2_items, oof_map_hyps)]
        oof_map_summary = summarize_errors(oof_map_rows)

        # Also log best in-sample full-Dev purely for transparency (clearly separated from OOF!)
        best_ac_full = min(pool_entries, key=lambda e: e["ac_wer_all"])
        print(
            f"\n[{tag} STRICT NESTED 2-FOLD OOF]\n"
            f"  Tier 1 Pure Acoustic (beam=24): {oof_ac_summary['wer']:.4f}% "
            f"(err={oof_ac_summary['errors']} S={oof_ac_summary['substitutions']} D={oof_ac_summary['deletions']} I={oof_ac_summary['insertions']})\n"
            f"  Tier 2 + Neural LM MAP:         {oof_map_summary['wer']:.4f}% "
            f"(err={oof_map_summary['errors']} S={oof_map_summary['substitutions']} D={oof_map_summary['deletions']} I={oof_map_summary['insertions']})\n"
            f"  (Ref in-sample best pure ac:    {best_ac_full['cfg_id']} b={best_ac_full['blank_bias']:+.2f} -> {best_ac_full['ac_wer_all']:.4f}%)\n",
            flush=True,
        )
        return {
            "oof_ac_rows": oof_ac_rows,
            "oof_map_rows": oof_map_rows,
            "tier1_nested_oof_pure_acoustic_beam24": {
                "fold0_fit_for_fold1": {"cfg_id": best_ac_f0["cfg_id"], "blank_bias": best_ac_f0["blank_bias"], "fit_wer": best_ac_f0["ac_wer_f0"]},
                "fold1_fit_for_fold0": {"cfg_id": best_ac_f1["cfg_id"], "blank_bias": best_ac_f1["blank_bias"], "fit_wer": best_ac_f1["ac_wer_f1"]},
                "summary": oof_ac_summary,
                "bootstrap_vs_e0": paired_bootstrap_wer_diff(e0_rows, oof_ac_rows, seed=42),
                "bootstrap_vs_stage_c": paired_bootstrap_wer_diff(sc_rows, oof_ac_rows, seed=42),
                "bootstrap_vs_d2v2_single": paired_bootstrap_wer_diff(d2_cal_rows, oof_ac_rows, seed=42),
            },
            "tier2_nested_oof_neural_lm_map": {
                "fold0_fit_for_fold1": {k: v for k, v in fit_f0.items() if k != "entry"},
                "fold1_fit_for_fold0": {k: v for k, v in fit_f1.items() if k != "entry"},
                "summary": oof_map_summary,
                "paired_vs_d2v2_single": compare_predictions(d2_cal_rows, oof_map_rows),
                "bootstrap_vs_e0": paired_bootstrap_wer_diff(e0_rows, oof_map_rows, seed=42),
                "bootstrap_vs_stage_c": paired_bootstrap_wer_diff(sc_rows, oof_map_rows, seed=42),
                "bootstrap_vs_d2v2_single": paired_bootstrap_wer_diff(d2_cal_rows, oof_map_rows, seed=42),
                "bootstrap_vs_tier1_acoustic": paired_bootstrap_wer_diff(oof_ac_rows, oof_map_rows, seed=42),
            },
            "in_sample_best_pure_acoustic": {
                "cfg_id": best_ac_full["cfg_id"],
                "weights": best_ac_full["weights"],
                "blank_bias": best_ac_full["blank_bias"],
                "ac_wer_all": best_ac_full["ac_wer_all"],
                "oracle_wer": best_ac_full["oracle_wer"],
            },
        }

    # ── Part 1: D2-v2 Single Model beam=24 + Neural Gloss LM 2-Fold OOF ──
    print("\n--- Part 1: D2-v2 Single Model (beam=24) ---", flush=True)
    d2_single_ens = build_logprob_ensemble([d2_items], [1.0], [1.8])
    single_pool = [
        decode_and_score_pool_entry(
            cfg_id="d2v2_single_T1.8",
            ens_items=d2_single_ens,
            weights=[1.0],
            temps=[1.8],
            blank_bias=b,
            lm=lm,
            device=device,
            allowed=allowed,
            refs=refs,
            fold0=fold0,
            fold1=fold1,
        )
        for b in (-0.40, -0.30, -0.20)
    ]
    single_res = run_nested_oof_over_pool(single_pool, "D2-v2 SINGLE")
    atomic_write_json(OUT_DIR / "d2v2_single_beam24_oof_ac_predictions.json", single_res.pop("oof_ac_rows"))
    atomic_write_json(OUT_DIR / "d2v2_single_beam24_oof_lm_predictions.json", single_res.pop("oof_map_rows"))

    # ── Part 2: Wide-Boundary Heterogeneous Ensembles (D2-v2 weight 0.35..0.60, b=-0.65..-0.40) ──
    print("\n--- Part 2: Wide-Boundary Heterogeneous Ensembles (beam=24) ---", flush=True)
    # Order inside items: [d2, sc42, d3, e2, e0]
    candidate_specs = [
        ("tri3_d2_50_sc_30_e0_20", [d2_items, sc42_items, e0_items], [1.8, 1.9, 1.0], [0.50, 0.30, 0.20]),
        ("tri3_d2_55_sc_25_e0_20", [d2_items, sc42_items, e0_items], [1.8, 1.9, 1.0], [0.55, 0.25, 0.20]),
        ("tri3_d2_60_sc_20_e0_20", [d2_items, sc42_items, e0_items], [1.8, 1.9, 1.0], [0.60, 0.20, 0.20]),
        ("div4_d2_40_20_20_e0_20", [d2_items, sc42_items, d3_items, e0_items], [1.8, 1.9, 1.9, 1.0], [0.40, 0.20, 0.20, 0.20]),
        ("div4_d2_45_20_15_e0_20", [d2_items, sc42_items, d3_items, e0_items], [1.8, 1.9, 1.9, 1.0], [0.45, 0.20, 0.15, 0.20]),
        ("div4_d2_50_15_15_e0_20", [d2_items, sc42_items, d3_items, e0_items], [1.8, 1.9, 1.9, 1.0], [0.50, 0.15, 0.15, 0.20]),
        ("div4_d2_55_15_15_e0_15", [d2_items, sc42_items, d3_items, e0_items], [1.8, 1.9, 1.9, 1.0], [0.55, 0.15, 0.15, 0.15]),
        ("div5_d2_40_15_15_10_20", [d2_items, sc42_items, d3_items, e2_items, e0_items], [1.8, 1.9, 1.9, 1.8, 1.0], [0.40, 0.15, 0.15, 0.10, 0.20]),
        ("div5_d2_45_15_15_05_20", [d2_items, sc42_items, d3_items, e2_items, e0_items], [1.8, 1.9, 1.9, 1.8, 1.0], [0.45, 0.15, 0.15, 0.05, 0.20]),
        ("div5_d2_50_15_15_05_15", [d2_items, sc42_items, d3_items, e2_items, e0_items], [1.8, 1.9, 1.9, 1.8, 1.0], [0.50, 0.15, 0.15, 0.05, 0.15]),
    ]
    bias_grid = (-0.65, -0.55, -0.45)

    ens_pool = []
    for cfg_id, item_list, temps, ws in candidate_specs:
        ens_items = build_logprob_ensemble(item_list, ws, temps)
        for bias in bias_grid:
            ens_pool.append(
                decode_and_score_pool_entry(
                    cfg_id=cfg_id,
                    ens_items=ens_items,
                    weights=ws,
                    temps=temps,
                    blank_bias=bias,
                    lm=lm,
                    device=device,
                    allowed=allowed,
                    refs=refs,
                    fold0=fold0,
                    fold1=fold1,
                )
            )

    ens_res = run_nested_oof_over_pool(ens_pool, "WIDE ENSEMBLE")
    atomic_write_json(OUT_DIR / "wide_ens_nested_oof_ac_predictions.json", ens_res.pop("oof_ac_rows"))
    atomic_write_json(OUT_DIR / "wide_ens_nested_oof_lm_predictions.json", ens_res.pop("oof_map_rows"))

    summary = {
        "evaluation_protocol": "strict_nested_2fold_oof_zero_dev_leakage",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "d2v2_single_beam24": single_res,
        "wide_ensemble_beam24": ens_res,
        "wide_pool_records": [
            {
                "cfg_id": e["cfg_id"],
                "weights": e["weights"],
                "blank_bias": e["blank_bias"],
                "ac_wer_all": e["ac_wer_all"],
                "ac_wer_f0": e["ac_wer_f0"],
                "ac_wer_f1": e["ac_wer_f1"],
                "oracle_wer": e["oracle_wer"],
            }
            for e in ens_pool
        ],
    }
    atomic_write_json(OUT_DIR / "summary.json", summary)
    print(f"\n[DONE] Saved full report to {OUT_DIR / 'summary.json'} in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
