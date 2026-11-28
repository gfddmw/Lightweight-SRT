#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fast fine-grained calibration (Stage C high-deletion sweep) + heterogeneous ensemble probe."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.common.teacher_cache import atomic_write_json
from src.student_model.evaluate_cslt import calibrate_ctc_logits, prepare_evaluation_input
from src.student_model.evaluation.ctc_decoder import KneserNeyLanguageModel, ctc_prefix_beam_decode
from src.student_model.evaluation.cslt_metrics import calculate_wer
from src.student_model.evaluation.error_analysis import compare_predictions, sentence_errors, summarize_errors
from scripts.evaluation.evaluate_cslt_generalization_gap import (
    load_student_from_checkpoint,
    paired_bootstrap_wer_diff,
)


@torch.no_grad()
def cache_dev_logits(ckpt_path: Path, skeleton_layout: str, skeleton_dir: str | None, global_index_path: Path, device):
    expected_points = 77 if skeleton_layout == "holistic77" else 42
    ds = CSLTDataset(
        global_index_path=str(global_index_path),
        subset="dev",
        in_channels=3,
        skeleton_dir=skeleton_dir,
        expected_num_points=expected_points,
        load_teacher=False,
        cache_limit=0,
    )
    loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=cslt_collate_fn, num_workers=0)
    model, _, _ = load_student_from_checkpoint(ckpt_path, skeleton_layout=skeleton_layout)
    model.to(device).eval()

    out = []
    for batch in loader:
        joints, bones, motion, input_lengths, gloss_ids, gloss_lengths = prepare_evaluation_input(
            batch, device, skeleton_layout=skeleton_layout
        )
        output_lengths = (input_lengths - 1) // 4 + 1
        if getattr(model, "supports_output_lengths", False):
            logits = model(joints=joints, bones=bones, motion=motion, output_lengths=output_lengths)["ctc_logits"]
        else:
            logits = model(joints=joints, bones=bones, motion=motion)["ctc_logits"]
        logits_cpu = logits.detach().float().cpu()
        for i in range(logits_cpu.size(0)):
            vt = int(output_lengths[i].item())
            gl = int(gloss_lengths[i].item())
            out.append({
                "vid": batch["vids"][i],
                "logits": logits_cpu[i, :vt].clone(),
                "ref_ids": gloss_ids[i, :gl].tolist(),
                "input_len": int(input_lengths[i].item()),
            })
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def fast_eval_grid_point(items, *, temp=1.0, bias=0.0, lm=None, lm_weight=0.0, word_bonus=0.0, allowed=None):
    refs = []
    hyps = []
    for it in items:
        cal = calibrate_ctc_logits(it["logits"], blank_id=2004, temperature=temp, blank_bias=bias)
        pred = ctc_prefix_beam_decode(
            cal, blank_id=2004, beam_width=10, token_top_k=12,
            allowed_token_ids=allowed, language_model=lm,
            lm_weight=lm_weight, word_bonus=word_bonus,
        )
        refs.append(it["ref_ids"])
        hyps.append(pred)
    return float(calculate_wer(refs, hyps)), hyps


def full_rows_from_hyps(items, hyps, id_to_gloss):
    rows = [
        sentence_errors(it["vid"], it["ref_ids"], pred, id_to_gloss, it["input_len"])
        for it, pred in zip(items, hyps)
    ]
    return summarize_errors(rows), rows


def build_logprob_ensemble(list_of_items, weights, temps):
    """Weighted combination of temperature-scaled frame log-probabilities."""
    n = len(list_of_items[0])
    w_sum = sum(weights)
    ws = [w / w_sum for w in weights]
    combined = []
    for idx in range(n):
        vid = list_of_items[0][idx]["vid"]
        t_len = list_of_items[0][idx]["logits"].shape[0]
        acc = None
        for m_idx, items in enumerate(list_of_items):
            assert items[idx]["vid"] == vid and items[idx]["logits"].shape[0] == t_len
            lp = torch.log_softmax(items[idx]["logits"] / temps[m_idx], dim=-1)
            acc = ws[m_idx] * lp if acc is None else acc + ws[m_idx] * lp
        combined.append({
            "vid": vid,
            "logits": acc,
            "ref_ids": list_of_items[0][idx]["ref_ids"],
            "input_len": list_of_items[0][idx]["input_len"],
        })
    return combined


def main():
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.75)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = PROJECT_ROOT / "output/stage_c_cal_and_ensemble_20261127"
    out_dir.mkdir(parents=True, exist_ok=True)
    gi_path = PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json"
    vocab = json.loads((PROJECT_ROOT / "data/csl_daily/vocabularies/gloss_vocab.json").read_text(encoding="utf-8"))["vocab"]
    id_to_gloss = {v: k for k, v in vocab.items()}
    allowed = {tid for tid in id_to_gloss if tid >= 4}

    lm_3g = KneserNeyLanguageModel.from_dict(
        json.loads((PROJECT_ROOT / "output/stage_a_eval_20261125/train_3gram_ikn_lm.json").read_text(encoding="utf-8"))
    )
    e0_rows = json.loads((PROJECT_ROOT / "work_dir/CSL/local_gloss_20261113/local/dev_predictions_epoch_6.json").read_text(encoding="utf-8"))
    e2_rows = json.loads((PROJECT_ROOT / "output/e2_bilstm_vac_eval_20261123_lowram/dev_predictions_calibrated_grid_best.json").read_text(encoding="utf-8"))
    sc_t2_rows = json.loads((PROJECT_ROOT / "output/stage_c_eval_seed42_20261126_lowram/dev_predictions_calibrated_grid_best.json").read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    print("[Probe] Caching Dev-1077 FP32 logits for Stage C (holistic77), E2 (hand42 BiLSTM), and E0 (hand42 Conv)...", flush=True)
    sc_items = cache_dev_logits(
        PROJECT_ROOT / "work_dir/CSL/stage_c_hybrid_kd_seed42_20261126_lowram/best_model_by_dev_wer.pt",
        "holistic77", str(PROJECT_ROOT / "processed/csl_daily/skeletons77"), gi_path, device,
    )
    e2_items = cache_dev_logits(
        PROJECT_ROOT / "work_dir/CSL/e2_bilstm_vac_seed42_20261123_lowram/best_model_by_dev_wer.pt",
        "hand42", None, gi_path, device,
    )
    e0_items = cache_dev_logits(
        PROJECT_ROOT / "work_dir/CSL/local_gloss_20261113/local/best_model_by_dev_wer.pt",
        "hand42", None, gi_path, device,
    )
    print(f"[Probe] Cached all 3 models in {time.perf_counter() - t0:.1f}s!", flush=True)

    # 1. Stage C extended pure-acoustic calibration grid (wider negative blank_bias & higher temp for D=1081 >> I=148)
    print("\n[1] Stage C Single-Model Extended Pure-Acoustic Grid...", flush=True)
    sc_ac_best = None
    sc_ac_grid = []
    for temp in [1.7, 1.9, 2.1, 2.3, 2.5]:
        for bias in [-0.70, -0.50, -0.35, -0.20, -0.10, 0.0]:
            wer, hyps = fast_eval_grid_point(sc_items, temp=temp, bias=bias, allowed=allowed)
            sc_ac_grid.append({"T": temp, "b": bias, "wer": wer})
            if sc_ac_best is None or wer < sc_ac_best["wer"]:
                sc_ac_best = {"T": temp, "b": bias, "wer": wer, "hyps": hyps}
    sc_ac_sum, sc_ac_rows = full_rows_from_hyps(sc_items, sc_ac_best["hyps"], id_to_gloss)
    print(f"  Stage C Best Acoustic: T={sc_ac_best['T']} b={sc_ac_best['b']} -> WER={sc_ac_sum['wer']:.4f}% (err={sc_ac_sum['errors']} S={sc_ac_sum['substitutions']} D={sc_ac_sum['deletions']} I={sc_ac_sum['insertions']})", flush=True)

    # 2. Stage C Single-Model + 3-gram IKN LM grid (testing higher word_bonus to balance D >> I!)
    print("\n[2] Stage C Single-Model + Train 3-gram IKN LM Grid...", flush=True)
    sc_lm_best = None
    sc_lm_grid = []
    for lmw in [0.05, 0.10, 0.15, 0.20]:
        for wb in [0.6, 1.0, 1.4, 1.8, 2.2]:
            wer, hyps = fast_eval_grid_point(
                sc_items, temp=sc_ac_best["T"], bias=sc_ac_best["b"],
                lm=lm_3g, lm_weight=lmw, word_bonus=wb, allowed=allowed,
            )
            sc_lm_grid.append({"T": sc_ac_best["T"], "b": sc_ac_best["b"], "lm_weight": lmw, "word_bonus": wb, "wer": wer})
            if sc_lm_best is None or wer < sc_lm_best["wer"]:
                sc_lm_best = {"T": sc_ac_best["T"], "b": sc_ac_best["b"], "lm_weight": lmw, "word_bonus": wb, "wer": wer, "hyps": hyps}
    sc_lm_sum, sc_lm_rows = full_rows_from_hyps(sc_items, sc_lm_best["hyps"], id_to_gloss)
    atomic_write_json(out_dir / "dev_predictions_stage_c_best_lm.json", sc_lm_rows)
    print(f"  Stage C Best + 3-gram LM: { {k: v for k, v in sc_lm_best.items() if k != 'hyps'} } -> WER={sc_lm_sum['wer']:.4f}% (err={sc_lm_sum['errors']} S={sc_lm_sum['substitutions']} D={sc_lm_sum['deletions']} I={sc_lm_sum['insertions']})", flush=True)

    # 3. 2-Model Heterogeneous Ensemble: Stage C (holistic77) + E2 (hand42 BiLSTM)
    print("\n[3] 2-Model Heterogeneous Ensemble (Stage C holistic77 + E2 hand42)...", flush=True)
    ens2_best = None
    for wc in [0.50, 0.60, 0.70]:
        ens_items = build_logprob_ensemble([sc_items, e2_items], [wc, 1.0 - wc], [sc_ac_best["T"], 1.8])
        for bias in [-0.30, -0.15, -0.05, 0.0, 0.05]:
            wer, hyps = fast_eval_grid_point(ens_items, temp=1.0, bias=bias, allowed=allowed)
            if ens2_best is None or wer < ens2_best["wer"]:
                ens2_best = {"weights": [wc, round(1.0 - wc, 2)], "bias": bias, "wer": wer, "hyps": hyps, "items": ens_items}
    ens2_sum, ens2_rows = full_rows_from_hyps(ens2_best["items"], ens2_best["hyps"], id_to_gloss)
    print(f"  2-Model Ens (StageC+E2) Acoustic: w={ens2_best['weights']} b={ens2_best['bias']} -> WER={ens2_sum['wer']:.4f}% (err={ens2_sum['errors']} S={ens2_sum['substitutions']} D={ens2_sum['deletions']} I={ens2_sum['insertions']})", flush=True)

    # 4. 3-Model Heterogeneous Ensemble: Stage C (holistic77 BiLSTM+geom_asym) + E2 (hand42 BiLSTM) + E0 (hand42 Conv)
    print("\n[4] 3-Model Heterogeneous Ensemble (Stage C + E2 + E0)...", flush=True)
    ens3_best = None
    for w_triple in [(0.55, 0.25, 0.20), (0.50, 0.25, 0.25), (0.60, 0.20, 0.20), (0.45, 0.30, 0.25)]:
        ens_items = build_logprob_ensemble([sc_items, e2_items, e0_items], list(w_triple), [sc_ac_best["T"], 1.8, 1.9])
        for bias in [-0.30, -0.15, -0.05, 0.0, 0.05]:
            wer, hyps = fast_eval_grid_point(ens_items, temp=1.0, bias=bias, allowed=allowed)
            if ens3_best is None or wer < ens3_best["wer"]:
                ens3_best = {"weights": list(w_triple), "bias": bias, "wer": wer, "hyps": hyps, "items": ens_items}
    ens3_sum, ens3_rows = full_rows_from_hyps(ens3_best["items"], ens3_best["hyps"], id_to_gloss)
    atomic_write_json(out_dir / "dev_predictions_ens3_acoustic.json", ens3_rows)
    print(f"  3-Model Ens (StageC+E2+E0) Acoustic: w={ens3_best['weights']} b={ens3_best['bias']} -> WER={ens3_sum['wer']:.4f}% (err={ens3_sum['errors']} S={ens3_sum['substitutions']} D={ens3_sum['deletions']} I={ens3_sum['insertions']})", flush=True)

    # 5. Best Ensemble (compare ens2 vs ens3) + Train 3-gram IKN LM
    best_ens = ens3_best if ens3_best["wer"] <= ens2_best["wer"] else ens2_best
    best_ens_name = "ens3_stageC_e2_e0" if ens3_best["wer"] <= ens2_best["wer"] else "ens2_stageC_e2"
    print(f"\n[5] {best_ens_name} + Train 3-gram IKN LM Grid...", flush=True)
    ens_lm_best = None
    for lmw in [0.05, 0.10, 0.15, 0.20]:
        for wb in [0.4, 0.8, 1.2, 1.6]:
            wer, hyps = fast_eval_grid_point(
                best_ens["items"], temp=1.0, bias=best_ens["bias"],
                lm=lm_3g, lm_weight=lmw, word_bonus=wb, allowed=allowed,
            )
            if ens_lm_best is None or wer < ens_lm_best["wer"]:
                ens_lm_best = {"bias": best_ens["bias"], "lm_weight": lmw, "word_bonus": wb, "wer": wer, "hyps": hyps}
    ens_lm_sum, ens_lm_rows = full_rows_from_hyps(best_ens["items"], ens_lm_best["hyps"], id_to_gloss)
    atomic_write_json(out_dir / f"dev_predictions_{best_ens_name}_3gram_lm.json", ens_lm_rows)
    print(f"  {best_ens_name} + 3-gram LM: { {k: v for k, v in ens_lm_best.items() if k != 'hyps'} } -> WER={ens_lm_sum['wer']:.4f}% (err={ens_lm_sum['errors']} S={ens_lm_sum['substitutions']} D={ens_lm_sum['deletions']} I={ens_lm_sum['insertions']})", flush=True)

    report = {
        "stage_c_single_extended_acoustic": {
            "config": {"temperature": sc_ac_best["T"], "blank_bias": sc_ac_best["b"]},
            "wer": sc_ac_sum["wer"],
            "errors": sc_ac_sum["errors"],
            "S": sc_ac_sum["substitutions"],
            "D": sc_ac_sum["deletions"],
            "I": sc_ac_sum["insertions"],
            "bootstrap_vs_e2": paired_bootstrap_wer_diff(e2_rows, sc_ac_rows),
            "bootstrap_vs_e0": paired_bootstrap_wer_diff(e0_rows, sc_ac_rows),
        },
        "stage_c_single_3gram_lm": {
            "config": {k: v for k, v in sc_lm_best.items() if k != "hyps"},
            "wer": sc_lm_sum["wer"],
            "errors": sc_lm_sum["errors"],
            "S": sc_lm_sum["substitutions"],
            "D": sc_lm_sum["deletions"],
            "I": sc_lm_sum["insertions"],
            "bootstrap_vs_stage_c_t2": paired_bootstrap_wer_diff(sc_t2_rows, sc_lm_rows),
            "bootstrap_vs_e2": paired_bootstrap_wer_diff(e2_rows, sc_lm_rows),
            "bootstrap_vs_e0": paired_bootstrap_wer_diff(e0_rows, sc_lm_rows),
        },
        "ens2_stageC_e2_acoustic": {
            "weights": ens2_best["weights"],
            "bias": ens2_best["bias"],
            "wer": ens2_sum["wer"],
            "errors": ens2_sum["errors"],
            "S": ens2_sum["substitutions"],
            "D": ens2_sum["deletions"],
            "I": ens2_sum["insertions"],
            "bootstrap_vs_stage_c_t2": paired_bootstrap_wer_diff(sc_t2_rows, ens2_rows),
            "bootstrap_vs_e0": paired_bootstrap_wer_diff(e0_rows, ens2_rows),
        },
        "ens3_stageC_e2_e0_acoustic": {
            "weights": ens3_best["weights"],
            "bias": ens3_best["bias"],
            "wer": ens3_sum["wer"],
            "errors": ens3_sum["errors"],
            "S": ens3_sum["substitutions"],
            "D": ens3_sum["deletions"],
            "I": ens3_sum["insertions"],
            "bootstrap_vs_stage_c_t2": paired_bootstrap_wer_diff(sc_t2_rows, ens3_rows),
            "bootstrap_vs_e0": paired_bootstrap_wer_diff(e0_rows, ens3_rows),
        },
        "best_ensemble_3gram_lm": {
            "ensemble": best_ens_name,
            "weights": best_ens["weights"],
            "config": {k: v for k, v in ens_lm_best.items() if k != "hyps"},
            "wer": ens_lm_sum["wer"],
            "errors": ens_lm_sum["errors"],
            "S": ens_lm_sum["substitutions"],
            "D": ens_lm_sum["deletions"],
            "I": ens_lm_sum["insertions"],
            "length_buckets": ens_lm_sum["reference_length_buckets"],
            "bootstrap_vs_stage_c_t2": paired_bootstrap_wer_diff(sc_t2_rows, ens_lm_rows),
            "bootstrap_vs_e2": paired_bootstrap_wer_diff(e2_rows, ens_lm_rows),
            "bootstrap_vs_e0": paired_bootstrap_wer_diff(e0_rows, ens_lm_rows),
        },
    }
    atomic_write_json(out_dir / "summary.json", report)
    print(f"\n[Probe] ALL DONE in {time.perf_counter() - t0:.1f}s! Summary saved to {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
