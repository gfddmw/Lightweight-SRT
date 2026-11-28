#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage E Single Final Frozen CSL-Daily Test-1176 Blind Evaluation.

All model weights, temperatures, ensemble weights, blank biases, and Neural Gloss LM
rescoring weights are strictly FROZEN from prior Dev-1077 evaluation (zero Test tuning).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluation.evaluate_cslt_generalization_gap import (
    load_student_from_checkpoint,
    paired_bootstrap_wer_diff,
)
from scripts.train.train_neural_gloss_lm import (
    build_logprob_ensemble,
    load_neural_lm,
)
from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.common.teacher_cache import atomic_write_json
from src.student_model.evaluate_cslt import (
    calibrate_ctc_logits,
    prepare_evaluation_input,
)
from src.student_model.evaluation.ctc_decoder import (
    ctc_prefix_beam_decode,
    ctc_prefix_beam_nbest_decode,
)
from src.student_model.evaluation.error_analysis import (
    compare_predictions,
    sentence_errors,
    summarize_errors,
)
from src.student_model.evaluation.neural_gloss_lm import rescore_nbest_hypotheses

E0_CKPT = PROJECT_ROOT / "work_dir/CSL/local_gloss_20261113/local/best_model_by_dev_wer.pt"
E2_CKPT = PROJECT_ROOT / "work_dir/CSL/e2_bilstm_vac_seed42_20261123_lowram/best_model_by_dev_wer.pt"
STAGE_C_S42_CKPT = PROJECT_ROOT / "work_dir/CSL/stage_c_hybrid_kd_seed42_20261126_lowram/best_model_by_dev_wer.pt"
D2V2_CKPT = PROJECT_ROOT / "work_dir/CSL/stage_d2v2_conformer_seed42_20261127_v2_lowram/best_model_by_dev_wer.pt"
D3_CKPT = PROJECT_ROOT / "work_dir/CSL/stage_d3_stage_c_seed123_20261127_v2_lowram/best_model_by_dev_wer.pt"
D5_CKPT = PROJECT_ROOT / "work_dir/CSL/stage_d5_conformer3_e0init_seed123_20261128_d5_lowram/best_model_by_dev_wer.pt"
LM_CKPT = PROJECT_ROOT / "work_dir/CSL/stage_d1_neural_gloss_lm_20261127_lowram/best_neural_gloss_lm.pt"

SKELETONS77_DIR = PROJECT_ROOT / "processed/csl_daily/skeletons77"
GLOBAL_INDEX = PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json"
VOCAB_PATH = PROJECT_ROOT / "data/csl_daily/vocabularies/gloss_vocab.json"
OUT_DIR = PROJECT_ROOT / "output/stage_e_final_delivery_20261128"


@torch.no_grad()
def cache_split_logits(
    ckpt_path: Path,
    skeleton_layout: str,
    skeleton_dir: str | None,
    subset: str,
    device: torch.device,
) -> list[dict]:
    expected_points = 77 if skeleton_layout == "holistic77" else 42
    ds = CSLTDataset(
        global_index_path=str(GLOBAL_INDEX),
        subset=subset,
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


def decode_beam(
    items: list[dict],
    *,
    temp: float,
    blank_bias: float,
    beam_width: int,
    token_top_k: int,
    allowed: set[int],
    id_to_gloss: dict[int, str],
) -> tuple[list[dict], dict]:
    rows = []
    for it in items:
        cal = calibrate_ctc_logits(it["logits"], blank_id=2004, temperature=temp, blank_bias=blank_bias)
        hyp = ctc_prefix_beam_decode(
            cal,
            blank_id=2004,
            beam_width=beam_width,
            token_top_k=token_top_k,
            allowed_token_ids=allowed,
        )
        rows.append(sentence_errors(it["vid"], it["ref_ids"], hyp, id_to_gloss, it["input_len"]))
    return rows, summarize_errors(rows)


def decode_nbest_with_lm(
    items: list[dict],
    *,
    lm,
    device: torch.device,
    temp: float,
    blank_bias: float,
    beam_width: int,
    nbest_size: int,
    token_top_k: int,
    lm_weight: float,
    word_bonus: float,
    allowed: set[int],
    id_to_gloss: dict[int, str],
) -> tuple[list[dict], dict, list[dict], dict]:
    nbests = []
    flat_seqs = []
    offsets = []
    for it in items:
        cal = calibrate_ctc_logits(it["logits"], blank_id=2004, temperature=temp, blank_bias=blank_bias)
        nb = ctc_prefix_beam_nbest_decode(
            cal,
            blank_id=2004,
            beam_width=beam_width,
            nbest_size=nbest_size,
            token_top_k=token_top_k,
            allowed_token_ids=allowed,
        )
        nbests.append(nb)
        s = len(flat_seqs)
        for c in nb:
            flat_seqs.append(c["tokens"])
        offsets.append((s, len(flat_seqs)))

    flat_lm = []
    for s in range(0, len(flat_seqs), 512):
        flat_lm.extend(lm.score_sequences(flat_seqs[s : s + 512], device))

    ac_rows, lm_rows = [], []
    for idx, it in enumerate(items):
        nb = nbests[idx]
        a, b = offsets[idx]
        lms = flat_lm[a:b]
        ac_rows.append(sentence_errors(it["vid"], it["ref_ids"], nb[0]["tokens"], id_to_gloss, it["input_len"]))
        hyp_lm = rescore_nbest_hypotheses(nb, lms, lm_weight=lm_weight, word_bonus=word_bonus)
        lm_rows.append(sentence_errors(it["vid"], it["ref_ids"], hyp_lm, id_to_gloss, it["input_len"]))
    return ac_rows, summarize_errors(ac_rows), lm_rows, summarize_errors(lm_rows)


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

    print("[Stage E Final Frozen Test] Caching Test-1176 logits for all 6 models...", flush=True)
    e0_items = cache_split_logits(E0_CKPT, "hand42", None, "test", device)
    e2_items = cache_split_logits(E2_CKPT, "hand42", None, "test", device)
    sc42_items = cache_split_logits(STAGE_C_S42_CKPT, "holistic77", str(SKELETONS77_DIR), "test", device)
    d3_items = cache_split_logits(D3_CKPT, "holistic77", str(SKELETONS77_DIR), "test", device)
    d2_items = cache_split_logits(D2V2_CKPT, "holistic77", str(SKELETONS77_DIR), "test", device)
    d5_items = cache_split_logits(D5_CKPT, "holistic77", str(SKELETONS77_DIR), "test", device)
    lm = load_neural_lm(LM_CKPT, device)

    assert len(e0_items) == len(d2_items) == 1176
    results = {}

    def record(name: str, rows: list[dict], summary: dict, cfg: dict, e0_ref_rows: list[dict] | None, sc_ref_rows: list[dict] | None):
        entry = {
            "config": cfg,
            "summary": summary,
        }
        if e0_ref_rows is not None:
            entry["bootstrap_vs_e0"] = paired_bootstrap_wer_diff(e0_ref_rows, rows, seed=42)
        if sc_ref_rows is not None:
            entry["bootstrap_vs_stage_c"] = paired_bootstrap_wer_diff(sc_ref_rows, rows, seed=42)
            entry["paired_vs_stage_c"] = compare_predictions(sc_ref_rows, rows)
        results[name] = entry
        atomic_write_json(OUT_DIR / f"test_predictions_{name}.json", rows)
        b_e0 = entry.get("bootstrap_vs_e0", {})
        diff_str = f" | vs E0: {b_e0['observed_diff_pp']:+.4f} pp (P={b_e0['prob_improved']*100:.2f}%)" if b_e0 else ""
        print(
            f"[TEST-1176] {name:34s} | WER={summary['wer']:.4f}% "
            f"(err={summary['errors']} S={summary['substitutions']} D={summary['deletions']} I={summary['insertions']}){diff_str}",
            flush=True,
        )

    # 1. E0 Baseline (hand42, Conv1d) — frozen Dev cal (T=1.9, b=-0.12, beam=10)
    e0_rows, e0_sum = decode_beam(e0_items, temp=1.9, blank_bias=-0.12, beam_width=10, token_top_k=12, allowed=allowed, id_to_gloss=id_to_gloss)
    record("e0_hand42_conv_beam10", e0_rows, e0_sum, {"T": 1.9, "b": -0.12, "beam": 10, "top_k": 12}, None, None)

    # 2. E2 (hand42, BiLSTM) — frozen Dev cal (T=1.8, b=-0.05, beam=10)
    e2_rows, e2_sum = decode_beam(e2_items, temp=1.8, blank_bias=-0.05, beam_width=10, token_top_k=12, allowed=allowed, id_to_gloss=id_to_gloss)
    record("e2_hand42_bilstm_beam10", e2_rows, e2_sum, {"T": 1.8, "b": -0.05, "beam": 10, "top_k": 12}, e0_rows, None)

    # 3. Stage C (holistic77 + geom_asym + BiLSTM s42) — frozen Dev cal (T=1.9, b=0.0, beam=10)
    sc_rows, sc_sum = decode_beam(sc42_items, temp=1.9, blank_bias=0.0, beam_width=10, token_top_k=12, allowed=allowed, id_to_gloss=id_to_gloss)
    record("stage_c_holistic_bilstm_beam10", sc_rows, sc_sum, {"T": 1.9, "b": 0.0, "beam": 10, "top_k": 12}, e0_rows, None)

    # 4. D2-v2 Single Mobile Flagship (2L Conformer-lite) — frozen Dev cal (T=1.8, b=-0.30)
    d2_b10_rows, d2_b10_sum = decode_beam(d2_items, temp=1.8, blank_bias=-0.30, beam_width=10, token_top_k=12, allowed=allowed, id_to_gloss=id_to_gloss)
    record("d2v2_conformer2_single_beam10", d2_b10_rows, d2_b10_sum, {"T": 1.8, "b": -0.30, "beam": 10, "top_k": 12}, e0_rows, sc_rows)

    d2_b24_rows, d2_b24_sum = decode_beam(d2_items, temp=1.8, blank_bias=-0.30, beam_width=24, token_top_k=15, allowed=allowed, id_to_gloss=id_to_gloss)
    record("d2v2_conformer2_single_beam24", d2_b24_rows, d2_b24_sum, {"T": 1.8, "b": -0.30, "beam": 24, "top_k": 15}, e0_rows, sc_rows)

    # 5. D5 Single (3L Conformer-lite, E0 lineage) — frozen Dev cal (T=1.8, b=-0.30)
    d5_b10_rows, d5_b10_sum = decode_beam(d5_items, temp=1.8, blank_bias=-0.30, beam_width=10, token_top_k=12, allowed=allowed, id_to_gloss=id_to_gloss)
    record("d5_conformer3_single_beam10", d5_b10_rows, d5_b10_sum, {"T": 1.8, "b": -0.30, "beam": 10, "top_k": 12}, e0_rows, sc_rows)

    # 6. Mobile High-Accuracy Dual-Conformer (D2-v2 + D5, 50/50) — frozen Dev b=-0.55, beam=24
    dual_ens = build_logprob_ensemble([d2_items, d5_items], [0.50, 0.50], [1.8, 1.8])
    dual_ac_rows, dual_ac_sum, dual_lm_rows, dual_lm_sum = decode_nbest_with_lm(
        dual_ens,
        lm=lm,
        device=device,
        temp=1.0,
        blank_bias=-0.55,
        beam_width=24,
        nbest_size=24,
        token_top_k=15,
        lm_weight=0.075,
        word_bonus=0.80,
        allowed=allowed,
        id_to_gloss=id_to_gloss,
    )
    record(
        "mobile_dual_conformer_ac_beam24",
        dual_ac_rows,
        dual_ac_sum,
        {"models": ["d2v2", "d5"], "weights": [0.5, 0.5], "temps": [1.8, 1.8], "b": -0.55, "beam": 24},
        e0_rows,
        sc_rows,
    )
    record(
        "mobile_dual_conformer_lm_beam24",
        dual_lm_rows,
        dual_lm_sum,
        {"models": ["d2v2", "d5"], "weights": [0.5, 0.5], "temps": [1.8, 1.8], "b": -0.55, "beam": 24, "lm_weight": 0.075, "word_bonus": 0.80},
        e0_rows,
        sc_rows,
    )

    # 7. D6 Ultimate 6-Model Heterogeneous Ensemble (Dev 2-fold consensus winner: div6_28_28_12_12_06_14)
    div6_ens = build_logprob_ensemble(
        [d2_items, d5_items, sc42_items, d3_items, e2_items, e0_items],
        [0.28, 0.28, 0.12, 0.12, 0.06, 0.14],
        [1.8, 1.8, 1.9, 1.9, 1.8, 1.0],
    )
    # Tier 1 Pure Acoustic (frozen Dev pure-acoustic b=-0.65)
    d6_ac65_rows, d6_ac65_sum = decode_beam(
        div6_ens, temp=1.0, blank_bias=-0.65, beam_width=24, token_top_k=15, allowed=allowed, id_to_gloss=id_to_gloss
    )
    record(
        "d6_ens6_pure_acoustic_b65_beam24",
        d6_ac65_rows,
        d6_ac65_sum,
        {"models": ["d2v2", "d5", "stage_c", "d3", "e2", "e0"], "weights": [0.28, 0.28, 0.12, 0.12, 0.06, 0.14], "b": -0.65, "beam": 24},
        e0_rows,
        sc_rows,
    )
    # Tier 2 Neural Gloss LM MAP (frozen Dev 2-fold consensus: b=-0.45, lm_weight=0.075, word_bonus=0.80)
    d6_ac45_rows, d6_ac45_sum, d6_lm_rows, d6_lm_sum = decode_nbest_with_lm(
        div6_ens,
        lm=lm,
        device=device,
        temp=1.0,
        blank_bias=-0.45,
        beam_width=24,
        nbest_size=24,
        token_top_k=15,
        lm_weight=0.075,
        word_bonus=0.80,
        allowed=allowed,
        id_to_gloss=id_to_gloss,
    )
    record(
        "d6_ens6_pure_acoustic_b45_beam24",
        d6_ac45_rows,
        d6_ac45_sum,
        {"models": ["d2v2", "d5", "stage_c", "d3", "e2", "e0"], "weights": [0.28, 0.28, 0.12, 0.12, 0.06, 0.14], "b": -0.45, "beam": 24},
        e0_rows,
        sc_rows,
    )
    record(
        "d6_ens6_neural_lm_beam24",
        d6_lm_rows,
        d6_lm_sum,
        {"models": ["d2v2", "d5", "stage_c", "d3", "e2", "e0"], "weights": [0.28, 0.28, 0.12, 0.12, 0.06, 0.14], "b": -0.45, "beam": 24, "lm_weight": 0.075, "word_bonus": 0.80},
        e0_rows,
        sc_rows,
    )
    results["d6_ens6_neural_lm_beam24"]["bootstrap_vs_d2v2_single"] = paired_bootstrap_wer_diff(d2_b24_rows, d6_lm_rows, seed=42)
    results["d6_ens6_neural_lm_beam24"]["bootstrap_vs_d6_ac65"] = paired_bootstrap_wer_diff(d6_ac65_rows, d6_lm_rows, seed=42)

    final_payload = {
        "evaluation_protocol": "single_final_blind_test_evaluation_zero_test_tuning",
        "dataset_split": "test",
        "num_sentences": 1176,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "systems": results,
    }
    atomic_write_json(OUT_DIR / "frozen_test_final_summary.json", final_payload)
    print(f"\n[Stage E Frozen Test DONE] Saved to {OUT_DIR / 'frozen_test_final_summary.json'} in {final_payload['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
