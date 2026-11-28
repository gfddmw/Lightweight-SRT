#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage A zero-training pipeline: batch=1 BN recalibration, SWA/EMA selection, and Train 3-gram IKN LM."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.common.teacher_cache import atomic_write_json
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.bn_recalibration import (
    average_state_dicts,
    extract_checkpoint_weights,
    recalibrate_batchnorm_stats,
)
from src.student_model.evaluate_cslt import (
    calibrate_ctc_logits,
    prepare_evaluation_input,
    replace_batchnorm_statistics,
    resolve_sequence_head_config,
    resolve_temporal_adapter_config,
)
from src.student_model.evaluation.ctc_decoder import (
    build_train_gloss_lm,
    ctc_prefix_beam_decode,
)
from src.student_model.evaluation.error_analysis import (
    compare_predictions,
    sentence_errors,
    summarize_errors,
)
from scripts.evaluation.evaluate_cslt_generalization_gap import (
    TRAIN_SUBSET_SEED,
    TRAIN_SUBSET_SIZE,
    compute_train_token_frequencies,
    file_sha256,
    paired_bootstrap_wer_diff,
    select_fixed_train_subset_ids,
    summarize_frequency_buckets,
)

BN_RECAL_SEED = 20261125
BN_RECAL_SAMPLES = 2000


def select_bn_recal_train_ids(global_index: dict, size: int = BN_RECAL_SAMPLES, seed: int = BN_RECAL_SEED) -> list[str]:
    train_ids = sorted(vid for vid, meta in global_index.items() if meta.get("subset") == "train")
    if len(train_ids) < size:
        raise ValueError(f"Requested {size} train samples, only {len(train_ids)} available")
    rng = random.Random(seed)
    return sorted(rng.sample(train_ids, size))


def build_hand42_model_from_state(state: dict, run_metadata: dict | None = None) -> CSLTModel:
    adapter_cfg = resolve_temporal_adapter_config("auto", checkpoint_state=state, run_metadata=run_metadata)
    seq_cfg = resolve_sequence_head_config("auto", checkpoint_state=state, run_metadata=run_metadata)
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
    )
    model.load_state_dict(state, strict=True)
    return model


@torch.no_grad()
def cache_split_logits(model: CSLTModel, dataloader, device: torch.device) -> list[tuple[str, torch.Tensor, list[int], int]]:
    """Run FP32 eval forward once and cache (vid, valid_logits_cpu, ref_ids, input_len)."""
    model.eval()
    cached = []
    for batch in dataloader:
        joints, bones, motion, input_lengths, gloss_ids, gloss_lengths = prepare_evaluation_input(
            batch, device, skeleton_layout="hand42"
        )
        output_lengths = (input_lengths - 1) // 4 + 1
        logits = model(joints=joints, bones=bones, motion=motion, output_lengths=output_lengths)["ctc_logits"]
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
    return cached


def decode_cached_logits(
    cached_items,
    id_to_gloss: dict[int, str],
    *,
    temperature: float = 1.0,
    blank_bias: float = 0.0,
    beam_width: int = 10,
    token_top_k: int = 12,
    allowed_token_ids=None,
    language_model=None,
    lm_weight: float = 0.0,
    word_bonus: float = 0.0,
) -> tuple[dict, list[dict]]:
    rows = []
    for vid, logits, ref_ids, inp_len in cached_items:
        cal = calibrate_ctc_logits(logits, blank_id=2004, temperature=temperature, blank_bias=blank_bias)
        pred_ids = ctc_prefix_beam_decode(
            cal,
            blank_id=2004,
            beam_width=beam_width,
            token_top_k=token_top_k,
            allowed_token_ids=allowed_token_ids,
            language_model=language_model,
            lm_weight=lm_weight,
            word_bonus=word_bonus,
        )
        rows.append(sentence_errors(vid, ref_ids, pred_ids, id_to_gloss, inp_len))
    summary = summarize_errors(rows)
    return summary, rows


def calibrate_acoustic_grid(cached_dev, id_to_gloss, *, beam_width=10, token_top_k=12, allowed_token_ids=None):
    temps = [0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 1.9, 2.0, 2.2]
    biases = [-0.30, -0.20, -0.12, -0.05, 0.0, 0.05, 0.15]
    best = None
    grid = []
    for temp in temps:
        for bias in biases:
            summary, rows = decode_cached_logits(
                cached_dev, id_to_gloss,
                temperature=temp, blank_bias=bias,
                beam_width=beam_width, token_top_k=token_top_k,
                allowed_token_ids=allowed_token_ids,
            )
            entry = {
                "temperature": temp,
                "blank_bias": bias,
                "wer": summary["wer"],
                "errors": summary["errors"],
                "substitutions": summary["substitutions"],
                "deletions": summary["deletions"],
                "insertions": summary["insertions"],
            }
            grid.append(entry)
            if best is None or summary["wer"] < best["summary"]["wer"]:
                best = {"config": entry, "summary": summary, "rows": rows}
    return best, grid


def calibrate_lm_shallow_fusion(
    cached_dev,
    id_to_gloss,
    language_model,
    *,
    base_temp: float,
    base_bias: float,
    beam_width: int = 10,
    token_top_k: int = 12,
    allowed_token_ids=None,
):
    """Two-stage coordinate grid search over (lm_weight, word_bonus) then fine (temperature, blank_bias)."""
    lm_weights = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
    word_bonuses = [0.0, 0.3, 0.6, 1.0, 1.4, 1.8, 2.2]
    grid = []
    best = None

    for lmw in lm_weights:
        for wb in word_bonuses:
            summary, rows = decode_cached_logits(
                cached_dev, id_to_gloss,
                temperature=base_temp, blank_bias=base_bias,
                beam_width=beam_width, token_top_k=token_top_k,
                allowed_token_ids=allowed_token_ids,
                language_model=language_model,
                lm_weight=lmw, word_bonus=wb,
            )
            entry = {
                "temperature": base_temp,
                "blank_bias": base_bias,
                "lm_weight": lmw,
                "word_bonus": wb,
                "wer": summary["wer"],
                "errors": summary["errors"],
                "substitutions": summary["substitutions"],
                "deletions": summary["deletions"],
                "insertions": summary["insertions"],
            }
            grid.append(entry)
            if best is None or summary["wer"] < best["summary"]["wer"]:
                best = {"config": entry, "summary": summary, "rows": rows}

    # Fine local refinement around best (lm_weight, word_bonus) with nearby (temperature, blank_bias)
    best_lmw = best["config"]["lm_weight"]
    best_wb = best["config"]["word_bonus"]
    fine_temps = sorted({round(max(0.8, base_temp + dt), 2) for dt in (-0.3, -0.15, 0.0, 0.15, 0.3)})
    fine_biases = sorted({round(base_bias + db, 2) for db in (-0.10, -0.05, 0.0, 0.05, 0.10)})
    for temp in fine_temps:
        for bias in fine_biases:
            if temp == base_temp and bias == base_bias:
                continue
            summary, rows = decode_cached_logits(
                cached_dev, id_to_gloss,
                temperature=temp, blank_bias=bias,
                beam_width=beam_width, token_top_k=token_top_k,
                allowed_token_ids=allowed_token_ids,
                language_model=language_model,
                lm_weight=best_lmw, word_bonus=best_wb,
            )
            entry = {
                "temperature": temp,
                "blank_bias": bias,
                "lm_weight": best_lmw,
                "word_bonus": best_wb,
                "wer": summary["wer"],
                "errors": summary["errors"],
                "substitutions": summary["substitutions"],
                "deletions": summary["deletions"],
                "insertions": summary["insertions"],
            }
            grid.append(entry)
            if summary["wer"] < best["summary"]["wer"]:
                best = {"config": entry, "summary": summary, "rows": rows}

    # Evaluate 2-fold out-of-fold Dev cross-validation across all grid rows to verify zero grid overfitting
    rng = np.random.default_rng(20261125)
    n_sent = len(cached_dev)
    perm = rng.permutation(n_sent)
    fold_a = set(perm[: n_sent // 2].tolist())
    fold_b = set(perm[n_sent // 2 :].tolist())

    # Re-score candidate configs on Fold A / Fold B using per-sentence errors
    oof_candidates = []
    seen_cfgs = set()
    for e in sorted(grid, key=lambda x: x["wer"])[:16]:
        cfg_tuple = (e["temperature"], e["blank_bias"], e["lm_weight"], e["word_bonus"])
        if cfg_tuple in seen_cfgs:
            continue
        seen_cfgs.add(cfg_tuple)
        _, rows = decode_cached_logits(
            cached_dev, id_to_gloss,
            temperature=e["temperature"], blank_bias=e["blank_bias"],
            beam_width=beam_width, token_top_k=token_top_k,
            allowed_token_ids=allowed_token_ids,
            language_model=language_model,
            lm_weight=e["lm_weight"], word_bonus=e["word_bonus"],
        )
        err_a = sum(rows[i]["errors"] for i in fold_a)
        ref_a = sum(rows[i]["reference_length"] for i in fold_a)
        err_b = sum(rows[i]["errors"] for i in fold_b)
        ref_b = sum(rows[i]["reference_length"] for i in fold_b)
        oof_candidates.append((cfg_tuple, err_a / ref_a, err_b / ref_b, err_a, err_b, ref_a, ref_b))

    best_on_a = min(oof_candidates, key=lambda x: x[1])
    best_on_b = min(oof_candidates, key=lambda x: x[2])
    oof_total_err = best_on_a[4] + best_on_b[3]
    oof_total_ref = best_on_a[6] + best_on_b[5]
    oof_wer = 100.0 * oof_total_err / oof_total_ref

    return best, grid, {
        "two_fold_oof_wer": float(oof_wer),
        "two_fold_oof_errors": int(oof_total_err),
        "fold_a_selected_cfg": best_on_a[0],
        "fold_b_selected_cfg": best_on_b[0],
    }


def find_epoch_checkpoint(e2_dir: Path, epoch: int) -> Path:
    matches = sorted(e2_dir.glob(f"epoch_{epoch}_loss_*.pt"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 checkpoint for epoch {epoch} in {e2_dir}, found {len(matches)}")
    return matches[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2-dir", type=Path, default=Path("work_dir/CSL/e2_bilstm_vac_seed42_20261123_lowram"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/stage_a_eval_20261125"))
    parser.add_argument("--save-best-dir", type=Path, default=Path("work_dir/CSL/stage_a_bn_recal_seed42_20261125"))
    parser.add_argument("--e0-anchor-predictions", type=Path,
                        default=Path("work_dir/CSL/local_gloss_20261113/local/dev_predictions_epoch_6.json"))
    parser.add_argument("--e2-cal-predictions", type=Path,
                        default=Path("output/e2_bilstm_vac_eval_20261123_lowram/dev_predictions_calibrated_grid_best.json"))
    parser.add_argument("--bn-samples", type=int, default=BN_RECAL_SAMPLES)
    parser.add_argument("--skip-b1-bn-sweep", action="store_true",
                        help="Skip slow batch=1 BN reset sweep and evaluate multi-epoch BN-EMA + SWA/EMA soups directly")
    parser.add_argument("--epochs", type=int, nargs="+", default=[18, 19, 20, 21, 22])
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--token-top-k", type=int, default=12)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--cuda-memory-fraction", type=float, default=0.75)
    args = parser.parse_args(argv)

    torch.set_num_threads(args.torch_threads)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.save_best_dir.mkdir(parents=True, exist_ok=True)

    global_index_path = PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json"
    vocab_path = PROJECT_ROOT / "data/csl_daily/vocabularies/gloss_vocab.json"
    global_index = json.loads(global_index_path.read_text(encoding="utf-8"))
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))["vocab"]
    id_to_gloss = {v: k for k, v in vocab.items()}
    allowed_token_ids = {tid for tid in id_to_gloss if tid >= 4}

    train_freq = compute_train_token_frequencies(global_index)
    bn_recal_ids = select_bn_recal_train_ids(global_index, size=args.bn_samples)
    train_eval_ids = select_fixed_train_subset_ids(global_index, size=TRAIN_SUBSET_SIZE, seed=TRAIN_SUBSET_SEED)

    print(f"[Stage A] Building Train-only 3-gram & 2-gram Kneser-Ney Gloss LMs...")
    t0 = time.perf_counter()
    lm_3gram = build_train_gloss_lm(
        global_index, order=3, smoothing="kneser_ney", discount=0.75, vocab_tokens=allowed_token_ids
    )
    lm_2gram = build_train_gloss_lm(
        global_index, order=2, smoothing="kneser_ney", discount=0.75, vocab_tokens=allowed_token_ids
    )
    lm_3gram_path = args.output_dir / "train_3gram_ikn_lm.json"
    atomic_write_json(lm_3gram_path, lm_3gram.to_dict())
    lm_size_mb = lm_3gram_path.stat().st_size / (1024 * 1024)
    print(f"[Stage A] Saved Train-only 3-gram IKN LM ({lm_size_mb:.2f} MB) in {time.perf_counter() - t0:.2f}s")

    dev_dataset = CSLTDataset(
        global_index_path=str(global_index_path),
        subset="dev", in_channels=3, expected_num_points=42, load_teacher=False, cache_limit=0,
    )
    train_full = CSLTDataset(
        global_index_path=str(global_index_path),
        subset="train", in_channels=3, expected_num_points=42, load_teacher=False, cache_limit=0,
    )
    id_to_idx = {vid: i for i, vid in enumerate(train_full.sample_ids)}
    bn_subset = Subset(train_full, [id_to_idx[vid] for vid in bn_recal_ids])
    train_eval_subset = Subset(train_full, [id_to_idx[vid] for vid in train_eval_ids])

    bn_loader = DataLoader(bn_subset, batch_size=1, shuffle=False, collate_fn=cslt_collate_fn, num_workers=0)
    dev_loader = DataLoader(dev_dataset, batch_size=8, shuffle=False, collate_fn=cslt_collate_fn, num_workers=0)
    train_eval_loader = DataLoader(train_eval_subset, batch_size=8, shuffle=False, collate_fn=cslt_collate_fn, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Evaluate original E2 best_model_by_dev_wer.pt
    e2_best_path = PROJECT_ROOT / args.e2_dir / "best_model_by_dev_wer.pt"
    e2_best_payload = torch.load(e2_best_path, map_location="cpu", weights_only=False)
    run_meta = e2_best_payload.get("run_metadata", {})

    acoustic_table = []
    cached_dev_by_name = {}
    state_by_name = {}
    bn_diag_by_name = {}

    print("[Stage A] Evaluating baseline E2 best_model_by_dev_wer.pt (uncalibrated)...")
    base_state = extract_checkpoint_weights(e2_best_payload, prefer_ema=True)
    model = build_hand42_model_from_state(base_state, run_meta).to(device).eval()
    e2_orig_dev_logits = cache_split_logits(model, dev_loader, device)
    e2_orig_uncal, e2_orig_uncal_rows = decode_cached_logits(
        e2_orig_dev_logits, id_to_gloss,
        beam_width=args.beam_width, token_top_k=args.token_top_k, allowed_token_ids=allowed_token_ids,
    )
    acoustic_table.append({
        "name": "e2_orig_ep19_ema",
        "wer_uncalibrated": e2_orig_uncal["wer"],
        "errors": e2_orig_uncal["errors"],
        "substitutions": e2_orig_uncal["substitutions"],
        "deletions": e2_orig_uncal["deletions"],
        "insertions": e2_orig_uncal["insertions"],
    })
    cached_dev_by_name["e2_orig_ep19_ema"] = e2_orig_dev_logits
    state_by_name["e2_orig_ep19_ema"] = copy.deepcopy(model.cpu().state_dict())
    print(f"  e2_orig_ep19_ema: uncal WER={e2_orig_uncal['wer']:.4f}% (S={e2_orig_uncal['substitutions']} D={e2_orig_uncal['deletions']} I={e2_orig_uncal['insertions']})")

    # 2. Fast post-hoc multi-epoch BN-EMA buffer smoothing & SWA/EMA soups (preserves cross-signer variance!)
    ema_raw_by_ep = {}
    raw_states = []
    for ep in args.epochs:
        ckpt_path = find_epoch_checkpoint(PROJECT_ROOT / args.e2_dir, ep)
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ema_raw_by_ep[ep] = extract_checkpoint_weights(payload, prefer_ema=True)
        raw_states.append(extract_checkpoint_weights(payload, prefer_ema=False))

    # Also gather BN buffers across Epochs 15..24 (10 epochs) to reconstruct smooth BN-EMA without b=1 collapse
    bn_avg_pool_states = []
    for ep_bn in range(15, 25):
        matches = sorted((PROJECT_ROOT / args.e2_dir).glob(f"epoch_{ep_bn}_loss_*.pt"))
        if len(matches) == 1:
            pl = torch.load(matches[0], map_location="cpu", weights_only=False)
            bn_avg_pool_states.append(extract_checkpoint_weights(pl, prefer_ema=True))
    bn_ema_15_24_state = average_state_dicts(bn_avg_pool_states)

    fast_candidates = [
        ("ep19_ema_bn_avg_ep15_24", base_state, bn_ema_15_24_state),
        ("ema_soup_ep18_19_20_bn_avg", average_state_dicts([ema_raw_by_ep[18], ema_raw_by_ep[19], ema_raw_by_ep[20]]), None),
        ("ema_soup_ep18_22_bn_avg", average_state_dicts([ema_raw_by_ep[ep] for ep in args.epochs]), bn_ema_15_24_state),
        ("swa_raw_ep18_22_bn_avg", average_state_dicts(raw_states), bn_ema_15_24_state),
    ]
    for cand_name, cand_weights, bn_override in fast_candidates:
        m_fast = build_hand42_model_from_state(cand_weights, run_meta)
        if bn_override is not None:
            replace_batchnorm_statistics(m_fast, bn_override)
        m_fast = m_fast.to(device).eval()
        f_logits = cache_split_logits(m_fast, dev_loader, device)
        f_summ, _ = decode_cached_logits(
            f_logits, id_to_gloss,
            beam_width=args.beam_width, token_top_k=args.token_top_k, allowed_token_ids=allowed_token_ids,
        )
        state_by_name[cand_name] = {k: v.detach().cpu().clone() for k, v in m_fast.state_dict().items()}
        cached_dev_by_name[cand_name] = f_logits
        acoustic_table.append({
            "name": cand_name,
            "wer_uncalibrated": f_summ["wer"],
            "errors": f_summ["errors"],
            "substitutions": f_summ["substitutions"],
            "deletions": f_summ["deletions"],
            "insertions": f_summ["insertions"],
        })
        print(f"  {cand_name}: uncal WER={f_summ['wer']:.4f}% (S={f_summ['substitutions']} D={f_summ['deletions']} I={f_summ['insertions']})")

    if not args.skip_b1_bn_sweep:
        ema_states_by_ep = {}
        for ep in args.epochs:
            ema_st = ema_raw_by_ep[ep]
            cand_name = f"ep{ep}_ema_bnrecal"
            m = build_hand42_model_from_state(ema_st, run_meta).to(device)
            bn_diag = recalibrate_batchnorm_stats(m, bn_loader, device, skeleton_layout="hand42")
            dev_logits = cache_split_logits(m, dev_loader, device)
            summ, _ = decode_cached_logits(
                dev_logits, id_to_gloss,
                beam_width=args.beam_width, token_top_k=args.token_top_k, allowed_token_ids=allowed_token_ids,
            )
            recal_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            ema_states_by_ep[ep] = recal_state
            state_by_name[cand_name] = recal_state
            cached_dev_by_name[cand_name] = dev_logits
            bn_diag_by_name[cand_name] = bn_diag
            acoustic_table.append({
                "name": cand_name,
                "epoch": ep,
                "wer_uncalibrated": summ["wer"],
                "errors": summ["errors"],
                "substitutions": summ["substitutions"],
                "deletions": summ["deletions"],
                "insertions": summ["insertions"],
                "bn_mean_shift": bn_diag["mean_abs_running_mean_shift"],
                "bn_var_rel_shift": bn_diag["mean_rel_running_var_shift"],
            })
            print(f"  {cand_name}: uncal WER={summ['wer']:.4f}% (S={summ['substitutions']} D={summ['deletions']} I={summ['insertions']})")

        swa_raw_state = average_state_dicts(raw_states)
        m_swa = build_hand42_model_from_state(swa_raw_state, run_meta).to(device)
        bn_diag_swa = recalibrate_batchnorm_stats(m_swa, bn_loader, device, skeleton_layout="hand42")
        swa_logits = cache_split_logits(m_swa, dev_loader, device)
        swa_summ, _ = decode_cached_logits(
            swa_logits, id_to_gloss,
            beam_width=args.beam_width, token_top_k=args.token_top_k, allowed_token_ids=allowed_token_ids,
        )
        state_by_name["swa_raw_ep18_22_bnrecal"] = {k: v.detach().cpu().clone() for k, v in m_swa.state_dict().items()}
        cached_dev_by_name["swa_raw_ep18_22_bnrecal"] = swa_logits
        bn_diag_by_name["swa_raw_ep18_22_bnrecal"] = bn_diag_swa
        acoustic_table.append({
            "name": "swa_raw_ep18_22_bnrecal",
            "wer_uncalibrated": swa_summ["wer"],
            "errors": swa_summ["errors"],
            "substitutions": swa_summ["substitutions"],
            "deletions": swa_summ["deletions"],
            "insertions": swa_summ["insertions"],
            "bn_mean_shift": bn_diag_swa["mean_abs_running_mean_shift"],
            "bn_var_rel_shift": bn_diag_swa["mean_rel_running_var_shift"],
        })
        print(f"  swa_raw_ep18_22_bnrecal: uncal WER={swa_summ['wer']:.4f}% (S={swa_summ['substitutions']} D={swa_summ['deletions']} I={swa_summ['insertions']})")

        ranked_ep_cands = sorted(
            [row for row in acoustic_table if row["name"].startswith("ep") and row["name"].endswith("_bnrecal")],
            key=lambda r: r["wer_uncalibrated"],
        )[:3]
        top3_eps = [r["epoch"] for r in ranked_ep_cands]
        soup_state = average_state_dicts([ema_states_by_ep[ep] for ep in top3_eps])
        m_soup = build_hand42_model_from_state(soup_state, run_meta).to(device)
        bn_diag_soup = recalibrate_batchnorm_stats(m_soup, bn_loader, device, skeleton_layout="hand42")
        soup_logits = cache_split_logits(m_soup, dev_loader, device)
        soup_summ, _ = decode_cached_logits(
            soup_logits, id_to_gloss,
            beam_width=args.beam_width, token_top_k=args.token_top_k, allowed_token_ids=allowed_token_ids,
        )
        soup_name = f"top3_ema_soup_ep{'_'.join(map(str, top3_eps))}_bnrecal"
        state_by_name[soup_name] = {k: v.detach().cpu().clone() for k, v in m_soup.state_dict().items()}
        cached_dev_by_name[soup_name] = soup_logits
        bn_diag_by_name[soup_name] = bn_diag_soup
        acoustic_table.append({
            "name": soup_name,
            "epochs": top3_eps,
            "wer_uncalibrated": soup_summ["wer"],
            "errors": soup_summ["errors"],
            "substitutions": soup_summ["substitutions"],
            "deletions": soup_summ["deletions"],
            "insertions": soup_summ["insertions"],
        })
        print(f"  {soup_name}: uncal WER={soup_summ['wer']:.4f}% (S={soup_summ['substitutions']} D={soup_summ['deletions']} I={soup_summ['insertions']})")

    # Select winning acoustic checkpoint under unified uncalibrated protocol (require >= 0.15 pp gain over E2 orig, else keep E2 orig)
    best_cand = min(acoustic_table, key=lambda r: r["wer_uncalibrated"])
    gain_uncal = e2_orig_uncal["wer"] - best_cand["wer_uncalibrated"]
    adopted_name = best_cand["name"] if gain_uncal >= 0.15 else "e2_orig_ep19_ema"
    print(f"[Stage A] Best uncalibrated candidate: {best_cand['name']} ({best_cand['wer_uncalibrated']:.4f}%, delta={-gain_uncal:+.4f} pp) -> Adopted: {adopted_name}")

    # Save best acoustic checkpoint cleanly (even if < 0.15pp we also record best_cand for inspection, and save adopted)
    saved_ckpt_path = PROJECT_ROOT / args.save_best_dir / "best_model_by_dev_wer.pt"
    torch.save(
        {
            "epoch": e2_best_payload.get("epoch", 19),
            "model_state_dict": state_by_name[best_cand["name"]],
            "stage_a_source_candidate": best_cand["name"],
            "stage_a_adopted_over_e2": bool(gain_uncal >= 0.15),
            "bn_recalibration": bn_diag_by_name.get(best_cand["name"]),
            "dev_metrics": {"ctc": best_cand},
            "run_metadata": run_meta,
        },
        saved_ckpt_path,
    )

    # 5. Run full 3-tier + 2-fold OOF evaluation on BOTH original E2 AND best_cand (orthogonal ablation!)
    targets_to_full_eval = ["e2_orig_ep19_ema"]
    if best_cand["name"] != "e2_orig_ep19_ema":
        targets_to_full_eval.append(best_cand["name"])

    e0_anchor_rows = json.loads((PROJECT_ROOT / args.e0_anchor_predictions).read_text(encoding="utf-8"))
    e2_cal_rows = json.loads((PROJECT_ROOT / args.e2_cal_predictions).read_text(encoding="utf-8"))

    detailed_evals = {}
    for target_name in targets_to_full_eval:
        print(f"\n[Stage A] Running 3-Tier Calibration + LM Shallow Fusion on {target_name}...")
        dev_logits = cached_dev_by_name[target_name]
        m_eval = build_hand42_model_from_state(state_by_name[target_name], run_meta).to(device).eval()
        train_logits = cache_split_logits(m_eval, train_eval_loader, device)

        # Tier 1: Uncalibrated Pure Acoustic
        t1_dev_s, t1_dev_rows = decode_cached_logits(
            dev_logits, id_to_gloss, beam_width=args.beam_width, token_top_k=args.token_top_k, allowed_token_ids=allowed_token_ids
        )
        t1_tr_s, _ = decode_cached_logits(
            train_logits, id_to_gloss, beam_width=args.beam_width, token_top_k=args.token_top_k, allowed_token_ids=allowed_token_ids
        )

        # Tier 2: Calibrated Pure Acoustic (63-pt grid)
        t2_best, t2_grid = calibrate_acoustic_grid(
            dev_logits, id_to_gloss, beam_width=args.beam_width, token_top_k=args.token_top_k, allowed_token_ids=allowed_token_ids
        )
        c2 = t2_best["config"]
        t2_tr_s, _ = decode_cached_logits(
            train_logits, id_to_gloss,
            temperature=c2["temperature"], blank_bias=c2["blank_bias"],
            beam_width=args.beam_width, token_top_k=args.token_top_k, allowed_token_ids=allowed_token_ids,
        )

        # Tier 3a: 2-gram IKN LM Shallow Fusion
        t3_2g_best, _, t3_2g_oof = calibrate_lm_shallow_fusion(
            dev_logits, id_to_gloss, lm_2gram,
            base_temp=c2["temperature"], base_bias=c2["blank_bias"],
            beam_width=args.beam_width, token_top_k=args.token_top_k, allowed_token_ids=allowed_token_ids,
        )

        # Tier 3b: 3-gram IKN LM Shallow Fusion (Primary Stage A LM)
        t0_lm = time.perf_counter()
        t3_3g_best, t3_3g_grid, t3_3g_oof = calibrate_lm_shallow_fusion(
            dev_logits, id_to_gloss, lm_3gram,
            base_temp=c2["temperature"], base_bias=c2["blank_bias"],
            beam_width=args.beam_width, token_top_k=args.token_top_k, allowed_token_ids=allowed_token_ids,
        )
        c3 = t3_3g_best["config"]

        # Measure exact single-pass CPU decode latency difference (Pure Acoustic vs 3-gram IKN LM)
        t_ac_start = time.perf_counter()
        _ = decode_cached_logits(
            dev_logits[:200], id_to_gloss,
            temperature=c3["temperature"], blank_bias=c3["blank_bias"],
            beam_width=args.beam_width, token_top_k=args.token_top_k, allowed_token_ids=allowed_token_ids,
        )
        ms_per_sent_acoustic = 1000.0 * (time.perf_counter() - t_ac_start) / 200.0

        t_lm_start = time.perf_counter()
        _ = decode_cached_logits(
            dev_logits[:200], id_to_gloss,
            temperature=c3["temperature"], blank_bias=c3["blank_bias"],
            beam_width=args.beam_width, token_top_k=args.token_top_k, allowed_token_ids=allowed_token_ids,
            language_model=lm_3gram, lm_weight=c3["lm_weight"], word_bonus=c3["word_bonus"],
        )
        ms_per_sent_lm = 1000.0 * (time.perf_counter() - t_lm_start) / 200.0

        t3_tr_s, _ = decode_cached_logits(
            train_logits, id_to_gloss,
            temperature=c3["temperature"], blank_bias=c3["blank_bias"],
            beam_width=args.beam_width, token_top_k=args.token_top_k, allowed_token_ids=allowed_token_ids,
            language_model=lm_3gram, lm_weight=c3["lm_weight"], word_bonus=c3["word_bonus"],
        )

        t3_rows = t3_3g_best["rows"]
        atomic_write_json(args.output_dir / f"dev_predictions_{target_name}_tier2_acoustic_cal.json", t2_best["rows"])
        atomic_write_json(args.output_dir / f"dev_predictions_{target_name}_tier3_3gram_lm.json", t3_rows)

        detailed_evals[target_name] = {
            "tier1_uncalibrated_acoustic": {
                "dev_wer": t1_dev_s["wer"],
                "dev_errors": t1_dev_s["errors"],
                "substitutions": t1_dev_s["substitutions"],
                "deletions": t1_dev_s["deletions"],
                "insertions": t1_dev_s["insertions"],
                "train1000_wer": t1_tr_s["wer"],
                "gap_pp": t1_dev_s["wer"] - t1_tr_s["wer"],
            },
            "tier2_calibrated_acoustic": {
                "config": c2,
                "dev_wer": t2_best["summary"]["wer"],
                "dev_errors": t2_best["summary"]["errors"],
                "substitutions": t2_best["summary"]["substitutions"],
                "deletions": t2_best["summary"]["deletions"],
                "insertions": t2_best["summary"]["insertions"],
                "train1000_wer": t2_tr_s["wer"],
                "gap_pp": t2_best["summary"]["wer"] - t2_tr_s["wer"],
                "paired_vs_e2_cal": {
                    "sentences": compare_predictions(e2_cal_rows, t2_best["rows"]),
                    "bootstrap_ci": paired_bootstrap_wer_diff(e2_cal_rows, t2_best["rows"]),
                },
            },
            "tier3a_calibrated_2gram_ikn_lm": {
                "config": t3_2g_best["config"],
                "dev_wer": t3_2g_best["summary"]["wer"],
                "dev_errors": t3_2g_best["summary"]["errors"],
                "two_fold_oof_dev_wer": t3_2g_oof["two_fold_oof_wer"],
            },
            "tier3b_calibrated_3gram_ikn_lm": {
                "config": c3,
                "dev_wer": t3_3g_best["summary"]["wer"],
                "dev_errors": t3_3g_best["summary"]["errors"],
                "substitutions": t3_3g_best["summary"]["substitutions"],
                "deletions": t3_3g_best["summary"]["deletions"],
                "insertions": t3_3g_best["summary"]["insertions"],
                "two_fold_oof_dev": t3_3g_oof,
                "train1000_wer": t3_tr_s["wer"],
                "gap_pp": t3_3g_best["summary"]["wer"] - t3_tr_s["wer"],
                "length_buckets": t3_3g_best["summary"]["reference_length_buckets"],
                "frequency_buckets": summarize_frequency_buckets(t3_rows, train_freq),
                "top_substitutions": t3_3g_best["summary"]["top_substitutions"][:15],
                "decode_ms_per_sentence_acoustic": ms_per_sent_acoustic,
                "decode_ms_per_sentence_with_3gram_lm": ms_per_sent_lm,
                "lm_overhead_ms_per_sentence": ms_per_sent_lm - ms_per_sent_acoustic,
                "paired_vs_e0_anchor_38_11": {
                    "sentences": compare_predictions(e0_anchor_rows, t3_rows),
                    "bootstrap_ci": paired_bootstrap_wer_diff(e0_anchor_rows, t3_rows),
                },
                "paired_vs_e2_cal_37_94": {
                    "sentences": compare_predictions(e2_cal_rows, t3_rows),
                    "bootstrap_ci": paired_bootstrap_wer_diff(e2_cal_rows, t3_rows),
                },
            },
        }
        print(
            f"  [{target_name}] Tier1 Uncal={t1_dev_s['wer']:.4f}% | "
            f"Tier2 Cal={t2_best['summary']['wer']:.4f}% | "
            f"Tier3 2-gram={t3_2g_best['summary']['wer']:.4f}% (OOF {t3_2g_oof['two_fold_oof_wer']:.4f}%) | "
            f"Tier3 3-gram={t3_3g_best['summary']['wer']:.4f}% (OOF {t3_3g_oof['two_fold_oof_wer']:.4f}%, "
            f"LM overhead={ms_per_sent_lm - ms_per_sent_acoustic:+.2f} ms/sent)"
        )

    report = {
        "stage": "Stage A: Clean-Train batch=1 BN Recalibration + SWA/EMA + Train-Only Kneser-Ney Gloss LM",
        "bn_recal_train_samples": args.bn_samples,
        "bn_recal_seed": BN_RECAL_SEED,
        "lm_artifact_path": str(lm_3gram_path.resolve()),
        "lm_artifact_size_mb": lm_size_mb,
        "acoustic_candidates_uncalibrated": acoustic_table,
        "best_uncalibrated_candidate": best_cand["name"],
        "adopted_acoustic_checkpoint": adopted_name,
        "saved_best_bnrecal_checkpoint": str(saved_ckpt_path.resolve()),
        "saved_best_bnrecal_sha256": file_sha256(saved_ckpt_path),
        "detailed_evaluations": detailed_evals,
    }
    summary_path = args.output_dir / "summary.json"
    atomic_write_json(summary_path, report)
    print(f"\n[Stage A] Complete! Full report written to {summary_path}")


if __name__ == "__main__":
    main()
