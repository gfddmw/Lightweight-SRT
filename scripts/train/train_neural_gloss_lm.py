#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train a strict Train-only Causal Transformer Gloss LM and run Top-N beam rescoring.

Zero Dev/Test leakage:
- Language model training and internal perplexity early-stopping split ONLY
  ``subset == "train"`` (95% train / 5% internal val).
- N-best rescoring reports BOTH full-grid and unbiased 2-fold out-of-fold Dev CV.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.common.teacher_cache import atomic_write_json
from src.student_model.evaluate_cslt import calibrate_ctc_logits, prepare_evaluation_input
from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_nbest_decode
from src.student_model.evaluation.cslt_metrics import calculate_wer
from src.student_model.evaluation.error_analysis import (
    compare_predictions,
    sentence_errors,
    summarize_errors,
)
from src.student_model.evaluation.neural_gloss_lm import (
    NeuralGlossLM,
    rescore_nbest_hypotheses,
)
from scripts.evaluation.evaluate_cslt_generalization_gap import (
    load_student_from_checkpoint,
    paired_bootstrap_wer_diff,
)


class GlossSequenceDataset(Dataset):
    """Packs gloss ID sequences as ``[BOS, y_1, ..., y_m] -> [y_1, ..., y_m, EOS]``."""

    def __init__(self, sequences: list[list[int]], bos_id: int, eos_id: int, max_len: int = 128):
        self.sequences = [list(map(int, s[: max_len - 1])) for s in sequences if s]
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        seq = self.sequences[idx]
        return [self.bos_id] + seq, seq + [self.eos_id]


def collate_lm_batch(batch: list[tuple[list[int], list[int]]], pad_id: int = 0):
    max_len = max(len(inp) for inp, _ in batch)
    bsz = len(batch)
    inp_t = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    tgt_t = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, (inp, tgt) in enumerate(batch):
        n = len(inp)
        inp_t[i, :n] = torch.tensor(inp, dtype=torch.long)
        tgt_t[i, :n] = torch.tensor(tgt, dtype=torch.long)
    return inp_t, tgt_t


def load_train_only_gloss_sequences(global_index_path: Path) -> list[list[int]]:
    """Extract gloss sequences strictly from ``subset == 'train'``."""
    global_index = json.loads(global_index_path.read_text(encoding="utf-8"))
    train_seqs = []
    for sample_id in sorted(global_index.keys()):
        meta = global_index[sample_id]
        if meta.get("subset") == "train":
            seq = meta.get("gloss_ids")
            if seq:
                train_seqs.append([int(x) for x in seq])
    if not train_seqs:
        raise ValueError("No non-empty train gloss sequences found")
    return train_seqs


def train_neural_lm(
    *,
    global_index_path: Path,
    out_dir: Path,
    vocab_size: int = 2005,
    d_model: int = 256,
    nhead: int = 4,
    num_layers: int = 3,
    dim_feedforward: int = 768,
    dropout: float = 0.25,
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    label_smoothing: float = 0.1,
    seed: int = 20261127,
    device: torch.device,
) -> tuple[NeuralGlossLM, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    all_train = load_train_only_gloss_sequences(global_index_path)
    indices = list(range(len(all_train)))
    rng.shuffle(indices)
    val_count = max(1, int(round(0.05 * len(all_train))))
    val_seqs = [all_train[i] for i in indices[:val_count]]
    tr_seqs = [all_train[i] for i in indices[val_count:]]

    model = NeuralGlossLM(
        vocab_size=vocab_size,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
    ).to(device)

    tr_ds = GlossSequenceDataset(tr_seqs, model.bos_id, model.eos_id)
    val_ds = GlossSequenceDataset(val_seqs, model.bos_id, model.eos_id)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate_lm_batch)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_lm_batch)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)

    best_val_nll = math.inf
    best_epoch = 0
    best_ckpt = out_dir / "best_neural_gloss_lm.pt"
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_tokens = 0
        for inp, tgt in tr_loader:
            inp = inp.to(device)
            tgt = tgt.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inp)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                tgt.reshape(-1),
                ignore_index=-100,
                label_smoothing=label_smoothing,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            valid = int((tgt != -100).sum().item())
            tr_loss_sum += float(loss.item()) * valid
            tr_tokens += valid
        scheduler.step()

        model.eval()
        val_nll_sum = 0.0
        val_tokens = 0
        with torch.no_grad():
            for inp, tgt in val_loader:
                inp = inp.to(device)
                tgt = tgt.to(device)
                logits = model(inp)
                nll = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    tgt.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                val_nll_sum += float(nll.item())
                val_tokens += int((tgt != -100).sum().item())

        tr_loss = tr_loss_sum / max(tr_tokens, 1)
        val_nll = val_nll_sum / max(val_tokens, 1)
        val_ppl = math.exp(min(val_nll, 20.0))
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_nll": val_nll, "val_ppl": val_ppl})
        if val_nll < best_val_nll:
            best_val_nll = val_nll
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "vocab_size": vocab_size,
                        "d_model": d_model,
                        "nhead": nhead,
                        "num_layers": num_layers,
                        "dim_feedforward": dim_feedforward,
                        "dropout": dropout,
                    },
                    "best_epoch": best_epoch,
                    "best_val_nll": best_val_nll,
                    "best_val_ppl": val_ppl,
                    "train_sequences": len(tr_seqs),
                    "val_sequences": len(val_seqs),
                },
                best_ckpt,
            )
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"[NeuralLM] Epoch {epoch:02d}/{epochs} | train_loss={tr_loss:.4f} | "
                f"val_nll={val_nll:.4f} | val_ppl={val_ppl:.2f} | best={math.exp(min(best_val_nll, 20.0)):.2f} (ep{best_epoch})",
                flush=True,
            )

    payload = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    summary = {
        "checkpoint": str(best_ckpt),
        "params": sum(p.numel() for p in model.parameters()),
        "train_only_total": len(all_train),
        "train_split": len(tr_seqs),
        "val_split": len(val_seqs),
        "best_epoch": best_epoch,
        "best_val_nll": best_val_nll,
        "best_val_ppl": math.exp(min(best_val_nll, 20.0)),
        "elapsed_sec": time.perf_counter() - t0,
        "history": history,
    }
    atomic_write_json(out_dir / "train_summary.json", summary)
    return model, summary


def load_neural_lm(ckpt_path: Path, device: torch.device) -> NeuralGlossLM:
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = payload["config"]
    model = NeuralGlossLM(**cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def cache_dev_logits(
    ckpt_path: Path,
    skeleton_layout: str,
    skeleton_dir: str | None,
    global_index_path: Path,
    device: torch.device,
) -> list[dict]:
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


def build_logprob_ensemble(list_of_items: list[list[dict]], weights: list[float], temps: list[float]) -> list[dict]:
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


def evaluate_neural_lm_rescoring(
    *,
    items: list[dict],
    lm: NeuralGlossLM,
    device: torch.device,
    id_to_gloss: dict[int, str],
    allowed: set[int],
    temp: float = 1.0,
    blank_bias: float = 0.0,
    beam_width: int = 24,
    nbest_size: int = 24,
    token_top_k: int = 15,
    lm_weights: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45),
    word_bonuses: tuple[float, ...] = (-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 1.8),
    baseline_rows: list[dict] | None = None,
) -> dict:
    """Extract Top-N acoustic CTC beams, score with NeuralGlossLM, and run 2-fold OOF CV."""
    t0 = time.perf_counter()
    nbests = []
    lm_scores_all = []
    refs = []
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
        refs.append(it["ref_ids"])

    # Batch-score N-best hypotheses on GPU for speed
    flat_seqs = []
    offsets = []
    for nb in nbests:
        start = len(flat_seqs)
        for cand in nb:
            flat_seqs.append(cand["tokens"])
        offsets.append((start, len(flat_seqs)))

    flat_scores = []
    chunk = 512
    for s in range(0, len(flat_seqs), chunk):
        flat_scores.extend(lm.score_sequences(flat_seqs[s : s + chunk], device))
    for start, end in offsets:
        lm_scores_all.append(flat_scores[start:end])

    # Acoustic top-1 baseline & N-best oracle WER
    acoustic_hyps = [nb[0]["tokens"] for nb in nbests]
    oracle_hyps = []
    for ref, nb in zip(refs, nbests):
        best_h = min(nb, key=lambda c: calculate_wer([ref], [c["tokens"]]))
        oracle_hyps.append(best_h["tokens"])
    acoustic_wer = float(calculate_wer(refs, acoustic_hyps))
    oracle_wer = float(calculate_wer(refs, oracle_hyps))

    def eval_indices(idxs: list[int], lmw: float, wb: float) -> tuple[float, list[list[int]]]:
        r_sub = [refs[i] for i in idxs]
        h_sub = [
            rescore_nbest_hypotheses(nbests[i], lm_scores_all[i], lm_weight=lmw, word_bonus=wb)
            for i in idxs
        ]
        return float(calculate_wer(r_sub, h_sub)), h_sub

    all_idx = list(range(len(items)))
    fold0 = [i for i in all_idx if i % 2 == 0]
    fold1 = [i for i in all_idx if i % 2 == 1]

    # Full-grid search
    full_best = None
    grid_records = []
    for lmw in lm_weights:
        for wb in word_bonuses:
            w, _ = eval_indices(all_idx, lmw, wb)
            grid_records.append({"lm_weight": lmw, "word_bonus": wb, "wer": w})
            if full_best is None or w < full_best["wer"]:
                full_best = {"lm_weight": lmw, "word_bonus": wb, "wer": w}

    # Unbiased 2-fold out-of-fold Dev CV
    best_f0 = min(
        ((eval_indices(fold0, lmw, wb)[0], lmw, wb) for lmw in lm_weights for wb in word_bonuses),
        key=lambda t: t[0],
    )
    best_f1 = min(
        ((eval_indices(fold1, lmw, wb)[0], lmw, wb) for lmw in lm_weights for wb in word_bonuses),
        key=lambda t: t[0],
    )
    oof_hyps = [None] * len(items)
    for i in fold1:
        oof_hyps[i] = rescore_nbest_hypotheses(nbests[i], lm_scores_all[i], lm_weight=best_f0[1], word_bonus=best_f0[2])
    for i in fold0:
        oof_hyps[i] = rescore_nbest_hypotheses(nbests[i], lm_scores_all[i], lm_weight=best_f1[1], word_bonus=best_f1[2])

    full_best_hyps = [
        rescore_nbest_hypotheses(nbests[i], lm_scores_all[i], lm_weight=full_best["lm_weight"], word_bonus=full_best["word_bonus"])
        for i in all_idx
    ]

    ac_rows = [sentence_errors(it["vid"], it["ref_ids"], h, id_to_gloss, it["input_len"]) for it, h in zip(items, acoustic_hyps)]
    full_rows = [sentence_errors(it["vid"], it["ref_ids"], h, id_to_gloss, it["input_len"]) for it, h in zip(items, full_best_hyps)]
    oof_rows = [sentence_errors(it["vid"], it["ref_ids"], h, id_to_gloss, it["input_len"]) for it, h in zip(items, oof_hyps)]

    result = {
        "beam_width": beam_width,
        "nbest_size": nbest_size,
        "temp": temp,
        "blank_bias": blank_bias,
        "acoustic_top1": summarize_errors(ac_rows),
        "nbest_oracle_wer": oracle_wer,
        "full_grid_best_params": full_best,
        "full_grid_best_summary": summarize_errors(full_rows),
        "oof_2fold_params": {
            "fold0_fit_for_fold1": {"lm_weight": best_f0[1], "word_bonus": best_f0[2], "fit_wer": best_f0[0]},
            "fold1_fit_for_fold0": {"lm_weight": best_f1[1], "word_bonus": best_f1[2], "fit_wer": best_f1[0]},
        },
        "oof_2fold_summary": summarize_errors(oof_rows),
        "paired_oof_vs_acoustic": compare_predictions(ac_rows, oof_rows),
        "bootstrap_oof_vs_acoustic": paired_bootstrap_wer_diff(ac_rows, oof_rows, seed=42),
        "elapsed_sec": time.perf_counter() - t0,
        "oof_rows": oof_rows,
        "full_rows": full_rows,
    }
    if baseline_rows is not None:
        result["paired_oof_vs_baseline"] = compare_predictions(baseline_rows, oof_rows)
        result["bootstrap_oof_vs_baseline"] = paired_bootstrap_wer_diff(baseline_rows, oof_rows, seed=42)
    return result


def parse_model_spec(spec: str) -> dict:
    """Parse ``path|layout|skel_dir_or_none|weight|temp``."""
    parts = spec.split("|")
    if len(parts) != 5:
        raise ValueError(f"Expected 5 pipe-separated fields in --model_spec, got: {spec}")
    ckpt, layout, skel_dir, weight, temp = parts
    return {
        "checkpoint": Path(ckpt),
        "layout": layout,
        "skeleton_dir": None if skel_dir.lower() in ("", "none") else skel_dir,
        "weight": float(weight),
        "temp": float(temp),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global_index", type=Path, default=PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json")
    parser.add_argument("--vocab_path", type=Path, default=PROJECT_ROOT / "data/csl_daily/vocabularies/gloss_vocab.json")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--lm_checkpoint", type=Path, default=None, help="Skip training and load existing NeuralGlossLM.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--dim_feedforward", type=int, default=768)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--beam_width", type=int, default=24)
    parser.add_argument("--nbest_size", type=int, default=24)
    parser.add_argument("--blank_bias", type=float, default=0.0)
    parser.add_argument("--single_temp", type=float, default=1.0)
    parser.add_argument("--model_spec", action="append", default=[], help="path|layout|skel_dir_or_none|weight|temp")
    parser.add_argument("--eval_name", type=str, default="target")
    parser.add_argument("--baseline_rows_json", type=Path, default=None)
    args = parser.parse_args()

    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.75)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.lm_checkpoint is not None and args.lm_checkpoint.is_file():
        print(f"[NeuralLM] Loading existing LM from {args.lm_checkpoint}", flush=True)
        lm = load_neural_lm(args.lm_checkpoint, device)
        train_summary = {"loaded_from": str(args.lm_checkpoint)}
    else:
        lm, train_summary = train_neural_lm(
            global_index_path=args.global_index,
            out_dir=args.out_dir,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dim_feedforward=args.dim_feedforward,
            dropout=args.dropout,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            device=device,
        )

    if not args.model_spec:
        print(json.dumps(train_summary, ensure_ascii=False, indent=2))
        return

    vocab = json.loads(args.vocab_path.read_text(encoding="utf-8"))["vocab"]
    id_to_gloss = {v: k for k, v in vocab.items()}
    allowed = {tid for tid in id_to_gloss if tid >= 4}
    baseline_rows = None
    if args.baseline_rows_json and args.baseline_rows_json.is_file():
        baseline_rows = json.loads(args.baseline_rows_json.read_text(encoding="utf-8"))

    specs = [parse_model_spec(s) for s in args.model_spec]
    cached_list = []
    for sp in specs:
        print(f"[NeuralLM-Eval] Caching Dev logits: {sp['checkpoint'].parent.name} ({sp['layout']})", flush=True)
        cached_list.append(cache_dev_logits(sp["checkpoint"], sp["layout"], sp["skeleton_dir"], args.global_index, device))

    if len(cached_list) == 1:
        items = cached_list[0]
        eval_temp = specs[0]["temp"] if args.single_temp == 1.0 else args.single_temp
    else:
        items = build_logprob_ensemble(
            cached_list,
            [sp["weight"] for sp in specs],
            [sp["temp"] for sp in specs],
        )
        eval_temp = 1.0

    res = evaluate_neural_lm_rescoring(
        items=items,
        lm=lm,
        device=device,
        id_to_gloss=id_to_gloss,
        allowed=allowed,
        temp=eval_temp,
        blank_bias=args.blank_bias,
        beam_width=args.beam_width,
        nbest_size=args.nbest_size,
        baseline_rows=baseline_rows,
    )
    oof_rows = res.pop("oof_rows")
    full_rows = res.pop("full_rows")
    atomic_write_json(args.out_dir / f"{args.eval_name}_oof_predictions.json", oof_rows)
    atomic_write_json(args.out_dir / f"{args.eval_name}_full_predictions.json", full_rows)
    summary_payload = {
        "eval_name": args.eval_name,
        "models": [
            {k: str(v) if isinstance(v, Path) else v for k, v in sp.items()}
            for sp in specs
        ],
        "lm_train": train_summary,
        "rescoring": res,
    }
    atomic_write_json(args.out_dir / f"{args.eval_name}_rescoring_summary.json", summary_payload)
    print(
        f"[NeuralLM-Eval] {args.eval_name}: Acoustic={res['acoustic_top1']['wer']:.4f}% | "
        f"Oracle@{args.nbest_size}={res['nbest_oracle_wer']:.4f}% | "
        f"NeuralLM Full={res['full_grid_best_summary']['wer']:.4f}% | "
        f"NeuralLM 2-Fold OOF={res['oof_2fold_summary']['wer']:.4f}% "
        f"(dWER={res['bootstrap_oof_vs_acoustic']['observed_diff_pp']:+.4f} pp, "
        f"P={res['bootstrap_oof_vs_acoustic']['prob_improved']:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
