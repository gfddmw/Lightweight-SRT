#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate exported ONNX acoustic + Gloss LM models on CSL-Daily Dev-1077 (WER + latency).

Never touches subset=='test'. Uses the exact frozen deployed decoder configuration:
  temperature=1.75, blank_bias=-0.40, beam_width=16, token_top_k=12,
  MBR: nbest_size=16, lm_weight=0.025, word_bonus=0.10, posterior_scale=0.50.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.student_model.evaluate_cslt import calibrate_ctc_logits
from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_nbest_decode
from src.student_model.evaluation.error_analysis import sentence_errors, summarize_errors
from src.student_model.evaluation.neural_gloss_lm import rescore_nbest_mbr


def score_lm_onnx(
    lm_sess: ort.InferenceSession,
    sequences: list[list[int]],
    bos_id: int = 2005,
    eos_id: int = 2006,
    pad_id: int = 0,
    max_len: int = 128,
) -> np.ndarray:
    if not sequences:
        return np.zeros((0,), dtype=np.float64)
    max_body = max(len(s) for s in sequences)
    seq_len = min(max_body + 1, max_len)
    bsz = len(sequences)
    input_ids = np.full((bsz, seq_len), pad_id, dtype=np.int64)
    target_ids = np.full((bsz, seq_len), pad_id, dtype=np.int64)
    lengths = np.zeros((bsz,), dtype=np.int64)
    for i, seq in enumerate(sequences):
        clipped = min(len(seq), seq_len - 1)
        input_ids[i, 0] = bos_id
        for j in range(clipped):
            tok = int(seq[j])
            input_ids[i, j + 1] = tok
            target_ids[i, j] = tok
        target_ids[i, clipped] = eos_id
        lengths[i] = clipped + 1
    log_probs = lm_sess.run(None, {"input_ids": input_ids})[0]  # [B, L, V]
    scores = np.zeros((bsz,), dtype=np.float64)
    for i in range(bsz):
        l_len = int(lengths[i])
        idx = np.arange(l_len)
        scores[i] = float(log_probs[i, idx, target_ids[i, :l_len]].sum())
    return scores


def evaluate_onnx_on_dev(
    acoustic_path: Path,
    lm_path: Path | None = None,
    limit: int = 1077,
    threads: int = 4,
    temperature: float = 1.75,
    blank_bias: float = -0.40,
    beam_width: int = 16,
    token_top_k: int = 12,
    lm_weight: float = 0.025,
    word_bonus: float = 0.10,
    posterior_scale: float = 0.50,
    greedy_only: bool = False,
) -> dict:
    index = json.loads(
        (PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json").read_text(encoding="utf-8")
    )
    dev_items = [(sid, meta) for sid, meta in index.items() if meta.get("subset") == "dev"][:limit]
    skel_dir = PROJECT_ROOT / "processed/csl_daily/skeletons77"

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    ac_sess = ort.InferenceSession(str(acoustic_path), so, providers=["CPUExecutionProvider"])
    lm_sess = None
    if lm_path is not None and not greedy_only:
        lm_so = ort.SessionOptions()
        lm_so.intra_op_num_threads = min(4, threads)
        lm_so.inter_op_num_threads = 1
        lm_so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        lm_sess = ort.InferenceSession(str(lm_path), lm_so, providers=["CPUExecutionProvider"])

    # Warmup
    dummy = np.zeros((1, 3, 64, 77, 1), dtype=np.float32)
    for _ in range(2):
        ac_sess.run(None, {"joints": dummy})

    ac_lat = []
    lm_lat = []
    ac_errors = []
    mbr_errors = []

    for idx, (sid, meta) in enumerate(dev_items):
        ref_ids = [int(t) for t in meta["gloss_ids"]]
        arr = np.load(skel_dir / f"{sid}.npy")
        if arr.ndim == 3 and arr.shape[1] == 77 and arr.shape[2] >= 3:
            x = np.transpose(arr[:, :, :3], (2, 0, 1))[None, :, :, :, None].astype(np.float32)
        else:
            x = arr[:3][None, :, :, :, None].astype(np.float32)

        t0 = time.perf_counter()
        logits_np = ac_sess.run(None, {"joints": x})[0]  # [1, T_out, 2005]
        ac_lat.append((time.perf_counter() - t0) * 1000.0)

        if greedy_only:
            ids = logits_np[0].argmax(axis=-1).tolist()
            pred, prev = [], -1
            for tok in ids:
                if tok != 2004 and tok != prev:
                    pred.append(tok)
                prev = tok
            ac_errors.append(sentence_errors(sid, ref_ids, pred, {}))
        else:
            logits_t = torch.from_numpy(logits_np)
            cal = calibrate_ctc_logits(
                logits_t,
                temperature=temperature,
                blank_bias=blank_bias,
                blank_id=2004,
            )[0]
            nbest = ctc_prefix_beam_nbest_decode(
                cal,
                blank_id=2004,
                beam_width=beam_width,
                token_top_k=token_top_k,
                nbest_size=16,
                allowed_token_ids=range(4, 2004),
            )
            top1 = nbest[0]["tokens"] if nbest else []
            ac_errors.append(sentence_errors(sid, ref_ids, top1, {}))
            if lm_sess is not None and len(nbest) > 1:
                seqs = [item["tokens"] for item in nbest]
                t_lm = time.perf_counter()
                lm_scores = score_lm_onnx(lm_sess, seqs)
                lm_lat.append((time.perf_counter() - t_lm) * 1000.0)
                winner = rescore_nbest_mbr(
                    nbest,
                    lm_scores.tolist(),
                    lm_weight=lm_weight,
                    word_bonus=word_bonus,
                    posterior_scale=posterior_scale,
                )
                mbr_errors.append(sentence_errors(sid, ref_ids, winner, {}))
            elif lm_sess is not None:
                mbr_errors.append(sentence_errors(sid, ref_ids, top1, {}))

        if (idx + 1) % 200 == 0 or idx + 1 == len(dev_items):
            cur = summarize_errors(ac_errors)
            msg = f"  [{idx+1}/{len(dev_items)}] ac_wer={cur['wer']:.2f}% ac_mean={np.mean(ac_lat):.1f}ms"
            if mbr_errors:
                cm = summarize_errors(mbr_errors)
                msg += f" mbr_wer={cm['wer']:.2f}% lm_mean={np.mean(lm_lat):.2f}ms"
            print(msg, flush=True)

    ac_sum = summarize_errors(ac_errors)
    res = {
        "acoustic_model": str(acoustic_path),
        "acoustic_mib": round(acoustic_path.stat().st_size / 1048576.0, 3),
        "num_sentences": len(dev_items),
        "threads": threads,
        "greedy_only": greedy_only,
        "acoustic_wer": ac_sum["wer"],
        "acoustic_errors": ac_sum,
        "acoustic_latency_ms": {
            "mean": float(np.mean(ac_lat)),
            "p50": float(np.percentile(ac_lat, 50)),
            "p95": float(np.percentile(ac_lat, 95)),
        },
    }
    if mbr_errors:
        mbr_sum = summarize_errors(mbr_errors)
        res["lm_model"] = str(lm_path)
        res["mbr_wer"] = mbr_sum["wer"]
        res["mbr_errors"] = mbr_sum
        res["lm_latency_ms"] = {
            "mean": float(np.mean(lm_lat)),
            "p50": float(np.percentile(lm_lat, 50)),
            "p95": float(np.percentile(lm_lat, 95)),
        }
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--acoustic", type=Path, required=True)
    parser.add_argument("--lm", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=1077)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--greedy-only", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    res = evaluate_onnx_on_dev(
        acoustic_path=args.acoustic,
        lm_path=args.lm,
        limit=args.limit,
        threads=args.threads,
        greedy_only=args.greedy_only,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
