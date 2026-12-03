#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""End-to-end CSL-Daily Test-1176 evaluation: Recognizer Gloss -> Bundled Android T5 INT8 ONNX.

Evaluates the exact ONNX INT8 sentence model bundled in ``android/app/src/main/assets/``
(``gloss_sentence_encoder_int8.onnx`` + ``gloss_sentence_decoder_int8.onnx``) using a
pure-Python port of ``ChineseT5Tokenizer.kt`` (verified 24/24 bit-for-bit against
``runtime-parity-fixtures.json`` before scoring Test-1176).

Compares three frozen Test-1176 inputs (zero tuning):
  1. ``d5_anchor_single_beam10`` (34.08% WER baseline)
  2. ``d5_soup_plus_pocket_lm_mbr`` (33.50% WER deployed upgrade)
  3. ``gold_gloss_upper_bound`` (reference gloss upper bound)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics
import sys
import time
import unicodedata

import numpy as np
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.deploy.export_onnx_models import _ort_t5_generate, sha256_file
from scripts.evaluation.run_local_sentence_evaluation import normalize_sentence, summarize_sentences
from src.common.teacher_cache import atomic_write_json
from src.student_model.evaluation import cslt_metrics
from src.student_model.evaluation.sentence_semantics import score_critical_facts, validate_critical_meaning

ASSETS_DIR = PROJECT_ROOT / "android/app/src/main/assets"
FIXTURES_PATH = PROJECT_ROOT / "android/app/src/androidTest/assets/runtime-parity-fixtures.json"
ANNOTATIONS_PATH = PROJECT_ROOT / "data/CSL/csl-daily.json"
D5_ANCHOR_PREDS = (
    PROJECT_ROOT / "output/stage_e_final_delivery_20261128/test_predictions_d5_conformer3_single_beam10.json"
)
D7_NEW_PREDS = (
    PROJECT_ROOT
    / "output/stage_d7_frozen_test_d5_soup_pocket_lm_20261203/test_predictions_d7_conformer_v2_single_plus_pocket_lm_mbr.json"
)
DEFAULT_OUT = (
    PROJECT_ROOT / "output/stage_d7_frozen_test_d5_soup_pocket_lm_20261203/end_to_end_t5_test1176_summary.json"
)

_RESERVED_RE = re.compile(r"\[unused[0-9]+]|extra[0-9]+|\[(?:PAD|UNK|CLS|SEP|MASK)]")
_SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [f"[unused{i}]" for i in range(1, 6)]


def _is_bert_whitespace(ch: str) -> bool:
    return ch in (" ", "\t", "\n", "\r") or unicodedata.category(ch) == "Zs"


def _is_control(ch: str) -> bool:
    if ch in ("\t", "\n", "\r"):
        return False
    return unicodedata.category(ch) in ("Cc", "Cf", "Co", "Cs", "Cn")


def _is_punctuation(ch: str) -> bool:
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(ch).startswith("P")


def _is_chinese(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0x2A700 <= cp <= 0x2B73F)
        or (0x2B740 <= cp <= 0x2B81F)
        or (0x2B820 <= cp <= 0x2CEAF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
    )


class AndroidCompatibleT5Tokenizer:
    """Exact pure-Python match for Android ``ChineseT5Tokenizer.kt``."""

    def __init__(self, vocab_json: dict) -> None:
        self.tokens: list[str] = list(vocab_json["tokens"])
        self.vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(self.tokens)}
        self.source_format: str = str(vocab_json.get("source_format", "boundaries"))
        self.max_source_tokens: int = int(vocab_json.get("max_source_tokens", 256))
        self.source_prefix: str = str(vocab_json.get("source_prefix", "手语译文："))

    def format_source(self, primary_gloss: str) -> str:
        primary = " ".join(primary_gloss.split())
        if not primary:
            raise ValueError("Empty primary recognition")
        sep = " [unused1] " if self.source_format == "boundaries" else " "
        return self.source_prefix + primary.replace(" ", sep)

    def _basic_tokenize(self, text: str) -> list[str]:
        cleaned_parts: list[str] = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or _is_control(ch):
                continue
            if _is_bert_whitespace(ch):
                cleaned_parts.append(" ")
            elif _is_chinese(ch):
                cleaned_parts.append(" ")
                cleaned_parts.append(ch)
                cleaned_parts.append(" ")
            else:
                cleaned_parts.append(ch)
        cleaned = "".join(cleaned_parts)
        out: list[str] = []
        for word in cleaned.split():
            if word in _SPECIAL_TOKENS:
                out.append(word)
                continue
            buf: list[str] = []
            for ch in word:
                if _is_punctuation(ch):
                    if buf:
                        out.append("".join(buf))
                        buf.clear()
                    out.append(ch)
                else:
                    buf.append(ch)
            if buf:
                out.append("".join(buf))
        return out

    def _wordpiece(self, word: str) -> list[int]:
        if word in _SPECIAL_TOKENS:
            return [self.vocab[word]]
        if len(word) > 100:
            return [100]
        pieces: list[int] = []
        start = 0
        n = len(word)
        while start < n:
            end = n
            found = None
            while end > start:
                sub = ("##" if start > 0 else "") + word[start:end]
                if sub in self.vocab:
                    found = self.vocab[sub]
                    break
                end -= 1
            if found is None:
                return [100]
            pieces.append(found)
            start = end
        return pieces

    def encode(self, primary_gloss: str) -> list[int]:
        text = self.format_source(primary_gloss)
        ids = [101]
        start = 0
        pos = 0
        n = len(text)
        while pos < n:
            matched = None
            for sp in _SPECIAL_TOKENS:
                if text.startswith(sp, pos):
                    matched = sp
                    break
            if matched is None:
                pos += 1
            else:
                for w in self._basic_tokenize(text[start:pos]):
                    ids.extend(self._wordpiece(w))
                ids.append(self.vocab[matched])
                pos += len(matched)
                start = pos
        for w in self._basic_tokenize(text[start:]):
            ids.extend(self._wordpiece(w))
        ids.append(102)
        if len(ids) > self.max_source_tokens:
            raise ValueError(f"Primary utterance exceeds max_source_tokens ({len(ids)} > {self.max_source_tokens})")
        return ids

    def decode(self, ids: list[int]) -> str:
        if 102 not in ids:
            raise ValueError("Generated sentence has no EOS")
        eos = ids.index(102)
        parts: list[str] = []
        for idx in ids[:eos]:
            if idx < 0 or idx >= len(self.tokens):
                raise ValueError(f"Token id out of range: {idx}")
            tok = self.tokens[idx]
            if 0 <= idx <= 103 or _RESERVED_RE.fullmatch(tok):
                raise ValueError(f"Reserved/unknown token in output: {idx} ({tok})")
            parts.append(tok[2:] if tok.startswith("##") else tok)
        raw = "".join(parts)
        return "".join(ch for ch in raw if not ch.isspace())


def verify_tokenizer_parity(tokenizer: AndroidCompatibleT5Tokenizer, fixtures_path: Path) -> int:
    fixtures = json.loads(fixtures_path.read_text(encoding="utf-8"))["records"]
    checked = 0
    for row in fixtures:
        if row.get("candidates"):
            continue
        got_ids = tokenizer.encode(row["gloss"])
        if got_ids != row["source_ids"]:
            raise RuntimeError(
                f"Tokenizer encode mismatch on {row['sample_id']}: got {got_ids} vs expected {row['source_ids']}"
            )
        got_text = tokenizer.decode(row["expected_ids"])
        if got_text != row["expected_text"]:
            raise RuntimeError(
                f"Tokenizer decode mismatch on {row['sample_id']}: got {got_text!r} vs expected {row['expected_text']!r}"
            )
        checked += 1
    return checked


def compute_bleu_1_to_4(refs: list[list[str]], hyps: list[list[str]]) -> dict[str, float]:
    weight_map = {
        "bleu1": (1.0, 0.0, 0.0, 0.0),
        "bleu2": (0.5, 0.5, 0.0, 0.0),
        "bleu3": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0),
        "bleu4": (0.25, 0.25, 0.25, 0.25),
    }
    return {k: float(cslt_metrics.calculate_corpus_bleu(refs, hyps, weights=w)) for k, w in weight_map.items()}


def paired_bootstrap_sentence_diff(
    base_rows: list[dict],
    cand_rows: list[dict],
    *,
    num_samples: int = 20000,
    seed: int = 42,
) -> dict:
    assert len(base_rows) == len(cand_rows)
    n = len(base_rows)
    rng = np.random.default_rng(seed)

    base_ref_lens = np.array([len(normalize_sentence(r["reference_text"])) for r in base_rows], dtype=np.float64)
    base_edits = np.array(
        [
            cslt_metrics.calculate_edit_distance(
                list(normalize_sentence(r["reference_text"])),
                list(normalize_sentence(r["sentence"])) if r["status"] == "success" else [],
            )
            for r in base_rows
        ],
        dtype=np.float64,
    )
    cand_edits = np.array(
        [
            cslt_metrics.calculate_edit_distance(
                list(normalize_sentence(r["reference_text"])),
                list(normalize_sentence(r["sentence"])) if r["status"] == "success" else [],
            )
            for r in cand_rows
        ],
        dtype=np.float64,
    )

    obs_cer_diff = float(100.0 * (cand_edits.sum() - base_edits.sum()) / base_ref_lens.sum())
    diffs = np.empty(num_samples, dtype=np.float64)
    batch = 2000
    for start in range(0, num_samples, batch):
        sz = min(batch, num_samples - start)
        idx = rng.integers(0, n, size=(sz, n))
        den = base_ref_lens[idx].sum(axis=1)
        num = (cand_edits[idx] - base_edits[idx]).sum(axis=1)
        diffs[start : start + sz] = 100.0 * num / den

    improved_sentences = int(np.sum(cand_edits < base_edits))
    regressed_sentences = int(np.sum(cand_edits > base_edits))
    return {
        "cer_observed_diff_pp": obs_cer_diff,
        "cer_ci95_low_pp": float(np.percentile(diffs, 2.5)),
        "cer_ci95_high_pp": float(np.percentile(diffs, 97.5)),
        "cer_prob_improved": float(np.mean(diffs < 0.0)),
        "delta_char_edits": int(cand_edits.sum() - base_edits.sum()),
        "improved_sentences": improved_sentences,
        "regressed_sentences": regressed_sentences,
        "unchanged_sentences": n - improved_sentences - regressed_sentences,
        "bootstrap_samples": num_samples,
        "seed": seed,
    }


def evaluate_system(
    name: str,
    samples: list[tuple[str, str, str]],  # (sample_id, input_gloss, ref_text)
    tokenizer: AndroidCompatibleT5Tokenizer,
    enc_sess: ort.InferenceSession,
    dec_sess: ort.InferenceSession,
    suppressed: np.ndarray,
    *,
    beam_width: int,
    max_target_tokens: int,
    start_id: int,
    eos_id: int,
) -> tuple[dict, list[dict]]:
    t0 = time.perf_counter()
    raw_rows: list[dict] = []
    guarded_rows: list[dict] = []
    latencies_ms: list[float] = []
    guard_rejections: dict[str, int] = {}

    for sid, gloss, ref_text in samples:
        gloss_clean = " ".join(gloss.split())
        if not gloss_clean:
            raw_row = {
                "sample_id": sid,
                "input_gloss": "",
                "reference_text": ref_text,
                "sentence": "",
                "status": "empty_recognition",
                "generation_ms": 0.0,
            }
            raw_rows.append(raw_row)
            guarded_rows.append(dict(raw_row))
            guard_rejections["empty_recognition"] = guard_rejections.get("empty_recognition", 0) + 1
            continue

        src_ids = tokenizer.encode(gloss_clean)
        tg0 = time.perf_counter()
        out_ids = _ort_t5_generate(
            enc_sess,
            dec_sess,
            src_ids,
            suppressed,
            beam_width=beam_width,
            max_target_tokens=max_target_tokens,
            start_id=start_id,
            eos_id=eos_id,
        )
        gen_ms = (time.perf_counter() - tg0) * 1000.0
        latencies_ms.append(gen_ms)

        try:
            sent = tokenizer.decode(out_ids)
            raw_status = "success" if sent else "empty_output"
        except Exception as exc:
            sent = ""
            raw_status = f"decode_error:{type(exc).__name__}"

        raw_row = {
            "sample_id": sid,
            "input_gloss": gloss_clean,
            "reference_text": ref_text,
            "sentence": sent,
            "status": raw_status,
            "generation_ms": round(gen_ms, 3),
        }
        raw_rows.append(raw_row)

        if raw_status == "success":
            g_fail = validate_critical_meaning(gloss_clean, sent, [])
            if g_fail is None:
                guarded_rows.append(dict(raw_row))
            else:
                guard_rejections[g_fail] = guard_rejections.get(g_fail, 0) + 1
                guarded_rows.append(dict(raw_row, status=g_fail))
        else:
            guard_rejections[raw_status] = guard_rejections.get(raw_status, 0) + 1
            guarded_rows.append(dict(raw_row))

    def _pack(rows: list[dict]) -> dict:
        s = summarize_sentences(rows)
        refs = [list(normalize_sentence(r["reference_text"])) for r in rows]
        hyps = [list(normalize_sentence(r["sentence"])) if r["status"] == "success" else [] for r in rows]
        s["character_bleu"] = compute_bleu_1_to_4(refs, hyps)
        s["critical_facts"] = score_critical_facts(
            [r["reference_text"] for r in rows],
            [r["sentence"] if r["status"] == "success" else "" for r in rows],
        )
        return s

    raw_sum = _pack(raw_rows)
    guarded_sum = _pack(guarded_rows)
    lat_sorted = sorted(latencies_ms)
    timing = {
        "count": len(lat_sorted),
        "mean_ms": float(statistics.mean(lat_sorted)) if lat_sorted else 0.0,
        "p50_ms": float(statistics.median(lat_sorted)) if lat_sorted else 0.0,
        "p95_ms": float(lat_sorted[int((len(lat_sorted) - 1) * 0.95)]) if lat_sorted else 0.0,
        "max_ms": float(lat_sorted[-1]) if lat_sorted else 0.0,
    }
    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"[E2E T5 INT8 b={beam_width}] {name:28s} | "
        f"RAW: BLEU4={raw_sum['character_bleu4']:.2f} ROUGE-L={raw_sum['character_rouge_l']:.2f} "
        f"CER={100*raw_sum['character_error_rate']:.2f}% exact={raw_sum['exact_sentences']}/{len(raw_rows)} | "
        f"GUARDED({guarded_sum['successful_samples']}/{len(raw_rows)}): BLEU4={guarded_sum['character_bleu4']:.2f} "
        f"ROUGE-L={guarded_sum['character_rouge_l']:.2f} | mean={timing['mean_ms']:.1f}ms [{elapsed}s]",
        flush=True,
    )
    return (
        {
            "raw_all_samples": raw_sum,
            "guarded_all_samples": guarded_sum,
            "guard_accepted": guarded_sum["successful_samples"],
            "guard_coverage": guarded_sum["successful_samples"] / len(raw_rows),
            "guard_rejections": guard_rejections,
            "desktop_4t_generation_ms": timing,
            "elapsed_sec": elapsed,
        },
        raw_rows,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=ASSETS_DIR)
    parser.add_argument("--d5-preds", type=Path, default=D5_ANCHOR_PREDS)
    parser.add_argument("--new-preds", type=Path, default=D7_NEW_PREDS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    manifest_path = args.assets_dir / "gloss_sentence_onnx_manifest.json"
    vocab_path = args.assets_dir / "gloss_sentence_vocab.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    vocab_json = json.loads(vocab_path.read_text(encoding="utf-8"))
    enc_path = args.assets_dir / manifest["encoder_asset"]
    dec_path = args.assets_dir / manifest["decoder_asset"]

    tokenizer = AndroidCompatibleT5Tokenizer(vocab_json)
    parity_checked = verify_tokenizer_parity(tokenizer, FIXTURES_PATH)
    print(f"[Parity] Pure-Python tokenizer matched Android fixtures: {parity_checked}/{parity_checked}", flush=True)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    enc_sess = ort.InferenceSession(str(enc_path), opts, providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(dec_path), opts, providers=["CPUExecutionProvider"])

    beam_width = int(manifest["beam_width"])
    max_target_tokens = int(manifest["max_target_tokens"])
    start_id = int(manifest["decoder_start_token_id"])
    eos_id = int(manifest["eos_token_id"])
    suppressed = np.array(manifest["suppressed_token_ids"], dtype=np.int64)

    # Warmup
    _ort_t5_generate(
        enc_sess,
        dec_sess,
        tokenizer.encode("手表 你"),
        suppressed,
        beam_width=beam_width,
        max_target_tokens=max_target_tokens,
        start_id=start_id,
        eos_id=eos_id,
    )

    annotations = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
    d5_rows = json.loads(args.d5_preds.read_text(encoding="utf-8"))
    new_rows = json.loads(args.new_preds.read_text(encoding="utf-8"))
    assert len(d5_rows) == 1176 and len(new_rows) == 1176
    assert [r["sample_id"] for r in d5_rows] == [r["sample_id"] for r in new_rows]

    d5_samples: list[tuple[str, str, str]] = []
    new_samples: list[tuple[str, str, str]] = []
    gold_samples: list[tuple[str, str, str]] = []
    for r_old, r_new in zip(d5_rows, new_rows):
        sid = r_old["sample_id"]
        ann = annotations[sid]
        assert ann["split"] == "test", f"Non-test sample in test predictions: {sid}"
        ref_text = "".join(ann["char"].split())
        d5_samples.append((sid, " ".join(r_old["hypothesis_words"]), ref_text))
        new_samples.append((sid, " ".join(r_new["hypothesis_words"]), ref_text))
        gold_samples.append((sid, " ".join(ann["gloss"].split()), ref_text))

    t_all = time.perf_counter()
    d5_res, d5_raw = evaluate_system(
        "d5_anchor_single_beam10",
        d5_samples,
        tokenizer,
        enc_sess,
        dec_sess,
        suppressed,
        beam_width=beam_width,
        max_target_tokens=max_target_tokens,
        start_id=start_id,
        eos_id=eos_id,
    )
    new_res, new_raw = evaluate_system(
        "d5_soup_plus_pocket_lm_mbr",
        new_samples,
        tokenizer,
        enc_sess,
        dec_sess,
        suppressed,
        beam_width=beam_width,
        max_target_tokens=max_target_tokens,
        start_id=start_id,
        eos_id=eos_id,
    )
    gold_res, _ = evaluate_system(
        "gold_gloss_upper_bound",
        gold_samples,
        tokenizer,
        enc_sess,
        dec_sess,
        suppressed,
        beam_width=beam_width,
        max_target_tokens=max_target_tokens,
        start_id=start_id,
        eos_id=eos_id,
    )

    boot_raw = paired_bootstrap_sentence_diff(d5_raw, new_raw, seed=42)
    print(
        f"[Paired Bootstrap RAW CER] new vs D5: {boot_raw['cer_observed_diff_pp']:+.4f}pp "
        f"95%CI=[{boot_raw['cer_ci95_low_pp']:+.4f}, {boot_raw['cer_ci95_high_pp']:+.4f}] "
        f"(P_imp={boot_raw['cer_prob_improved']:.4f}, improved={boot_raw['improved_sentences']} "
        f"vs regressed={boot_raw['regressed_sentences']})",
        flush=True,
    )

    payload = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_split": "test",
        "num_sentences": 1176,
        "tokenizer_fixture_parity_checked": parity_checked,
        "t5_onnx_bundle": {
            "encoder_asset": enc_path.name,
            "encoder_sha256": sha256_file(enc_path),
            "decoder_asset": dec_path.name,
            "decoder_sha256": sha256_file(dec_path),
            "beam_width": beam_width,
            "max_target_tokens": max_target_tokens,
            "use_recognition_alternatives": bool(manifest.get("use_recognition_alternatives", False)),
            "intra_op_threads": args.threads,
        },
        "sources": {
            "d5_anchor_predictions": str(args.d5_preds.resolve()),
            "d5_soup_pocket_lm_predictions": str(args.new_preds.resolve()),
        },
        "systems": {
            "d5_anchor_single_beam10": d5_res,
            "d5_soup_plus_pocket_lm_mbr": new_res,
            "gold_gloss_upper_bound": gold_res,
        },
        "paired_bootstrap_new_vs_d5_raw": boot_raw,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
    }
    atomic_write_json(args.output, payload)
    print(f"Saved summary to {args.output} in {payload['total_elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
