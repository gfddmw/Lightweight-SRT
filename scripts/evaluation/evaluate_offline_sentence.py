"""Evaluate frozen Android sentence assets on the previously scoped first 100 Test clips.

Uses actual Lite 1.13.1 and unpadded single inputs, including Android EOS failure
rules. Reuses stored CTC outputs; does not call online services or retrain.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if os.name == "nt":
    _dll_directory = os.add_dll_directory(str(Path(sys.executable).resolve().parent))
sys.path.insert(0, str(ROOT))
import torch
from torch.jit.mobile import _load_for_lite_interpreter
from scripts.evaluation.run_local_sentence_evaluation import sha256, write_json, summarize_sentences


def encode(gloss, vocab):
    tokens = gloss.split()
    if vocab["source_mode"] == "characters":
        tokens = [c for i, word in enumerate(tokens) for c in (["<sep>"] if i else []) + list(word)]
    if not tokens or len(tokens) >= vocab["max_source_tokens"]:
        raise ValueError("input_too_long_or_empty")
    indices = {t: i for i, t in enumerate(vocab["source_tokens"])}
    return [indices.get(t, 3) for t in tokens] + [2]


def decode(ids, vocab):
    if 2 not in ids:
        raise ValueError("missing_eos")
    output = []
    for token in ids:
        if token == 2:
            break
        if token < 0 or token >= len(vocab["target_tokens"]) or token == 3 or (vocab["source_mode"] == "characters" and token == 4):
            raise ValueError("invalid_token")
        if token >= 4:
            output.append(vocab["target_tokens"][token])
    text = "".join(output).strip()
    if not text:
        raise ValueError("empty_sentence")
    return text


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, required=True)
    parser.add_argument("--recognition", type=Path, default=ROOT / "output/sentence-evaluation-20261031-v3/recognition.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    assert torch.__version__.split("+")[0] == "1.13.1"
    torch.set_num_threads(2)
    assets = args.assets_dir
    manifest = json.loads((assets / "gloss_sentence_manifest.json").read_text(encoding="utf-8"))
    vocab = json.loads((assets / "gloss_sentence_vocab.json").read_text(encoding="utf-8"))
    assert sha256(assets / "gloss_sentence_small.ptl") == manifest["model_sha256"]
    assert sha256(assets / "gloss_sentence_vocab.json") == manifest["vocabulary_sha256"]
    stored = json.loads(args.recognition.read_text(encoding="utf-8"))
    rows = sorted(stored["records"], key=lambda r: r["sample_id"])[:100]
    assert len(rows) == 100
    start = time.perf_counter()
    lite = _load_for_lite_interpreter(str(assets / "gloss_sentence_small.ptl"))
    load_ms = (time.perf_counter() - start) * 1000
    lite(torch.tensor([encode(rows[0]["predicted_gloss"], vocab)], dtype=torch.long))
    summaries = {}
    for setting, field in [("recognized_gloss", "predicted_gloss"), ("gold_gloss", "reference_gloss")]:
        results, latencies = [], []
        for row in rows:
            record = {"sample_id": row["sample_id"], "reference_text": row["reference_text"],
                      "input_gloss": row[field], "status": "success", "sentence": ""}
            start = time.perf_counter()
            try:
                source = torch.tensor([encode(row[field], vocab)], dtype=torch.long)
                ids = lite(source)[0].tolist()
                record["sentence"] = decode(ids, vocab)
            except ValueError as error:
                record["status"] = str(error)
            record["generation_ms"] = (time.perf_counter() - start) * 1000
            latencies.append(record["generation_ms"])
            results.append(record)
        summary = summarize_sentences(results)
        summary["desktop_generation_ms"] = {"mean": statistics.mean(latencies), "p50": statistics.median(latencies),
                                            "p95": sorted(latencies)[94], "max": max(latencies)}
        summary["failure_counts"] = {s: sum(r["status"] == s for r in results) for s in sorted({r["status"] for r in results}) if s != "success"}
        summaries[setting] = summary
        write_json(args.output_dir / (setting + ".json"), results)
    report = {"complete": True, "selection": "same first 100 sorted Test IDs as prior online evaluation; no tuning",
              "scope": "desktop CPU, 2 threads, actual packaged Lite; recognition reused from prior fixed-feature evaluation; no phone/camera/endpointer",
              "model_load_ms": load_ms, "model_sha256": manifest["model_sha256"], "vocabulary_sha256": manifest["vocabulary_sha256"],
              "recognition_sha256": sha256(args.recognition), "checkpoint_epoch": manifest["checkpoint_epoch"],
              "runtime": torch.__version__, "summaries": summaries,
              "accuracy_note": "Exact match, BLEU and ROUGE are text metrics, not semantic correctness rates. Gold gloss isolates generation errors."}
    write_json(args.output_dir / "evaluation-summary.json", report)
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
