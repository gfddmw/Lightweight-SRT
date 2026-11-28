"""Evaluate actual Lite precision/beam candidates on frozen Dev inputs only."""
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
from scripts.deploy.export_chinese_sentence_t5 import decode_ids, sha256, read, write
from scripts.evaluation.run_local_sentence_evaluation import summarize_sentences
from src.student_model.evaluation.sentence_semantics import score_critical_facts, validate_critical_meaning


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, required=True)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gold-limit", type=int, default=0, help="Fixed evenly spaced gold-Dev pilot; zero evaluates all")
    args = parser.parse_args()
    assert torch.__version__.split("+")[0] == "1.13.1"
    torch.set_num_threads(2)
    selection = read(args.selection_dir / "selection-manifest.json")
    assert selection["complete"] and selection["split"] == "dev" and not selection["test_used"]
    manifest = read(args.assets_dir / "gloss_sentence_manifest.json")
    assert manifest["checkpoint_sha256"] == selection["selected_checkpoint_sha256"]
    guard_hash = sha256(ROOT / "src/student_model/evaluation/sentence_semantics.py")
    assert manifest["guard_source_sha256"] == guard_hash
    assert sha256(args.assets_dir / "gloss_sentence_small.ptl") == manifest["model_sha256"]
    assert sha256(args.assets_dir / "gloss_sentence_vocab.json") == manifest["vocabulary_sha256"]
    vocab = read(args.assets_dir / "gloss_sentence_vocab.json")
    if manifest["precision"] == "dynamic_qint8":
        torch.backends.quantized.engine = "fbgemm"
    start = time.perf_counter()
    lite = _load_for_lite_interpreter(str(args.assets_dir / "gloss_sentence_small.ptl"))
    load_ms = (time.perf_counter()-start)*1000
    summaries, input_hashes, evaluated_ids = {}, {}, {}
    for setting in ["gold_gloss", "recognized_gloss"]:
        source_path = args.selection_dir / (Path(selection["selected"]["checkpoint"]).stem + "-" + setting + ".json")
        rows = read(source_path)
        input_hashes[setting] = sha256(source_path)
        if setting == "gold_gloss" and args.gold_limit and len(rows) > args.gold_limit:
            assert args.gold_limit >= 2
            rows = [rows[int(i*(len(rows)-1)/(args.gold_limit-1))] for i in range(args.gold_limit)]
        evaluated_ids[setting] = [row["sample_id"] for row in rows]
        records, times = [], []
        for row in rows:
            raw, status = "", "success"
            if not row["input_gloss"].strip():
                status, elapsed = "empty_recognition", 0.
            else:
                source_ids = row["source_ids"]
                assert 1 < len(source_ids) <= vocab["max_source_tokens"]
                source = torch.tensor([source_ids], dtype=torch.long)
                if not records:
                    lite(source)
                start = time.perf_counter()
                output = lite(source)[0].tolist()
                elapsed = (time.perf_counter()-start)*1000
                try:
                    raw = decode_ids(output, vocab["tokens"])
                except ValueError as error:
                    status = str(error)
            failure = validate_critical_meaning(row["input_gloss"], raw, [(c["gloss"],c["relative_weight"]) for c in row.get("candidates", [])]) if status == "success" else status
            records.append({"sample_id": row["sample_id"], "reference_text": row["reference_text"], "input_gloss": row["input_gloss"],
                            "candidates": row.get("candidates", []), "sentence": raw, "status": status,
                            "guard_failure": failure, "generation_ms": elapsed})
            times.append(elapsed)
        summary = summarize_sentences(records)
        summary["critical_facts"] = score_critical_facts([r["reference_text"] for r in records], [r["sentence"] for r in records])
        guarded = [dict(r, sentence=r["sentence"] if not r["guard_failure"] else "", status="success" if not r["guard_failure"] else "rejected") for r in records]
        summary["guarded_all_samples"] = summarize_sentences(guarded)
        summary["guarded_all_samples"]["critical_facts"] = score_critical_facts([r["reference_text"] for r in guarded], [r["sentence"] for r in guarded])
        summary["guard_accepted"] = sum(not r["guard_failure"] for r in records)
        summary["guard_coverage"] = summary["guard_accepted"]/len(records)
        summary["desktop_generation_ms"] = {"mean": statistics.mean(times), "p50": statistics.median(times), "p95": sorted(times)[int((len(times)-1)*.95)], "max": max(times)}
        summaries[setting] = summary
        write(args.output_dir / (setting + ".json"), records)
        print(json.dumps({"setting": setting, "bleu4": summary["character_bleu4"], "coverage": summary["guard_coverage"], "mean_ms": statistics.mean(times)}), flush=True)
    write(args.output_dir / "evaluation-summary.json", {"complete": True, "split": "dev", "test_used": False, "assets_dir": str(args.assets_dir),
                                                        "model_sha256": manifest["model_sha256"], "precision": manifest["precision"],
                                                        "beam_width": manifest["configuration"]["beam_width"], "model_load_ms": load_ms,
                                                        "guard_source_sha256": guard_hash, "source_inputs_sha256": input_hashes,
                                                        "evaluated_ids": evaluated_ids,
                                                        "selection_manifest_sha256": sha256(args.selection_dir / "selection-manifest.json"),
                                                        "runtime": torch.__version__, "summaries": summaries,
                                                        "scope": "actual Lite generation and guard, fixed Dev, desktop CPU2 threads; no phone/camera"})


if __name__ == "__main__":
    main()
