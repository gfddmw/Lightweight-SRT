"""Freeze a completed T5 checkpoint using post-guard Dev-only quality proxies."""
import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".tools/sentence-training-libs"))
sys.path.insert(0, str(ROOT))
if os.name == "nt":
    _dll_directory = os.add_dll_directory(str(Path(sys.executable).resolve().parent))
import torch
from transformers import T5Config, T5ForConditionalGeneration
from scripts.train.finetune_chinese_sentence_t5 import read_recognition, tokenize, evaluate, sha256, write_json
from src.common.sentence_training_data import load_tokenizer
from src.student_model.evaluation.sentence_semantics import score_critical_facts
from src.student_model.evaluation.sentence_similarity import ChineseSentenceSimilarity, quality_selection_score


def enrich(summary, records, similarity):
    references = [r["reference_text"] for r in records]
    raw = [r["sentence"] for r in records]
    guarded = [r["sentence"] if not r["guard_failure"] else "" for r in records]
    raw_scores = similarity.score_pairs(references, raw)
    final_scores = similarity.score_pairs(references, guarded)
    summary["semantic_cosine_mean"] = sum(raw_scores)/len(records)
    final = summary["guarded_all_samples"]
    final["semantic_cosine_mean"] = sum(final_scores)/len(records)
    if "critical_facts" not in final:
        final["critical_facts"] = score_critical_facts(references, guarded)
    final["quality_selection_score"] = quality_selection_score(final["character_bleu4"], final["critical_facts"]["critical_exact_rate"], final["semantic_cosine_mean"])
    summary["reference_exact_rejected"] = sum(r["sentence"] == r["reference_text"] and bool(r["guard_failure"]) for r in records)
    for row, raw_score, score in zip(records, raw_scores, final_scores):
        row.update(semantic_cosine=raw_score, accepted_semantic_cosine=score)
    return summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--dev-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--similarity-model", type=Path, default=ROOT / "pretrained/bge_small_zh_v15_7999e1d")
    parser.add_argument("--checkpoints", nargs="+", default=["best-clean.pt", "best.pt"])
    args = parser.parse_args()
    assert json.loads((args.training_dir / "training-complete.json").read_text(encoding="utf-8"))["complete"]
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.3)
        torch.backends.cuda.matmul.allow_tf32 = False
    annotations = json.loads((ROOT / "data/CSL/csl-daily.json").read_text(encoding="utf-8"))
    config = json.loads((args.training_dir / "config.json").read_text(encoding="utf-8"))
    tokenizer = load_tokenizer(args.training_dir / "tokenizer")
    dev = tokenize([{"sample_id": k, "gloss": v["gloss"], "target": "".join(v["char"].split()), "candidates": []}
                    for k,v in sorted(annotations.items()) if v["split"] == "dev"], tokenizer, config["max_source_tokens"], config["max_target_tokens"],source_format=config.get('source_format','boundaries'))
    cached = read_recognition(args.dev_cache, "dev", annotations)
    recognized = tokenize([{"sample_id": r["sample_id"], "gloss": r["predicted_gloss"], "target": r["reference_text"],
                            "candidates": r.get("candidates", []), "kind": "recognized_dev"} for r in cached], tokenizer, config["max_source_tokens"], config["max_target_tokens"],source_format=config.get('source_format','boundaries'),use_alternatives=config.get('use_recognition_alternatives',True))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    similarity = ChineseSentenceSimilarity(args.similarity_model)
    candidates = []
    for name in args.checkpoints:
        path = args.training_dir / name
        if not path.is_file():
            continue
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = T5ForConditionalGeneration(T5Config.from_dict(checkpoint["config"])).eval()
        model.load_state_dict(checkpoint["model"])
        model.to(device)
        model.config.eos_token_id = 102
        model.generation_config.eos_token_id = 102
        populations = {}
        for setting, rows in [("gold_gloss", dev), ("recognized_gloss", recognized)]:
            summary, records = evaluate(model, rows, tokenizer, device, config["suppressed_token_ids"], max_target=config["max_target_tokens"])
            encoded = {r["sample_id"]: r.get("source_ids", []) for r in rows}
            for row in records:
                row["source_ids"] = encoded[row["sample_id"]]
            summary = enrich(summary, records, similarity)
            populations[setting] = summary
            write_json(args.output_dir / (path.stem + "-" + setting + ".json"), records)
        result = {"checkpoint": name, "checkpoint_sha256": sha256(path), "epoch": checkpoint["epoch"], "phase": checkpoint["phase"],
                  "populations": populations,
                  "selection_score": sum(s["guarded_all_samples"]["quality_selection_score"] for s in populations.values())/len(populations)}
        candidates.append(result)
        write_json(args.output_dir / "selection-progress.json", candidates)
        print(json.dumps({"checkpoint": name, "selection_score": result["selection_score"],
                          "clean_coverage": populations["gold_gloss"]["guard_coverage"], "recognized_coverage": populations["recognized_gloss"]["guard_coverage"]}), flush=True)
        del model, checkpoint
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    selected = max(candidates, key=lambda c: c["selection_score"])
    shutil.copy2(args.training_dir / selected["checkpoint"], args.output_dir / "selected-checkpoint.pt")
    selection = {"complete": True, "split": "dev", "test_used": False, "gold_dev_samples": len(dev), "recognized_dev_samples": len(recognized),
                 "selected_checkpoint_sha256": selected["checkpoint_sha256"], "selected": selected, "candidates": candidates,
                 'source_format':config.get('source_format','boundaries'),
                 'use_recognition_alternatives':config.get('use_recognition_alternatives',True),
                 "training_complete_sha256": sha256(args.training_dir / "training-complete.json"), "dev_cache_sha256": sha256(args.dev_cache),
                 "selection_policy": "mean across clean/recognized Dev of .35*failure-inclusive BLEU4 + .35*100*critical_exact + .30*100*semantic cosine; all guard rejections empty",
                 "similarity_model": "BAAI/bge-small-zh-v1.5@7999e1d3359715c523056ef9478215996d62a620",
                 "guard_source_sha256": sha256(ROOT / "src/student_model/evaluation/sentence_semantics.py"),
                 "selector_source_sha256": sha256(__file__), "metrics_note": "Lexical facts and cosine are proxies, not human semantic correctness rates."}
    write_json(args.output_dir / "selection-manifest.json", selection)


if __name__ == "__main__":
    main()
