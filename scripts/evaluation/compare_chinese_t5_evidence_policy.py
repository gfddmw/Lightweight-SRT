"""Dev ablation: candidate-aware generation versus primary-only generation.

Both policies retain all recognition candidates in the critical guard. This
tests whether a model actually benefits from extra hypotheses before deployment.
"""
import argparse
import copy
import gc
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".tools/sentence-training-libs"))
sys.path.insert(0, str(ROOT))
import torch
from transformers import T5Config, T5ForConditionalGeneration
from scripts.deploy.export_chinese_sentence_t5 import read, write, sha256
from scripts.train.finetune_chinese_sentence_t5 import read_recognition, tokenize, evaluate
from scripts.evaluation.select_chinese_sentence_t5 import enrich
from src.common.sentence_training_data import load_tokenizer
from src.student_model.evaluation.sentence_similarity import ChineseSentenceSimilarity


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--base-selection", type=Path, required=True)
    parser.add_argument("--dev-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.3)
    base = read(args.base_selection / "selection-manifest.json")
    assert base["complete"] and base["split"] == "dev" and not base["test_used"]
    assert base["guard_source_sha256"] == sha256(ROOT / "src/student_model/evaluation/sentence_semantics.py")
    config = read(args.training_dir / "config.json")
    annotations = read(ROOT / "data/CSL/csl-daily.json")
    cached = read_recognition(args.dev_cache, "dev", annotations)
    tokenizer = load_tokenizer(args.training_dir / "tokenizer")
    rows = tokenize([{"sample_id":r["sample_id"], "gloss":r["predicted_gloss"], "target":r["reference_text"], "candidates":[]}
                     for r in cached], tokenizer, config["max_source_tokens"], config["max_target_tokens"],source_format=config.get('source_format','boundaries'))
    metadata = {r["sample_id"]: r.get("candidates",[]) for r in cached}
    for row in rows:
        row["candidates"] = metadata[row["sample_id"]]  # guard evidence; encoded model input remains primary-only
    similarity = ChineseSentenceSimilarity(ROOT / "pretrained/bge_small_zh_v15_7999e1d")
    candidates = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for entry in base["candidates"]:
        entry = copy.deepcopy(entry)
        entry.update(input_policy="n_best", source_dir=str(args.base_selection))
        candidates.append(entry)
        checkpoint = torch.load(args.training_dir / entry["checkpoint"], map_location="cpu", weights_only=False)
        model = T5ForConditionalGeneration(T5Config.from_dict(checkpoint["config"])).eval()
        model.load_state_dict(checkpoint["model"]); model.to(device)
        model.config.eos_token_id = 102; model.generation_config.eos_token_id = 102
        summary, predictions = evaluate(model, rows, tokenizer, device, config["suppressed_token_ids"], max_target=config["max_target_tokens"])
        encoded = {r["sample_id"]: r.get("source_ids",[]) for r in rows}
        for row in predictions:
            row["source_ids"] = encoded[row["sample_id"]]
        summary = enrich(summary, predictions, similarity)
        result = copy.deepcopy(entry)
        result["input_policy"] = "best_only"
        result["source_dir"] = str(args.output_dir / "best_only")
        result["populations"]["recognized_gloss"] = summary
        result["selection_score"] = sum(s["guarded_all_samples"]["quality_selection_score"] for s in result["populations"].values())/2
        candidates.append(result)
        destination = args.output_dir / "best_only"
        write(destination / (Path(entry["checkpoint"]).stem + "-recognized_gloss.json"), predictions)
        shutil.copy2(args.base_selection / (Path(entry["checkpoint"]).stem + "-gold_gloss.json"), destination / (Path(entry["checkpoint"]).stem + "-gold_gloss.json"))
        print({"checkpoint":entry["checkpoint"], "input_policy":"best_only", "score":result["selection_score"]}, flush=True)
        del model, checkpoint
        gc.collect()
        if device.type == "cuda": torch.cuda.empty_cache()
    selected = max(candidates, key=lambda c:c["selection_score"])
    for setting in ["gold_gloss","recognized_gloss"]:
        name = Path(selected["checkpoint"]).stem + "-" + setting + ".json"
        shutil.copy2(Path(selected["source_dir"])/name, args.output_dir/name)
    shutil.copy2(args.training_dir/selected["checkpoint"], args.output_dir/"selected-checkpoint.pt")
    result = dict(base, selected=selected, candidates=candidates,
                  selected_checkpoint_sha256=selected["checkpoint_sha256"],
                  use_recognition_alternatives=selected["input_policy"]=="n_best",
                  evidence_policy="Both preserve top3 for guard; Dev selects whether optional hypotheses condition generation",
                  evidence_selector_sha256=sha256(__file__), base_selection_sha256=sha256(args.base_selection/"selection-manifest.json"))
    write(args.output_dir/"selection-manifest.json",result)


if __name__ == "__main__": main()
