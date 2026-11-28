"""Select greedy vs width-four decoding on Dev only for a completed checkpoint."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if os.name == "nt":
    _dll_directory = os.add_dll_directory(str(Path(sys.executable).resolve().parent))
sys.path.insert(0, str(ROOT))
import torch
from src.student_model.architecture.gloss_sentence_model import GlossSentenceModel, ScriptedSentenceGenerator, prepare_sentence_pairs
from scripts.evaluation.run_local_sentence_evaluation import sha256, write_json, summarize_sentences


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-limit", type=int, default=0, help="Exploratory Dev subset only, not a final selection")
    args = parser.parse_args()
    if not args.smoke_limit:
        assert json.loads((args.training_dir / "training-complete.json").read_text(encoding="utf-8"))["complete"]
    torch.set_num_threads(2)
    checkpoint_hash = sha256(args.training_dir / "best.pt")
    checkpoint = torch.load(args.training_dir / "best.pt", map_location="cpu", weights_only=False)
    model = GlossSentenceModel(**checkpoint["config"]).eval()
    model.load_state_dict(checkpoint["model"])
    model.mobile_compatible = True
    source, target, pairs = prepare_sentence_pairs(json.loads((ROOT / "data/CSL/csl-daily.json").read_text(encoding="utf-8")), checkpoint["config"]["copy_attention"])
    rows = pairs["dev"]
    if args.smoke_limit:
        rows = [rows[int(i * (len(rows)-1) / (args.smoke_limit-1))] for i in range(args.smoke_limit)]
    candidates = []
    for width in [1, 4]:
        generator = torch.jit.freeze(torch.jit.script(ScriptedSentenceGenerator(model, 64, width).eval()))
        results = []
        start = time.perf_counter()
        for row in rows:
            full_ids = source.encode_gloss(row["gloss"], max_tokens=100000)
            ids = generator(torch.tensor([row["source_ids"]]))[0].tolist() if len(full_ids) <= (128 if model.copy_attention else 64) else []
            text = target.decode_characters(ids)
            valid = 2 in ids and bool(text.strip())
            results.append({"sample_id": row["sample_id"], "reference_text": row["text"], "sentence": text if valid else "",
                            "status": "success" if valid else "incomplete_or_overlong", "input_gloss": row["gloss"]})
        summary = summarize_sentences(results)
        summary["elapsed_seconds"] = time.perf_counter() - start
        candidates.append({"beam_width": width, "length_penalty": 0.6 if width > 1 else None, "metrics": summary})
        write_json(args.output.with_name(args.output.stem + "-width" + str(width) + "-predictions.json"), results)
        print(json.dumps(candidates[-1]), flush=True)
    selected = max(candidates, key=lambda c: c["metrics"]["character_bleu4"])
    report = {"complete": not bool(args.smoke_limit), "checkpoint_sha256": checkpoint_hash, "checkpoint_epoch": checkpoint["epoch"],
              "split": "dev", "samples": len(rows), "selection_metric": "failure-inclusive normalized Dev character BLEU-4",
              "selected_beam_width": selected["beam_width"], "candidates": candidates}
    write_json(args.output, report)


if __name__ == "__main__":
    main()
