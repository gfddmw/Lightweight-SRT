"""Freeze a completed, Dev-selected sentence checkpoint for Android Lite 1.13.1.

First run --prepare-fixtures with the training Python, then export with the
project-local 1.13.1 Python. Both steps require the completed training marker.
No Test data, API calls or credentials are used here.
"""
import argparse
import hashlib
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
from src.student_model.architecture.gloss_sentence_model import (
    GlossSentenceModel, ScriptedSentenceGenerator, prepare_sentence_pairs,
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepare-fixtures", action="store_true")
    parser.add_argument("--decoder-selection", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run = args.training_dir
    assert json.loads((run / "training-complete.json").read_text(encoding="utf-8"))["complete"]
    checkpoint_hash = sha256(run / "best.pt")
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    model = GlossSentenceModel(**checkpoint["config"]).eval()
    model.load_state_dict(checkpoint["model"])
    vocabulary = json.loads((run / "vocabulary.json").read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fixture_path = args.output_dir / "runtime-parity-fixtures.json"
    if args.prepare_fixtures:
        beam_width, decoder_selection_hash = 1, None
        if args.decoder_selection:
            selection = json.loads(args.decoder_selection.read_text(encoding="utf-8"))
            assert selection["complete"] and selection["split"] == "dev" and selection["checkpoint_sha256"] == checkpoint_hash
            beam_width, decoder_selection_hash = selection["selected_beam_width"], sha256(args.decoder_selection)
        annotations = json.loads((ROOT / "data/CSL/csl-daily.json").read_text(encoding="utf-8"))
        source, target, pairs = prepare_sentence_pairs(annotations, checkpoint["config"]["copy_attention"])
        assert source.tokens == vocabulary["source_tokens"] and target.tokens == vocabulary["target_tokens"]
        dev = sorted((row for row in pairs["dev"] if len(source.encode_gloss(row["gloss"], max_tokens=100000)) <= vocabulary["max_source_tokens"]),
                     key=lambda row: len(row["source_ids"]))
        # Span short, medium and long Dev utterances; do not use Test for parity.
        chosen = [dev[int(i * (len(dev) - 1) / 23)] for i in range(24)]
        records = []
        for row in chosen:
            ids = model.generate_beam(torch.tensor([row["source_ids"]]), vocabulary["max_target_tokens"], beam_width)[0].tolist()
            records.append({"sample_id": row["sample_id"], "gloss": row["gloss"], "source_ids": row["source_ids"],
                            "expected_ids": ids, "expected_text": target.decode_characters(ids)})
        write_json(fixture_path, {"checkpoint_sha256": checkpoint_hash, "runtime": torch.__version__, "split": "dev", "records": records,
                                 "beam_width": beam_width, "decoder_selection_sha256": decoder_selection_hash})
        print(json.dumps({"fixtures": len(records), "checkpoint_epoch": checkpoint["epoch"], "path": str(fixture_path)}))
        return
    assert torch.__version__.split("+")[0] == "1.13.1", "Export must use the Android-matched 1.13.1 runtime"
    fixtures = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert fixtures["checkpoint_sha256"] == checkpoint_hash
    model.mobile_compatible = True
    scripted = torch.jit.freeze(torch.jit.script(ScriptedSentenceGenerator(model, vocabulary["max_target_tokens"], fixtures["beam_width"]).eval()))
    model_path = args.output_dir / "gloss_sentence_small.ptl"
    scripted._save_for_lite_interpreter(str(model_path))
    from torch.jit.mobile import _load_for_lite_interpreter, _export_operator_list
    start = time.perf_counter()
    lite = _load_for_lite_interpreter(str(model_path))
    load_ms = (time.perf_counter() - start) * 1000
    times = []
    for index, fixture in enumerate(fixtures["records"]):
        source = torch.tensor([fixture["source_ids"]], dtype=torch.long)
        if index == 0:
            lite(source)  # warm-up, excluded
        start = time.perf_counter()
        result = lite(source)[0].tolist()
        times.append((time.perf_counter() - start) * 1000)
        assert result == fixture["expected_ids"], "Cross-runtime token mismatch: " + fixture["sample_id"]
    vocab_path = args.output_dir / "gloss_sentence_vocab.json"
    write_json(vocab_path, vocabulary)
    manifest = {
        "schema_version": 1, "android_lite_runtime_version": "1.13.1", "model_sha256": sha256(model_path),
        "vocabulary_sha256": sha256(vocab_path), "checkpoint_sha256": checkpoint_hash,
        "training_manifest_sha256": sha256(run / "training-manifest.json"),
        "training_complete_sha256": sha256(run / "training-complete.json"),
        "architecture_source_sha256": sha256(ROOT / "src/student_model/architecture/gloss_sentence_model.py"),
        "exporter_sha256": sha256(__file__), "checkpoint_epoch": checkpoint["epoch"], "dev_metrics": checkpoint["dev"],
        "parameters": sum(p.numel() for p in model.parameters()), "model_bytes": model_path.stat().st_size,
        "configuration": checkpoint["config"], "source_mode": vocabulary["source_mode"],
        "decoding": {"beam_width": fixtures["beam_width"], "length_penalty": 0.6 if fixtures["beam_width"] > 1 else None,
                     "selection_split": "dev", "selection_sha256": fixtures["decoder_selection_sha256"]},
        "input_contract": "int64[1, tokens], no padding; max 128 incl EOS", "output_contract": "int64[1, chars], EOS required; max 64",
        "parity": {"fixtures": len(times), "selection_split": "dev", "training_runtime": fixtures["runtime"], "export_runtime": torch.__version__, "exact_token_parity": True},
        "desktop_cpu_benchmark": {"threads": 2, "samples": len(times), "model_load_ms": load_ms,
                                  "mean_ms": statistics.mean(times), "p50_ms": statistics.median(times),
                                  "p95_ms": sorted(times)[min(len(times)-1, int(len(times)*.95))], "max_ms": max(times),
                                  "scope": "sentence model only; desktop CPU, not phone; short-to-long Dev fixtures"},
        "operators": sorted(_export_operator_list(lite)),
    }
    write_json(args.output_dir / "gloss_sentence_manifest.json", manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k not in ["operators", "configuration"]}, ensure_ascii=True))


if __name__ == "__main__":
    main()
