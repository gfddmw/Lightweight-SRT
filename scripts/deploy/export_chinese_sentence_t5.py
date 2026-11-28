"""Export a Dev-frozen Chinese T5 to the existing Android Lite 1.13.1 runtime.

Prepare CPU HF/native fixtures with the training Python; export with Python1.13.1.
Optional dynamic int8 is a separate candidate requiring Dev quality selection.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if os.name == "nt":
    _dll_directory = os.add_dll_directory(str(Path(sys.executable).resolve().parent))
sys.path.insert(0, str(ROOT))
import torch
from src.student_model.architecture.mobile_chinese_t5 import MobileChineseT5
from src.student_model.evaluation.sentence_semantics import validate_critical_meaning


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def decode_ids(ids, tokens):
    if 102 not in ids:
        raise ValueError("missing_eos")
    result = []
    for index in ids[:ids.index(102)]:
        if index <= 103 or index >= len(tokens) or tokens[index].startswith(("extra", "[unused")):
            raise ValueError("invalid_token")
        result.append(tokens[index].removeprefix("##"))
    text = "".join(result).replace(" ", "").strip()
    if not text or not any("\u3400" <= c <= "\u9fff" for c in text):
        raise ValueError("empty_or_non_chinese")
    return text


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--prepare-fixtures", action="store_true")
    parser.add_argument("--quantize", action="store_true")
    parser.add_argument("--beam-width", type=int, choices=[1,4], default=1)
    args = parser.parse_args()
    torch.set_num_threads(2)
    selection = read(args.selection_dir / "selection-manifest.json")
    assert selection["complete"] and selection["split"] == "dev" and not selection["test_used"]
    checkpoint_path = args.selection_dir / "selected-checkpoint.pt"
    checkpoint_hash = sha256(checkpoint_path)
    assert checkpoint_hash == selection["selected_checkpoint_sha256"]
    assert read(args.training_dir / "training-complete.json")["complete"]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = dict(checkpoint["config"], beam_width=args.beam_width)
    assert config["eos_token_id"] == 102 and config["decoder_start_token_id"] == 101
    native = MobileChineseT5(config).eval()
    native.load_hf_state(checkpoint["model"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fixtures_path = args.fixtures or args.output_dir / "runtime-parity-fixtures.json"
    vocab_path = args.output_dir / "gloss_sentence_vocab.json"
    if args.prepare_fixtures:
        assert not args.quantize
        sys.path.insert(0, str(ROOT / ".tools/sentence-training-libs"))
        from transformers import T5Config, T5ForConditionalGeneration
        from src.common.sentence_training_data import load_tokenizer, encode_source
        tokenizer = load_tokenizer(args.training_dir / "tokenizer")
        tokens = tokenizer.convert_ids_to_tokens(list(range(tokenizer.vocab_size)))
        vocabulary = {"schema_version": 2, "source_mode": "wordpiece_t5", "tokens": tokens,
                      'source_format':config.get('source_format','boundaries'),
                      "max_source_tokens": config["max_source_tokens"], "max_target_tokens": config["max_target_tokens"],
                      "pad_id": 0, "bos_id": 101, "eos_id": 102, "unk_id": 100, "do_lower_case": False,
                      "source_prefix": "手语译文：", "boundary_markers": ["[unused1]", "[unused2]", "[unused3]", "[unused4]", "[unused5]"]}
        write(vocab_path, vocabulary)
        reference = T5ForConditionalGeneration(T5Config.from_dict(config)).eval()
        reference.load_state_dict(checkpoint["model"])
        del checkpoint
        gc.collect()
        records = []
        for setting in ["gold_gloss", "recognized_gloss"]:
            path = args.selection_dir / (Path(selection["selected"]["checkpoint"]).stem + "-" + setting + ".json")
            rows = read(path)
            rows = [dict(r, source_ids=encode_source(r["input_gloss"], r.get("candidates", []) if selection.get("use_recognition_alternatives",True) else [], tokenizer, config["max_source_tokens"],source_format=config.get('source_format','boundaries')))
                    for r in rows if r["input_gloss"].strip()]
            rows.sort(key=lambda r: len(r["source_ids"]))
            for i in range(12):
                row = rows[int(i * (len(rows)-1) / 11)]
                source = torch.tensor([row["source_ids"]], dtype=torch.long)
                expected = reference.generate(input_ids=source, attention_mask=source.ne(0), use_cache=True, do_sample=False,
                                              max_new_tokens=config["max_target_tokens"], eos_token_id=102, decoder_start_token_id=101,
                                              pad_token_id=0, suppress_tokens=config["suppressed_token_ids"])[0,1:].tolist()
                native.beam_width = 1
                greedy = native(source)[0].tolist()
                assert expected == greedy, "HF/native CPU token mismatch: " + row["sample_id"]
                native.beam_width = args.beam_width
                actual = native(source)[0].tolist()
                records.append({"sample_id": row["sample_id"], "setting": setting, "gloss": row["input_gloss"],
                                "candidates": row.get("candidates", []), "source_ids": row["source_ids"], "expected_ids": actual})
        write(fixtures_path, {"checkpoint_sha256": checkpoint_hash, "training_runtime": torch.__version__, "split": "dev",
                              "hf_native_exact_token_parity": True, "vocabulary_sha256": sha256(vocab_path), "records": records})
        data = read(fixtures_path)
        data["beam_width"] = args.beam_width
        write(fixtures_path, data)
        print(json.dumps({"fixtures": len(records), "hf_native_parity": True}), flush=True)
        return
    assert torch.__version__.split("+")[0] == "1.13.1", "Use the Android-matched exporter runtime"
    fixtures = read(fixtures_path)
    assert fixtures["checkpoint_sha256"] == checkpoint_hash and fixtures["split"] == "dev"
    assert fixtures.get("beam_width",1) == args.beam_width
    source_vocab = fixtures_path.parent / "gloss_sentence_vocab.json"
    assert sha256(source_vocab) == fixtures["vocabulary_sha256"]
    if source_vocab.resolve() != vocab_path.resolve():
        shutil.copy2(source_vocab, vocab_path)
    vocabulary = read(vocab_path)
    del checkpoint
    gc.collect()
    if args.quantize:
        torch.backends.quantized.engine = "fbgemm"
        native = torch.quantization.quantize_dynamic(native, {torch.nn.Linear}, dtype=torch.qint8).eval()
    scripted = torch.jit.freeze(torch.jit.script(native))
    model_path = args.output_dir / "gloss_sentence_small.ptl"
    scripted._save_for_lite_interpreter(str(model_path))
    from torch.jit.mobile import _load_for_lite_interpreter, _export_operator_list
    start = time.perf_counter()
    lite = _load_for_lite_interpreter(str(model_path))
    load_ms = (time.perf_counter()-start)*1000
    times, records, float_agreement = [], [], 0
    for index, row in enumerate(fixtures["records"]):
        source = torch.tensor([row["source_ids"]], dtype=torch.long)
        if index == 0:
            lite(source)
        expected = native(source)[0].tolist() if args.quantize else row["expected_ids"]
        start = time.perf_counter()
        result = lite(source)[0].tolist()
        times.append((time.perf_counter()-start)*1000)
        assert result == expected, "Actual Lite token mismatch: " + row["sample_id"]
        float_agreement += result == row["expected_ids"]
        try:
            text, failure = decode_ids(result, vocabulary["tokens"]), None
        except ValueError as error:
            text, failure = "", str(error)
        if failure is None:
            failure = validate_critical_meaning(row["gloss"], text, [(c["gloss"],c["relative_weight"]) for c in row.get("candidates", [])])
        records.append(dict(row, expected_ids=result, expected_text=text, expected_guard_failure=failure))
    deployed_fixtures = dict(fixtures, export_runtime=torch.__version__, precision="int8" if args.quantize else "float32", records=records)
    write(args.output_dir / "runtime-parity-fixtures.json", deployed_fixtures)
    manifest = {"schema_version": 2, "model_kind": "chinese_t5_cached", "android_lite_runtime_version": "1.13.1",
                "model_sha256": sha256(model_path), "vocabulary_sha256": sha256(vocab_path), "model_bytes": model_path.stat().st_size,
                "checkpoint_sha256": checkpoint_hash, "checkpoint_epoch": selection["selected"]["epoch"], "checkpoint_phase": selection["selected"]["phase"],
                "parameters": 54925824, "precision": "dynamic_qint8" if args.quantize else "float32", "export_quantized_backend": "fbgemm" if args.quantize else None,
                "use_recognition_alternatives": selection.get("use_recognition_alternatives",True),
                "selection_manifest_sha256": sha256(args.selection_dir / "selection-manifest.json"),
                "training_manifest_sha256": sha256(args.training_dir / "training-manifest.json"),
                "architecture_source_sha256": sha256(ROOT / "src/student_model/architecture/mobile_chinese_t5.py"),
                "guard_source_sha256": sha256(ROOT / "src/student_model/evaluation/sentence_semantics.py"),
                "exporter_sha256": sha256(__file__), "runtime_parity_fixtures_sha256": sha256(args.output_dir / "runtime-parity-fixtures.json"),
                "parity": {"fixtures": len(times), "hf_native_float_parity": fixtures["hf_native_exact_token_parity"],
                           "lite_vs_matched_eager_exact": True, "float_reference_same_output": float_agreement,
                           "training_runtime": fixtures["training_runtime"], "export_runtime": torch.__version__},
                "desktop_cpu_benchmark": {"threads": 2, "samples": len(times), "model_load_ms": load_ms, "mean_ms": statistics.mean(times),
                                          "p50_ms": statistics.median(times), "p95_ms": sorted(times)[min(len(times)-1,int(len(times)*.95))], "max_ms": max(times),
                                          "scope": "Dev fixtures, model generation only, desktop CPU not phone"},
                "operators": sorted(_export_operator_list(lite)), "configuration": config,
                "mobile_note": "Cached autoregressive inference; batch1 unpadded WordPiece input, bounded output; phone test not performed"}
    write(args.output_dir / "gloss_sentence_manifest.json", manifest)
    print(json.dumps({k:manifest[k] for k in ["model_bytes","precision","checkpoint_epoch","parity","desktop_cpu_benchmark"]}), flush=True)


if __name__ == "__main__":
    main()
