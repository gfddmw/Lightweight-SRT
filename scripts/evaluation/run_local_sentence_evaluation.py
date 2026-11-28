"""Evaluate packaged CSL-Daily recognition plus the configured online Chinese generator.

This is a desktop fixed-feature evaluation, not a phone/camera/endpointer test.
No credential is accepted on the command line or persisted in evaluation output.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.student_model.evaluation import cslt_metrics


def normalize_sentence(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text)
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))


def make_request_body(gloss, model, system_prompt):
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps({"gloss": gloss.strip(), "previous_sentences": []}, ensure_ascii=False)},
        ],
        "temperature": 0.1, "max_tokens": 512, "stream": False,
    }


def parse_sentence_response(body):
    try:
        choice = body["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError("incomplete_response")
        text = choice["message"]["content"]
        if not isinstance(text, str):
            raise ValueError("invalid_content_type")
        text = text.strip()
        if (not text or len(text) > 800 or re.search(r"[\u3400-\u9fff]\s+[\u3400-\u9fff]", text)
                or text.startswith(("```", "{", "[")) or not re.search(r"[\u3400-\u9fff]", text)):
            raise ValueError("invalid_sentence")
        return text if text[-1] in "。！？!?…" else text + "。"
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("invalid_response") from error


def summarize_sentences(rows):
    if not rows:
        return {"total_samples": 0, "successful_samples": 0, "failed_samples": 0}
    references = [list(normalize_sentence(r["reference_text"])) for r in rows]
    hypotheses = [list(normalize_sentence(r.get("sentence", ""))) if r["status"] == "success" else [] for r in rows]
    successful = sum(r["status"] == "success" for r in rows)
    exact = sum(r["status"] == "success" and ref == hyp for r, ref, hyp in zip(rows, references, hypotheses))
    edits = sum(cslt_metrics.calculate_edit_distance(ref, hyp) for ref, hyp in zip(references, hypotheses))
    chars = sum(map(len, references))
    summary = {
        "total_samples": len(rows), "successful_samples": successful, "failed_samples": len(rows) - successful,
        "exact_sentences": exact, "overall_exact_sentence_accuracy": exact / len(rows),
        "successful_exact_sentence_accuracy": exact / successful if successful else 0,
        "reference_characters": chars, "character_edit_errors": edits,
        "character_error_rate": edits / chars if chars else 0,
        "character_bleu4": cslt_metrics.calculate_corpus_bleu(references, hypotheses),
        "character_rouge_l": cslt_metrics.calculate_corpus_rouge_l(references, hypotheses),
    }
    return summary


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def log(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def initialize_recognizer(model_path, vocabulary, decoder, threads):
    global _recognizer, _vocabulary, _decoder
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(Path(sys.executable).resolve().parent))
    import torch
    if not torch.__version__.startswith("1.13.1"):
        raise RuntimeError("Use the project .tools/python310 PyTorch 1.13.1 runtime")
    torch.set_num_threads(threads)
    _recognizer = torch.jit.load(str(model_path), map_location="cpu").eval()
    _vocabulary, _decoder = vocabulary, decoder
    with torch.inference_mode():
        _recognizer(torch.zeros(1, 3, 32, 77, 1))


def recognize_sample(job):
    import numpy as np
    import torch
    from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_decode
    sample_id, metadata, feature_path = job
    started = time.perf_counter()
    array = np.load(feature_path, allow_pickle=False)
    if array.ndim != 3 or array.shape[1:] != (77, 9) or not np.isfinite(array).all():
        raise ValueError(f"Invalid feature tensor: {sample_id}")
    joints = np.ascontiguousarray(array[:, :, :3].transpose(2, 0, 1), dtype=np.float32)
    tensor = torch.from_numpy(joints).unsqueeze(0).unsqueeze(-1)
    forward_started = time.perf_counter()
    with torch.inference_mode():
        logits = _recognizer(tensor)[0]
    forward_ms = (time.perf_counter() - forward_started) * 1000
    logits = logits / _decoder["temperature"]
    logits[:, _decoder["blank_id"]] += _decoder["blank_bias"]
    tokens = ctc_prefix_beam_decode(
        logits, blank_id=_decoder["blank_id"], beam_width=_decoder["beam_width"],
        token_top_k=_decoder["token_top_k"],
        allowed_token_ids=range(_decoder["token_min_id"], _decoder["token_max_id"] + 1),
    )
    return {
        "sample_id": sample_id, "reference_text": "".join(metadata["char"].split()),
        "reference_gloss": metadata["gloss"], "predicted_gloss": " ".join(_vocabulary[t].strip() for t in tokens),
        "token_ids": tokens, "feature_frames": len(array), "forward_ms": forward_ms,
        "recognition_ms": (time.perf_counter() - started) * 1000,
    }


def recognize_all(samples, features, model_path, vocabulary, decoder, threads, output, identity, workers=1, import_cache=None):
    rows = []
    if output.is_file():
        cache = json.loads(output.read_text(encoding="utf-8"))
        if cache["identity"] != identity:
            raise ValueError("Recognition cache identity mismatch")
        if cache.get("complete"):
            log(f"Recognition cache verified: {len(cache['records'])} samples")
            return cache["records"]
        rows = cache["records"]
    elif import_cache:
        cache = json.loads(import_cache.read_text(encoding="utf-8"))
        for key in ("model_sha256", "vocabulary_sha256", "annotations_sha256", "features_sha256", "decoder", "samples", "torch_runtime"):
            if cache["identity"][key] != identity[key]:
                raise ValueError(f"Imported recognition identity mismatch: {key}")
        rows = cache["records"]
    if [r["sample_id"] for r in rows] != [k for k, _ in samples[:len(rows)]]:
        raise ValueError("Recognition checkpoint is not the selected prefix")
    log(f"Recognition workers={workers}, threads/worker={threads}, verified prefix={len(rows)}")
    jobs = [(k, m, features / f"{k}.npy") for k, m in samples[len(rows):]]
    executor = None
    if workers == 1:
        initialize_recognizer(model_path, vocabulary, decoder, threads)
        results = map(recognize_sample, jobs)
    else:
        executor = ProcessPoolExecutor(max_workers=workers, initializer=initialize_recognizer,
                                       initargs=(model_path, vocabulary, decoder, threads))
        results = executor.map(recognize_sample, jobs, chunksize=1)
    try:
        for row in results:
            rows.append(row)
            if len(rows) % 25 == 0 or len(rows) == len(samples):
                write_json(output, {"identity": identity, "complete": len(rows) == len(samples), "records": rows})
                log(f"Recognition {len(rows)}/{len(samples)}")
    finally:
        if executor:
            executor.shutdown()
    return rows


def generate_sentence(row, config, prompt):
    record = dict(row, sentence="", status="pending")
    if not row["predicted_gloss"].strip():
        return dict(record, status="empty_recognition", generation_ms=0)
    request = Request(
        config["endpoint"], method="POST",
        data=json.dumps(make_request_body(row["predicted_gloss"], config["model"], prompt), ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": "Bearer " + config["api_key"], "Content-Type": "application/json", "Accept": "application/json"},
    )
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=45) as response:
            data = response.read(65_537)
        if len(data) > 65_536:
            raise ValueError("oversized_response")
        body = json.loads(data)
        record.update(usage=body.get("usage", {}), response_model=body.get("model"))
        record.update(sentence=parse_sentence_response(body), status="success")
    except HTTPError as error:
        record["status"] = f"http_{error.code}"
    except (TimeoutError, URLError, OSError):
        record["status"] = "network_or_timeout"
    except (ValueError, TypeError):
        record["status"] = "invalid_response"
    record["generation_ms"] = (time.perf_counter() - started) * 1000
    return record


def timings(values):
    if not values:
        return {}
    import numpy as np
    return {"mean": float(np.mean(values)), "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)), "max": float(max(values))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apk", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--recognition-workers", type=int, default=1)
    parser.add_argument("--import-recognition-cache", type=Path)
    parser.add_argument("--max-api-requests", type=int, default=0)
    parser.add_argument("--recognition-only", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 8:
        parser.error("workers must be 1..8")
    annotations_path = ROOT / "data/CSL/csl-daily.json"
    features = ROOT / "processed/csl_daily/skeletons77"
    annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
    samples = [(k, annotations[k]) for k in sorted(annotations) if annotations[k]["split"] == "test"]
    if args.limit:
        samples = samples[:args.limit]
    protocol_path = ROOT / "android/app/src/main/java/com/example/srt_app/ml/SentenceTranslationProtocol.kt"
    prompt = re.search(r'SYSTEM_PROMPT\s*=\s*"""(.*?)"""', protocol_path.read_text(encoding="utf-8"), re.S).group(1)
    model_path = ROOT / "android/app/src/main/assets/csl_daily_holistic77_residual020_v1.ptl"
    with ZipFile(args.apk) as archive:
        config = json.loads(archive.read("assets/sentence_translation_bootstrap.json"))
        packaged_model_hash = hashlib.sha256(archive.read("assets/" + model_path.name)).hexdigest()
        model_manifest = json.loads(archive.read("assets/" + model_path.name + ".manifest.json"))
        vocabulary_bytes = archive.read("assets/csl_daily_gloss_vocab.txt")
    if not config["endpoint"].startswith("https://dashscope.aliyuncs.com/"):
        raise ValueError("Unexpected provider endpoint")
    if sha256(model_path) != packaged_model_hash or model_manifest["output_sha256"] != packaged_model_hash:
        raise ValueError("Model artifact identity mismatch")
    log(f"Preparing {len(samples)} Test samples; model={config['model']}; no camera/endpointer evaluation")
    feature_hashes = [(k, sha256(features / f"{k}.npy")) for k, _ in samples]
    identity = {
        "apk_sha256": sha256(args.apk), "model_sha256": packaged_model_hash,
        "vocabulary_sha256": hashlib.sha256(vocabulary_bytes).hexdigest(),
        "annotations_sha256": sha256(annotations_path),
        "features_sha256": hashlib.sha256(json.dumps(feature_hashes).encode()).hexdigest(),
        "protocol_source_sha256": sha256(protocol_path), "runner_sha256": sha256(Path(__file__)),
        "system_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "decoder": model_manifest["decoder"], "split": "test", "samples": len(samples),
        "model": config["model"], "endpoint": config["endpoint"],
        "context": "empty; independent dataset clips", "input": "desktop_preextracted_holistic77",
        "torch_runtime": "1.13.1+cpu", "normalization": "NFKC, remove whitespace and Unicode punctuation",
        "recognition_workers": args.recognition_workers, "threads_per_worker": args.threads,
        "imported_recognition_sha256": sha256(args.import_recognition_cache) if args.import_recognition_cache else None,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.is_file() and json.loads(manifest_path.read_text(encoding="utf-8")) != identity:
        raise ValueError("Existing run manifest differs; use a new output directory")
    write_json(manifest_path, identity)
    rows = recognize_all(samples, features, model_path, vocabulary_bytes.decode("utf-8").splitlines(),
                         model_manifest["decoder"], args.threads, args.output_dir / "recognition.json", identity,
                         args.recognition_workers, args.import_recognition_cache)
    if args.recognition_only:
        return 0
    predictions_path = args.output_dir / "predictions.json"
    records = {}
    if predictions_path.is_file():
        records = {r["sample_id"]: r for r in json.loads(predictions_path.read_text(encoding="utf-8"))["records"]}
        for r in records.values():
            if r["status"] == "dispatched":
                r.update(status="interrupted_unknown_outcome", generation_ms=0)

    def checkpoint():
        ordered = [records[r["sample_id"]] for r in rows if r["sample_id"] in records]
        summary = summarize_sentences(ordered)
        summary["gloss_wer"] = cslt_metrics.calculate_wer(
            [r["reference_gloss"].split() for r in rows], [r["predicted_gloss"].split() for r in rows]) / 100
        summary["gloss_exact_sentence_accuracy"] = sum(
            r["reference_gloss"].split() == r["predicted_gloss"].split() for r in rows) / len(rows)
        summary["host_generation_ms"] = timings([r["generation_ms"] for r in ordered if r["status"] == "success"])
        summary["host_recognition_ms"] = timings([r["recognition_ms"] for r in rows])
        summary["host_combined_ms"] = timings([r["recognition_ms"] + r["generation_ms"] for r in ordered if r["status"] == "success"])
        summary["token_usage"] = {k: sum(r.get("usage", {}).get(k, 0) or 0 for r in ordered)
                                  for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
        summary["failure_counts"] = {s: sum(r["status"] == s for r in ordered)
                                     for s in sorted({r["status"] for r in ordered if r["status"] != "success"})}
        terminal_count = sum(r["status"] != "dispatched" for r in ordered)
        payload = {"complete": terminal_count == len(rows), "requested_samples": len(rows),
                   "completed_samples": terminal_count, "scope": "local_fixed_features_plus_online_generation",
                   "summary": summary, "records": ordered}
        write_json(predictions_path, payload)
        write_json(args.output_dir / "summary.json", {k: v for k, v in payload.items() if k != "records"})
        return summary

    pending = [r for r in rows if r["sample_id"] not in records]
    if args.max_api_requests:
        pending = pending[:args.max_api_requests]
    log(f"Generating {len(pending)} sentences; concurrency={args.workers}; completed checkpoint={len(records)}")
    fatal_status = None
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for start in range(0, len(pending), args.workers):
            batch = pending[start:start + args.workers]
            for r in batch:
                records[r["sample_id"]] = dict(r, sentence="", status="dispatched", generation_ms=0)
            checkpoint()  # Durable intent: interrupted calls are never silently reissued.
            futures = [executor.submit(generate_sentence, r, config, prompt) for r in batch]
            for future in as_completed(futures):
                record = future.result()
                records[record["sample_id"]] = record
                summary = checkpoint()  # Persist every paid response, including rejected output usage.
                if len(records) % 10 == 0 or record["status"] != "success" or len(pending) <= 3:
                    log(f"Sentences {len(records)}/{len(rows)}; failures={summary['failed_samples']}; exact={summary['overall_exact_sentence_accuracy']:.2%}")
                if record["status"] in {"http_400", "http_401", "http_402", "http_403"}:
                    fatal_status = record["status"]
            if fatal_status:
                raise RuntimeError("Provider rejected a request; stopped after saving all dispatched outcomes")
    summary = checkpoint()
    log("Finished: " + json.dumps({k: summary[k] for k in ("total_samples", "successful_samples", "exact_sentences", "overall_exact_sentence_accuracy", "character_bleu4", "character_error_rate")}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
