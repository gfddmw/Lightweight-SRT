"""Cache actual frozen CSL-Daily recognizer hypotheses, using Train and Dev only.

Train is in-sample recognition, never out-of-fold evidence. Returned beam weights
are conditional on the retained hypotheses, not calibrated correctness estimates.
The deployed XNNPACK PTL requires CPU; CUDA capability failures are audited.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    # Windows readers without FILE_SHARE_DELETE can briefly block atomic rename.
    # Keep the complete temporary checkpoint and retry; never rewrite the target
    # in place or discard already-computed recognition rows.
    for attempt in range(40):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.1)


def select_samples(annotations, split):
    if split not in ('train', 'dev'):
        raise ValueError('Only train and dev recognition are allowed')
    selected, seen = [], set()
    for sample_id in sorted(annotations):
        metadata = annotations[sample_id]
        if metadata['split'] != split:
            continue
        pair = (' '.join(metadata['gloss'].split()), ''.join(metadata['char'].split()))
        if split == 'train' and pair in seen:
            continue
        seen.add(pair)
        selected.append((sample_id, metadata))
    return selected


def hash_features(samples, features):
    entries = [(sample_id, sha256(Path(features) / (sample_id + '.npy'))) for sample_id, _ in samples]
    return json_digest(entries), entries


def stratified_subset(samples, limit):
    """Deterministic proportional strata; no labels/predictions used for tuning.

    Strata cover annotation frame-length, explicit lexical critical facts and
    signer. Hash ordering removes the sentence-index preference of a prefix.
    This pilot is a subset and must not be reported as full-Dev performance.
    """
    if any(metadata['split'] not in ('train', 'dev') for _, metadata in samples) or len({m['split'] for _, m in samples}) > 1:
        raise ValueError('Stratification requires one allowed split')
    if not limit or limit >= len(samples):
        return sorted(samples)
    from collections import defaultdict
    buckets = defaultdict(list)
    patterns = (r'[0-9零〇一二两三四五六七八九十百千万亿]', r'不|没|无|别|禁止',
                r'我|你|他|她|它|您|我们|你们|他们', r'今天|昨天|明天|现在|以前|以后|时候|上午|下午|晚上|早上|每天|年|月|日|小时|分钟')
    for sample_id, metadata in samples:
        text = metadata['gloss']
        flags = tuple(bool(re.search(pattern, text)) for pattern in patterns)
        signer = sample_id.split('_')[1] if '_' in sample_id else 'unknown'
        key = (min(7, int(metadata['length']) // 50), flags, signer)
        buckets[key].append((sample_id, metadata))
    for bucket in buckets.values():
        bucket.sort(key=lambda row: hashlib.sha256(row[0].encode()).hexdigest())
    # Largest-remainder proportional allocation preserves the source mix.
    allocations = {key: len(bucket) * limit // len(samples) for key, bucket in buckets.items()}
    remaining = limit - sum(allocations.values())
    remainder_order = sorted(buckets, key=lambda key: (-(len(buckets[key]) * limit % len(samples)), str(key)))
    for key in remainder_order[:remaining]:
        allocations[key] += 1
    return sorted(row for key, bucket in buckets.items() for row in bucket[:allocations[key]])


def make_evidence(nbest, vocabulary, time_steps):
    if not nbest or time_steps <= 0:
        raise ValueError('Nonempty hypotheses and positive time_steps required')
    maximum = max(row['score'] for row in nbest)
    weights = [math.exp(row['score'] - maximum) for row in nbest]
    total = sum(weights)
    candidates = [dict(gloss=' '.join(vocabulary[token].strip() for token in row['tokens']),
                       relative_weight=weight / total, log_score=float(row['score']),
                       token_ids=list(row['tokens'])) for row, weight in zip(nbest, weights)]
    return dict(predicted_gloss=candidates[0]['gloss'], candidates=candidates,
                confidence=min(1.0, math.exp(nbest[0]['score'] / time_steps)),
                confidence_semantics='uncalibrated geometric per-frame beam likelihood',
                relative_weight_semantics='normalized over returned hypotheses; not p(correct)')


def decode_logits(logits, vocabulary, decoder):
    from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_nbest_decode
    calibrated = logits.detach().float().cpu() / decoder['temperature']
    calibrated[:, decoder['blank_id']] += decoder['blank_bias']
    nbest = ctc_prefix_beam_nbest_decode(
        calibrated, blank_id=decoder['blank_id'], beam_width=decoder['beam_width'],
        nbest_size=min(3, decoder['beam_width']), token_top_k=decoder['token_top_k'],
        allowed_token_ids=range(decoder['token_min_id'], decoder['token_max_id'] + 1))
    return make_evidence(nbest, vocabulary, len(calibrated))


def read_resume(path, identity, samples):
    if not Path(path).exists():
        return []
    cached = json.loads(Path(path).read_text(encoding='utf-8'))
    if cached['identity'] != identity:
        raise ValueError('Recognition cache identity mismatch')
    rows = cached['records']
    if len(rows) > len(samples) or [row['sample_id'] for row in rows] != [k for k, _ in samples[:len(rows)]]:
        raise ValueError('Recognition checkpoint is not the selected prefix')
    if any(row.get('split') != identity['split'] for row in rows):
        raise ValueError('Recognition cache contains forbidden/mismatched split')
    if cached.get('complete') and len(rows) != len(samples):
        raise ValueError('Incomplete records marked complete')
    return rows


def summarize(rows):
    from src.student_model.evaluation.cslt_metrics import calculate_edit_distance
    edits = sum(calculate_edit_distance(row['reference_gloss'].split(), row['predicted_gloss'].split()) for row in rows)
    words = sum(len(row['reference_gloss'].split()) for row in rows)
    milliseconds = [row['recognition_ms'] for row in rows]
    noisy = sum(row['reference_gloss'].split() != row['predicted_gloss'].split() for row in rows)
    return dict(samples=len(rows), reference_words=words, word_edits=edits,
                noise_wer=edits / words if words else 0., noisy_samples=noisy,
                noisy_sample_fraction=noisy / len(rows) if rows else 0.,
                mean_recognition_ms=statistics.mean(milliseconds) if milliseconds else 0.,
                total_recognition_seconds=sum(milliseconds) / 1000)


def validate_source_checkpoint(checkpoint, manifest, parity):
    if sha256(checkpoint) != manifest['source_checkpoint_sha256']:
        raise ValueError('Source checkpoint hash mismatch')
    if (parity.get('checkpoint_sha256') != manifest['source_checkpoint_sha256'] or
            parity.get('deployed_ptl_sha256') != manifest['output_sha256'] or
            parity.get('parity_samples', 0) < 20 or parity.get('top1_mismatches') != 0 or parity.get('top3_mismatches') != 0):
        raise ValueError('Source GPU extraction requires successful 20-sample CPU PTL parity')


def initialize_worker(model_path, vocabulary, decoder, threads, device, memory_fraction, source_checkpoint=None):
    global _model, _vocabulary, _decoder, _device
    if os.name == 'nt' and hasattr(os, 'add_dll_directory'):
        os.add_dll_directory(str(Path(sys.executable).resolve().parent))
    import torch
    torch.set_num_threads(threads)
    if device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if source_checkpoint:
        from scripts.deploy.export_for_android import _build_model, _load_weights, CslDailyAndroidWrapper
        model = _build_model()
        _load_weights(model, Path(source_checkpoint))
        _model = CslDailyAndroidWrapper(model).eval().to(device)
    else:
        _model = torch.jit.load(str(model_path), map_location=device).eval()
    _vocabulary, _decoder, _device = vocabulary, decoder, device
    with torch.inference_mode():
        _model(torch.zeros(1, 3, 32, 77, 1, device=device))


def recognize_sample(job):
    import numpy as np
    import torch
    sample_id, metadata, feature_path, expected_hash = job
    started = time.perf_counter()
    if sha256(feature_path) != expected_hash:
        raise ValueError('Feature changed after identity hashing: ' + sample_id)
    features = np.load(feature_path, allow_pickle=False)
    if features.ndim != 3 or features.shape[1:] != (77, 9) or not np.isfinite(features).all():
        raise ValueError('Invalid holistic77 feature: ' + sample_id)
    inputs = torch.from_numpy(np.ascontiguousarray(features[:, :, :3].transpose(2, 0, 1), dtype=np.float32))
    inputs = inputs.unsqueeze(0).unsqueeze(-1).to(_device)
    forward_started = time.perf_counter()
    with torch.inference_mode():
        logits = _model(inputs)[0].cpu()
    forward_ms = (time.perf_counter() - forward_started) * 1000
    evidence = decode_logits(logits, _vocabulary, _decoder)
    return dict(sample_id=sample_id, split=metadata['split'],
                reference_gloss=' '.join(metadata['gloss'].split()),
                reference_text=''.join(metadata['char'].split()),
                feature_frames=len(features), feature_sha256=expected_hash,
                output_time_steps=len(logits), forward_ms=forward_ms,
                recognition_ms=(time.perf_counter() - started) * 1000, **evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--splits', nargs='+', choices=['train', 'dev'], default=['dev', 'train'])
    parser.add_argument('--limit', type=int, default=0, help='Pilot only; changes selection identity')
    parser.add_argument('--train-limit', type=int, default=0, help='Stratified Train pilot; 0 means all representatives')
    parser.add_argument('--dev-limit', type=int, default=0, help='Stratified Dev pilot; 0 means all Dev')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--cuda-memory-fraction', type=float, default=.15)
    parser.add_argument('--allow-new-runtime', action='store_true', help='Parity audit only; normal cache requires 1.13.1 CPU')
    parser.add_argument('--source-checkpoint', type=Path, help='Hash-pinned original source weights, using unchanged owning export wrapper')
    parser.add_argument('--parity-report', type=Path, help='Required 20-Dev CPU1.13 PTL parity report for source CUDA extraction')
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or not 1 <= args.threads <= 2 or not 0 < args.cuda_memory_fraction <= .15 or min(args.limit, args.train_limit, args.dev_limit) < 0:
        parser.error('workers 1..8; threads 1..2; cuda fraction (0,.15]; limit >=0')
    if os.name == 'nt' and hasattr(os, 'add_dll_directory'):
        os.add_dll_directory(str(Path(sys.executable).resolve().parent))
    import torch
    if not args.allow_new_runtime and not args.source_checkpoint and (not torch.__version__.startswith('1.13.1') or args.device != 'cpu'):
        parser.error('Normal extraction requires Android-matched PyTorch 1.13.1 CPU')
    assets = ROOT / 'android/app/src/main/assets'
    model_path = assets / 'csl_daily_holistic77_residual020_v1.ptl'
    vocab_path = assets / 'csl_daily_gloss_vocab.txt'
    model_manifest_path = model_path.with_suffix('.ptl.manifest.json')
    annotations_path = ROOT / 'data/CSL/csl-daily.json'
    features = ROOT / 'processed/csl_daily/skeletons77'
    manifest = json.loads(model_manifest_path.read_text(encoding='utf-8'))
    model_hash = sha256(model_path)
    if model_hash != manifest['output_sha256']:
        raise ValueError('Deployed model manifest/hash mismatch')
    if args.source_checkpoint:
        if not args.parity_report or args.device != 'cuda' or args.workers != 1:
            parser.error('Source checkpoint requires --parity-report, --device cuda, --workers 1')
        validate_source_checkpoint(args.source_checkpoint, manifest, json.loads(args.parity_report.read_text(encoding='utf-8')))
    vocabulary = vocab_path.read_text(encoding='utf-8').splitlines()
    annotations = json.loads(annotations_path.read_text(encoding='utf-8'))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        samples = select_samples(annotations, split)
        full_samples = len(samples)
        stratified_limit = args.train_limit if split == 'train' else args.dev_limit
        if stratified_limit:
            samples = stratified_subset(samples, stratified_limit)
        if args.limit:
            samples = samples[:args.limit]
        features_hash, entries = hash_features(samples, features)
        ids = [k for k, _ in samples]
        identity = dict(schema_version=1, split=split, samples=len(samples),
                        model_sha256=model_hash, vocabulary_sha256=sha256(vocab_path),
                        calibration_manifest_sha256=sha256(model_manifest_path),
                        annotations_sha256=sha256(annotations_path), features_sha256=features_hash,
                        selection_ids=ids, selection_sha256=json_digest(ids),
                        selection_policy='sorted first representative per unique gloss/text pair' if split == 'train' else 'all sorted Dev examples',
                        train_recognition='in-sample; recognizer trained on Train; not out-of-fold',
                        decoder=manifest['decoder'], torch_runtime=torch.__version__,
                        device=args.device, workers=args.workers, threads_per_worker=args.threads,
                        input='float32 raw holistic77 first3 channels [1,3,T,77,1]',
                        runner_sha256=sha256(Path(__file__)), decoder_sha256=sha256(ROOT / 'src/student_model/evaluation/ctc_decoder.py'),
                        pilot_limit=args.limit, python_version=sys.version, cuda_memory_fraction=args.cuda_memory_fraction if args.device == 'cuda' else None)
        identity.update(full_selection_samples=full_samples, stratified_limit=stratified_limit,
                        stratification='proportional largest remainder: 50-frame annotation bins capped at 7; explicit number/negation/person/time flags; signer; SHA256 sample-id ordering' if stratified_limit else None,
                        coverage=len(samples) / full_samples)
        if args.source_checkpoint:
            identity.update(source_checkpoint_sha256=sha256(args.source_checkpoint),
                            runtime_parity_sha256=sha256(args.parity_report),
                            source_export_wrapper_sha256=sha256(ROOT / 'scripts/deploy/export_for_android.py'),
                            source_model_description='same pinned original checkpoint, owning CslDailyAndroidWrapper, TF32 disabled; unchanged deployed PTL CPU parity audited')
        output = args.output_dir / (split + '-recognition.json')
        rows = read_resume(output, identity, samples)
        write_json(args.output_dir / (split + '-features.json'), dict(identity_sha256=json_digest(identity), hashes=entries))
        def checkpoint():
            write_json(output, dict(identity=identity, complete=len(rows) == len(samples),
                                    updated_utc=datetime.now(timezone.utc).isoformat(),
                                    summary=summarize(rows), records=rows))
        checkpoint()
        print(f'{split}: selected={len(samples)} resumed={len(rows)} workers={args.workers} runtime={torch.__version__}', flush=True)
        if len(rows) == len(samples):
            continue
        hashes = dict(entries)
        jobs = [(k, metadata, features / (k + '.npy'), hashes[k]) for k, metadata in samples[len(rows):]]
        initargs = (model_path, vocabulary, manifest['decoder'], args.threads, args.device, args.cuda_memory_fraction, args.source_checkpoint)
        executor = None
        if args.workers == 1:
            initialize_worker(*initargs)
            results = map(recognize_sample, jobs)
        else:
            executor = ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker, initargs=initargs)
            results = executor.map(recognize_sample, jobs, chunksize=1)
        wall_started, initial_rows = time.perf_counter(), len(rows)
        try:
            for row in results:
                rows.append(row)
                if len(rows) % 25 == 0 or len(rows) == len(samples):
                    checkpoint()
                    rate = (time.perf_counter() - wall_started) / (len(rows) - initial_rows)
                    print(f'{split}: {len(rows)}/{len(samples)} wall_s/sample={rate:.3f} ETA_min={(len(samples)-len(rows))*rate/60:.1f}', flush=True)
        finally:
            checkpoint()
            if executor:
                executor.shutdown(wait=True, cancel_futures=True)
        print(json.dumps(summarize(rows), ensure_ascii=True), flush=True)
        if args.device == 'cuda':
            write_json(args.output_dir / (split + '-gpu-resources.json'),
                       dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                            peak_reserved_bytes=torch.cuda.max_memory_reserved(), fraction=args.cuda_memory_fraction))
    return 0


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())
