"""Build Train-only N-best KD targets from the verified raw MSKA fused cache.

Example: E:\\python\\python.exe scripts/feature_extraction/cache_ctc_teacher_sequences.py
         --output-dir processed/csl_daily/mska_train_sequence_kd --workers 2
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from src.common.mska_teacher import build_class_mapping, load_mska_gloss_vocab, load_student_gloss_vocab
from src.common.sequence_kd_cache import (
    load_sequence_kd_cache, make_sequence_record, validate_sequence_record,
)
from src.common.teacher_cache import (
    atomic_write_json, sha256_file, validate_cache_for_training,
    validate_mska_global_index, validate_mska_tensor_file,
)


DECODE = {'beam_width': 8, 'token_top_k': 12, 'nbest_size': 8,
          'temperature': 1.0, 'blank_bias': 0.0, 'language_model': None,
          'lm_weight': 0.0, 'word_bonus': 0.0, 'reference_restriction': False,
          'allowed_token_ids': 'lexical-student-ids-4-through-2003-plus-blank2004',
          'probability': 'exact-raw-ctc-loss-zero-infinity-false'}


def _json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def _compact_write(path, value):
    temporary = path.with_suffix('.json.partial')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _worker(task):
    sample_id, logits_path, metadata, time_steps, reference = task
    # SHA is verified before np.load; only explicitly selected Train paths enter workers.
    logits = validate_mska_tensor_file(logits_path, metadata, expected_shape=(time_steps, 2005),
                                       label=f'logits/{sample_id}.npy')
    if logits.dtype != np.float32:
        raise ValueError('sequence targets require the raw fp32 MSKA cache')
    # Copy read-only mmap storage; preserve the raw values exactly.
    record = make_sequence_record(np.array(logits, copy=True), reference,
                                  allowed_token_ids=list(range(4, 2004)))
    return sample_id, record


def _init_worker():
    torch.set_num_threads(1)


def build_sequence_cache(output_dir, teacher_cache_root, index_path, vocab_path,
                         *, limit=None, seed=20261111, workers=1, resume=False, progress_every=50):
    """Build a new directory; explicit resume reuses a verified progress journal.

    All production paths require the canonical 18401/1077/1176 index. No model
    is loaded. Evaluation tensor files are never read or scheduled for work.
    """
    torch.set_num_threads(1)
    output = Path(output_dir).resolve()
    teacher_root = Path(teacher_cache_root).resolve()
    index_path, vocab_path = Path(index_path).resolve(), Path(vocab_path).resolve()
    if output.exists() and not resume:
        raise FileExistsError(f'refusing to overwrite existing sequence cache: {output}')
    if resume and not output.is_dir():
        raise FileNotFoundError(f'cannot resume missing sequence cache: {output}')
    if type(workers) is not int or workers < 1 or progress_every < 1:
        raise ValueError('workers and progress_every must be positive')
    index = _json(index_path)
    validate_mska_global_index(index)
    train_ids = sorted(sample_id for sample_id, row in index.items() if row['subset'] == 'train')
    if limit is not None:
        if type(limit) is not int or not 1 <= limit <= len(train_ids):
            raise ValueError('limit must be a positive value no larger than Train cardinality')
        selected = sorted(random.Random(seed).sample(train_ids, limit))
    else:
        selected = train_ids
    # A limit is always marked partial, even if equal to the Train cardinality.
    partial = limit is not None
    print(f'Verifying teacher provenance and {len(selected)} Train tensors; no Dev/Test logits...', flush=True)
    validated = validate_cache_for_training(teacher_root, selected, require_features=False, require_logits=True)
    manifest = validated['manifest']
    teacher = manifest.get('teacher', {})
    if teacher.get('family') != 'mska-slr' or manifest.get('output_branch') != 'official-fused-head-logits':
        raise RuntimeError('sequence cache requires the verified MSKA official fused head')
    if manifest.get('output', {}).get('num_classes') != 2005 or manifest['output'].get('blank_id') != 2004:
        raise RuntimeError('MSKA cache output must already use the student 2005-class layout, blank2004')
    if manifest['dataset']['global_index']['sha256'] != sha256_file(index_path):
        raise RuntimeError('supplied index SHA256 does not match the teacher cache')
    if teacher['gloss_vocab']['sha256'] != sha256_file(vocab_path):
        raise RuntimeError('supplied vocabulary SHA256 does not match the teacher cache')
    vocabulary = load_student_gloss_vocab(vocab_path)
    mapping = build_class_mapping(load_mska_gloss_vocab(teacher['gloss_dict']['path']), vocabulary)
    if teacher.get('class_mapping') != mapping.teacher_to_student.tolist():
        raise RuntimeError('MSKA teacher-to-student vocabulary mapping is not validated')
    originals = {
        'teacher_manifest': teacher_root / 'manifest.json',
        'teacher_quality_gate': teacher_root / 'quality_gate.json',
        'teacher_config': Path(teacher['config']['path']),
        'teacher_gloss_dict': Path(teacher['gloss_dict']['path']),
        'builder': Path(__file__),
        'sequence_cache_code': PROJECT_ROOT / 'src/common/sequence_kd_cache.py',
        'decoder': PROJECT_ROOT / 'src/student_model/evaluation/ctc_decoder.py',
        'teacher_cache_code': PROJECT_ROOT / 'src/common/teacher_cache.py',
        'mapping_code': PROJECT_ROOT / 'src/common/mska_teacher.py',
    }
    source_metadata = {
        name: {'path': f'sources/{name}{path.suffix}', 'sha256': sha256_file(path)}
        for name, path in originals.items()}
    identity = {
        'index_sha256': sha256_file(index_path), 'vocab_sha256': sha256_file(vocab_path),
        'teacher_manifest_sha256': validated['manifest_sha256'],
        'teacher_quality_gate_sha256': sha256_file(teacher_root / 'quality_gate.json'),
        'teacher_checkpoint_sha256': manifest['checkpoint']['sha256'],
        'teacher_config_sha256': teacher['config']['sha256'],
        'teacher_class_mapping': mapping.teacher_to_student.tolist(),
        'num_classes': 2005, 'blank_id': 2004, 'logits_layout': 'student-already-mapped',
        'decode': DECODE, 'seed': seed, 'limit': limit, 'selected_train_ids': selected,
        'sources': source_metadata,
    }
    state_path, journal_path = output / 'progress.json', output / 'records.jsonl'
    records = {}
    if resume:
        state = _json(state_path)
        if state.get('status') not in {'building', 'failed'}:
            raise RuntimeError('only an unfinished sequence cache can be resumed')
        if state.get('identity') != identity:
            raise RuntimeError('resume sources or configuration SHA256 identities changed')
        for name, metadata in source_metadata.items():
            if sha256_file(output / metadata['path']) != metadata['sha256']:
                raise RuntimeError(f'resume pinned source {name} SHA256 does not match')
        if journal_path.exists():
            # Every accepted row has a newline and valid JSON. A crash can leave
            # only its final line incomplete; remove that suffix before append.
            with journal_path.open('rb+') as journal:
                valid_end = 0
                while line := journal.readline():
                    if not line.endswith(b'\n'):
                        journal.truncate(valid_end)
                        break
                    row = json.loads(line)
                    sample_id = row['sample_id']
                    if sample_id not in selected or sample_id in records:
                        raise RuntimeError('resume journal has duplicate or non-Train IDs')
                    validate_sequence_record(row['record'], index[sample_id]['gloss_ids'], num_classes=2005,
                                             blank_id=2004, allowed_ids=set(vocabulary.values()) - {0, 1, 2, 3})
                    records[sample_id] = row['record']
                    valid_end = journal.tell()
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'sources').mkdir()
        for name, original in originals.items():
            destination = output / source_metadata[name]['path']
            shutil.copyfile(original, destination)
            if sha256_file(destination) != source_metadata[name]['sha256']:
                raise RuntimeError(f'source changed while pinning: {name}')
    started = time.monotonic()
    def update(status, **extra):
        atomic_write_json(state_path, {'schema_version': 1, 'status': status, 'subset': 'train',
                          'partial': partial, 'training_eligible': False, 'identity': identity,
                          'completed': len(records), 'expected': len(selected),
                          'updated_at_utc': datetime.now(timezone.utc).isoformat(), **extra})
    update('building')
    tasks = [(sample_id, str(teacher_root / 'logits' / f'{sample_id}.npy'),
              manifest['tensor_records'][sample_id]['logits'],
              manifest['temporal_lengths'][sample_id]['teacher_output_steps'],
              index[sample_id]['gloss_ids']) for sample_id in selected if sample_id not in records]
    executor = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) if workers > 1 else None
    try:
        results = executor.map(_worker, tasks, chunksize=4) if executor else map(_worker, tasks)
        with journal_path.open('a', encoding='utf-8', newline='\n') as journal:
            for sample_id, record in results:
                validate_sequence_record(record, index[sample_id]['gloss_ids'], num_classes=2005,
                                         blank_id=2004, allowed_ids=set(vocabulary.values()) - {0, 1, 2, 3})
                journal.write(json.dumps({'sample_id': sample_id, 'record': record}, separators=(',', ':'),
                                         allow_nan=False) + '\n')
                records[sample_id] = record
                if len(records) % progress_every == 0 or len(records) == len(selected):
                    journal.flush()
                    os.fsync(journal.fileno())
                    update('building')
                    print(f'Train sequence targets {len(records)}/{len(selected)} '
                          f'({time.monotonic()-started:.1f}s)', flush=True)
        # Source files and source checkpoint remain immutable across the build.
        for name, original in originals.items():
            if sha256_file(original) != source_metadata[name]['sha256']:
                raise RuntimeError(f'source SHA256 changed during build: {name}')
        if sha256_file(manifest['checkpoint']['path']) != identity['teacher_checkpoint_sha256']:
            raise RuntimeError('teacher checkpoint SHA256 changed during build')
        if sha256_file(index_path) != identity['index_sha256'] or sha256_file(vocab_path) != identity['vocab_sha256']:
            raise RuntimeError('index/vocabulary SHA256 changed during build')
        value = {'schema_version': 1, 'status': 'partial' if partial else 'complete', 'subset': 'train',
                 'partial': partial, 'training_eligible': not partial, 'identity': identity,
                 'records': {sample_id: records[sample_id] for sample_id in selected}}
        result_path = output / 'sequence_cache.json'
        _compact_write(result_path, value)
        load_sequence_kd_cache(result_path, index_path, vocab_path, require_complete=not partial)
        update(value['status'], training_eligible=not partial, sequence_cache_sha256=sha256_file(result_path))
        return result_path
    except BaseException as error:
        update('failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        if executor:
            executor.shutdown(wait=True, cancel_futures=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, help='new output directory; existing paths are refused')
    parser.add_argument('--teacher-cache-root', default='processed/csl_daily/mska_teacher_all_fp32_rawlen/fused')
    parser.add_argument('--index-path', default='data/csl_daily/vocabularies/global_index.json')
    parser.add_argument('--vocab-path', default='data/csl_daily/vocabularies/gloss_vocab.json')
    parser.add_argument('--limit', type=int, help='deterministic Train-only smoke subset; always partial/ineligible')
    parser.add_argument('--seed', type=int, default=20261111)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true', help='explicitly resume only unfinished matching sources/config')
    parser.add_argument('--progress-every', type=int, default=50)
    args = parser.parse_args(argv)
    result = build_sequence_cache(args.output_dir, args.teacher_cache_root, args.index_path, args.vocab_path,
                                  limit=args.limit, seed=args.seed, workers=args.workers,
                                  resume=args.resume, progress_every=args.progress_every)
    print(f'Wrote {result}', flush=True)


if __name__ == '__main__':
    main()
