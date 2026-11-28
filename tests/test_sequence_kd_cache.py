import itertools
import json
import math
import pickle
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

from src.common import sequence_kd_cache as cache
from src.common.teacher_cache import sha256_file
from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_nbest_decode
from scripts.feature_extraction import cache_ctc_teacher_sequences as builder


def write_json(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


@pytest.fixture
def portable_cache(tmp_path):
    index = tmp_path / 'index.json'
    vocab = tmp_path / 'vocab.json'
    write_json(index, {'train1': {'subset': 'train', 'gloss_ids': [0, 0]},
                       'train2': {'subset': 'train', 'gloss_ids': [1]},
                       'dev1': {'subset': 'dev', 'gloss_ids': [0]}})
    write_json(vocab, {'vocab': {'a': 0, 'b': 1}})
    root = tmp_path / 'sequence'
    root.mkdir()
    source = root / 'source.json'
    source.write_text('{}', encoding='utf-8')
    payload = {'schema_version': 1, 'status': 'complete', 'subset': 'train',
               'partial': False, 'training_eligible': True,
               'identity': {'index_sha256': sha256_file(index),
                            'vocab_sha256': sha256_file(vocab),
                            'blank_id': 2, 'num_classes': 3,
                            'sources': {name: {'path': 'source.json', 'sha256': sha256_file(source)}
                                        for name in cache.REQUIRED_SOURCES}},
               'records': {'train1': {'hypotheses': [[0, 0], [0]],
                                      'teacher_log_probs': [-2.0, -1.0], 'reference_ids': [0, 0]},
                           'train2': {'hypotheses': [[1]],
                                      'teacher_log_probs': [-0.5], 'reference_ids': [1]}}}
    path = root / 'sequence_cache.json'
    write_json(path, payload)
    return path, index, vocab, payload


def test_loader_accepts_repeated_tokens_and_portable_pinned_sources(portable_cache):
    path, index, vocab, payload = portable_cache
    assert cache.load_sequence_kd_cache(path, index, vocab, require_canonical=False) == payload


@pytest.mark.parametrize('damage', ['dev', 'missing', 'duplicate', 'reference', 'nonfinite', 'blank', 'missing_gt'])
def test_loader_rejects_leaks_missing_train_and_bad_records(portable_cache, damage):
    path, index, vocab, payload = portable_cache
    if damage == 'dev':
        payload['records']['dev1'] = payload['records']['train2']
    elif damage == 'missing':
        del payload['records']['train2']
    elif damage == 'duplicate':
        payload['records']['train2']['hypotheses'] *= 2
        payload['records']['train2']['teacher_log_probs'] *= 2
    elif damage == 'reference':
        payload['records']['train2']['reference_ids'] = [0]
    elif damage == 'nonfinite':
        payload['records']['train2']['teacher_log_probs'] = [float('nan')]
    elif damage == 'blank':
        payload['records']['train2']['hypotheses'].append([2])
        payload['records']['train2']['teacher_log_probs'].append(-2.)
    elif damage == 'missing_gt':
        payload['records']['train2']['hypotheses'] = [[0]]
    write_json(path, payload)
    with pytest.raises((ValueError, RuntimeError)):
        cache.load_sequence_kd_cache(path, index, vocab, require_canonical=False)


def test_loader_rejects_partial_for_training_and_corrupt_source(portable_cache):
    path, index, vocab, payload = portable_cache
    payload['partial'] = True
    payload['training_eligible'] = False
    payload['status'] = 'partial'
    del payload['records']['train2']
    write_json(path, payload)
    with pytest.raises(RuntimeError, match='complete'):
        cache.load_sequence_kd_cache(path, index, vocab, require_canonical=False)
    cache.load_sequence_kd_cache(path, index, vocab, require_complete=False, require_canonical=False)
    (path.parent / 'source.json').write_text('corrupted', encoding='utf-8')
    with pytest.raises(RuntimeError, match='SHA256'):
        cache.load_sequence_kd_cache(path, index, vocab, require_complete=False, require_canonical=False)


def collapse(path, blank):
    return [token for i, token in enumerate(path) if token != blank and (i == 0 or token != path[i-1])]


def test_exact_ctc_log_probability_sums_all_paths_including_repeats():
    logits = torch.tensor([[1.2, 0.5, 0.0], [.0, .8, .4], [.7, .1, 1.0]])
    hypotheses = [[0], [0, 0], [], [1, 0]]
    actual = cache.exact_ctc_log_probs(logits, hypotheses, blank_id=2)
    probs = logits.softmax(-1)
    for candidate, score in zip(hypotheses, actual):
        total = sum(math.prod(float(probs[t, token]) for t, token in enumerate(path))
                    for path in itertools.product(range(3), repeat=3) if collapse(path, 2) == candidate)
        assert score == pytest.approx(math.log(total), abs=2e-6)
    with pytest.raises(ValueError, match='align'):
        cache.exact_ctc_log_probs(logits[:2], [[0, 0]], blank_id=2)


def test_candidates_use_raw_exact_probability_and_add_gt_outside_beam():
    logits = np.array([[2., 1., 0.], [2., 1., .1], [2., .8, .2]], np.float32)
    record = cache.make_sequence_record(logits, [1, 1], blank_id=2, beam_width=1, token_top_k=1, nbest_size=1)
    pruned = ctc_prefix_beam_nbest_decode(logits, blank_id=2, beam_width=1, token_top_k=1, nbest_size=1)[0]
    assert record['hypotheses'] == [pruned['tokens'], [1, 1]]
    assert record['teacher_log_probs'][0] > pruned['score'] + 1e-4
    assert record['reference_ids'] == [1, 1]


def test_candidate_rejects_impossible_reference_and_invalid_logits():
    with pytest.raises(ValueError, match='align'):
        cache.make_sequence_record(np.zeros((2, 3), np.float32), [0, 0], blank_id=2)
    with pytest.raises(ValueError, match='finite'):
        cache.make_sequence_record(np.full((3, 3), np.nan), [0], blank_id=2)


def test_production_candidates_exclude_special_tokens_without_changing_raw_scores():
    logits = np.array([[9., 8., 7., 6., 2., 1.], [9., 8., 7., 6., 1., 2.]], np.float32)
    record = cache.make_sequence_record(logits, [4], blank_id=5, allowed_token_ids=[4])
    assert all(token == 4 for candidate in record['hypotheses'] for token in candidate)
    assert record['teacher_log_probs'] == pytest.approx(
        cache.exact_ctc_log_probs(logits, record['hypotheses'], blank_id=5))


@pytest.fixture
def teacher_fixture(tmp_path):
    from src.common import teacher_cache
    root = tmp_path / 'teacher'
    root.mkdir()
    (root / 'logits').mkdir()
    (root / 'skeletons').mkdir()
    index = tmp_path / 'global_index.json'
    vocab = tmp_path / 'gloss_vocab.json'
    rows = {'train1': {'subset': 'train', 'gloss_ids': [4, 4]},
            'train2': {'subset': 'train', 'gloss_ids': [5]},
            'dev1': {'subset': 'dev', 'gloss_ids': [4]},
            'test1': {'subset': 'test', 'gloss_ids': [5]}}
    write_json(index, rows)
    write_json(vocab, {'vocab': {'a': 4, 'b': 5}})
    for name in ('best.pth', 'config.yaml', 'train.annotation'):
        (root / name).write_text(name, encoding='utf-8')
    (root / 'gloss.pkl').write_bytes(pickle.dumps({'<s>': 0, 'a': 1, 'b': 2}))
    def provenance(path):
        return {'path': str(path), 'sha256': sha256_file(path)}
    preprocessing = {
        'input': 'official-mska-csl-daily-hrnet-keypoints', 'keypoint_layout': ['T', 133, 3],
        'image_size': [512, 512],
        'normalization': 'x/512; (512-y)/512; xy=(xy-0.5)/0.5; confidence unchanged',
        'temporal_stride': 4, 'max_chunk_frames': 400,
        'chunking': 'contiguous <=400-frame chunks; last-frame replication per chunk',
        'temporal_alignment': 'exact-ceil(T/4)'}
    manifest = {'status': 'complete', 'subset': 'all', 'sample_ids': list(rows),
                'checkpoint': provenance(root / 'best.pth'), 'preprocessing': preprocessing,
                'output_branch': 'official-fused-head-logits',
                'teacher': {'family': 'mska-slr', 'config': provenance(root / 'config.yaml'),
                            'gloss_dict': provenance(root / 'gloss.pkl'),
                            'gloss_vocab': provenance(vocab), 'class_mapping': [2004, 4, 5],
                            'annotations': [provenance(root / 'train.annotation')]},
                'output': {'num_classes': 2005, 'blank_id': 2004},
                'dataset': {'name': 'CSL-Daily', 'global_index': provenance(index),
                            'split_counts': {'train': 2, 'dev': 1, 'test': 1}, 'total_count': 4,
                            'student_skeleton_root': str(root / 'skeletons')},
                'temporal_lengths': {}, 'tensor_records': {}}
    for sample_id in ('train1', 'train2'):
        np.save(root / 'skeletons' / f'{sample_id}.npy', np.zeros((13, 42, 9), np.float32))
        logits = np.full((4, 2005), -10000., np.float32)
        logits[:, [4, 5, 2004]] = [1.0, .8, .5]
        np.save(root / 'logits' / f'{sample_id}.npy', logits)
        manifest['temporal_lengths'][sample_id] = {'raw_frames': 13, 'teacher_output_steps': 4,
                                                  'student_output_steps': 4}
        manifest['tensor_records'][sample_id] = {'logits': {
            'shape': [4, 2005], 'dtype': 'float32',
            'sha256': sha256_file(root / 'logits' / f'{sample_id}.npy')}}
    write_json(root / 'manifest.json', manifest)
    write_json(root / 'quality_gate.json', {
        'gate_type': 'full-dev-quality', 'passed': True, 'training_eligible': True,
        'manifest_sha256': sha256_file(root / 'manifest.json'),
        'checks': {'exact_time_alignment': True},
        'metrics': {'exact_time_alignment': True, 'time_alignment_mismatches': 0}})
    with mock.patch.dict(teacher_cache.MSKA_CSL_DAILY_SPLIT_COUNTS, {'train': 2, 'dev': 1, 'test': 1}, clear=True):
        yield root, index, vocab


def test_builder_reads_only_train_and_pins_sources(teacher_fixture, tmp_path):
    teacher, index, vocab = teacher_fixture
    output = tmp_path / 'output'
    result = builder.build_sequence_cache(output, teacher, index, vocab)
    value = cache.load_sequence_kd_cache(result, index, vocab)
    assert set(value['records']) == {'train1', 'train2'}
    assert value['identity']['teacher_checkpoint_sha256'] == sha256_file(teacher / 'best.pth')
    assert value['identity']['decode']['temperature'] == 1.0
    assert value['training_eligible'] is True
    assert not (teacher / 'logits' / 'dev1.npy').exists()
    with pytest.raises(FileExistsError):
        builder.build_sequence_cache(output, teacher, index, vocab)


def test_builder_limit_is_deterministic_partial_and_rejects_corrupt_tensor(teacher_fixture, tmp_path):
    teacher, index, vocab = teacher_fixture
    result = builder.build_sequence_cache(tmp_path / 'partial', teacher, index, vocab, limit=1)
    with pytest.raises(RuntimeError, match='complete'):
        cache.load_sequence_kd_cache(result, index, vocab)
    value = cache.load_sequence_kd_cache(result, index, vocab, require_complete=False)
    assert len(value['records']) == 1 and value['partial'] is True
    again = builder.build_sequence_cache(tmp_path / 'partial2', teacher, index, vocab, limit=1)
    assert set(cache.load_sequence_kd_cache(again, index, vocab, require_complete=False)['records']) == set(value['records'])
    (teacher / 'logits' / 'train1.npy').write_bytes(b'corrupt')
    with pytest.raises(RuntimeError, match='SHA256'):
        builder.build_sequence_cache(tmp_path / 'corrupt', teacher, index, vocab)


@pytest.mark.parametrize('field,value', [('blank_id', 0), ('num_classes', 2006),
                                         ('logits_layout', 'teacher'),
                                         ('teacher_checkpoint_sha256', 'wrong')])
def test_canonical_loader_rejects_incompatible_layout_and_provenance(teacher_fixture, tmp_path, field, value):
    teacher, index, vocab = teacher_fixture
    path = builder.build_sequence_cache(tmp_path / field, teacher, index, vocab)
    payload = json.loads(path.read_text(encoding='utf-8'))
    payload['identity'][field] = value
    write_json(path, payload)
    with pytest.raises((RuntimeError, ValueError)):
        cache.load_sequence_kd_cache(path, index, vocab)


def test_resume_uses_completed_verified_rows_and_refuses_complete_output(teacher_fixture, tmp_path):
    teacher, index, vocab = teacher_fixture
    output = tmp_path / 'interrupted'
    original_worker = builder._worker
    def interrupted(task):
        if task[0] == 'train2':
            raise RuntimeError('simulated interrupted build')
        return original_worker(task)
    with mock.patch.object(builder, '_worker', side_effect=interrupted):
        with pytest.raises(RuntimeError, match='interrupted'):
            builder.build_sequence_cache(output, teacher, index, vocab, progress_every=1)
    assert json.loads((output / 'progress.json').read_text(encoding='utf-8'))['status'] == 'failed'
    with (output / 'records.jsonl').open('ab') as journal:
        journal.write(b'{"sample_id": "partial')
    with mock.patch.object(builder, '_worker', wraps=original_worker) as worker:
        path = builder.build_sequence_cache(output, teacher, index, vocab, resume=True)
        assert worker.call_count == 1
    assert len(cache.load_sequence_kd_cache(path, index, vocab)['records']) == 2
    with pytest.raises(RuntimeError, match='unfinished'):
        builder.build_sequence_cache(output, teacher, index, vocab, resume=True)


def test_builder_refuses_failed_quality_and_wrong_vocabulary_mapping(teacher_fixture, tmp_path):
    teacher, index, vocab = teacher_fixture
    gate_path = teacher / 'quality_gate.json'
    gate = json.loads(gate_path.read_text(encoding='utf-8'))
    gate['passed'] = False
    write_json(gate_path, gate)
    with pytest.raises(RuntimeError, match='quality'):
        builder.build_sequence_cache(tmp_path / 'quality', teacher, index, vocab)
    gate['passed'] = True
    manifest_path = teacher / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['teacher']['class_mapping'] = [2004, 5, 4]
    write_json(manifest_path, manifest)
    gate['manifest_sha256'] = sha256_file(manifest_path)
    write_json(gate_path, gate)
    with pytest.raises(RuntimeError, match='mapping'):
        builder.build_sequence_cache(tmp_path / 'mapping', teacher, index, vocab)
