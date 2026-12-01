"""Train-only, portable N-best sequence targets with exact raw CTC scores.

Beam scores only select candidates. Stored scores sum *all* CTC alignments of
each selected sequence at temperature one, including repeated-token blanks.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.common.teacher_cache import sha256_file, validate_mska_global_index
from src.common.mska_teacher import build_class_mapping, load_mska_gloss_vocab
from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_nbest_decode


REQUIRED_SOURCES = (
    'teacher_manifest', 'teacher_quality_gate', 'teacher_config',
    'teacher_gloss_dict', 'builder', 'sequence_cache_code', 'decoder',
    'teacher_cache_code', 'mapping_code',
)
REQUIRED_SOURCES_V2 = (
    'teacher_manifest', 'teacher_quality_gate', 'builder',
    'sequence_cache_code', 'decoder', 'teacher_cache_code',
)


def _read_json(path):
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate JSON key: {key}')
            result[key] = value
        return result
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream, object_pairs_hook=unique_pairs)


def _validate_tokens(tokens, *, num_classes, blank_id, label, allowed_ids=None):
    if not isinstance(tokens, list) or any(type(token) is not int for token in tokens):
        raise ValueError(f'{label} must be a list of integer token ids')
    if any(token < 0 or token >= num_classes or token == blank_id
           or (allowed_ids is not None and token not in allowed_ids) for token in tokens):
        raise ValueError(f'{label} contains an invalid or blank token')


def exact_ctc_log_probs(logits, hypotheses, *, blank_id=2004):
    """Return exact uncalibrated log P(y|x), failing on impossible targets."""
    tensor = torch.as_tensor(np.asarray(logits) if isinstance(logits, np.ndarray) else logits,
                             dtype=torch.float32).detach().cpu()
    if tensor.ndim != 2 or tensor.size(0) <= 0 or not 0 <= blank_id < tensor.size(1):
        raise ValueError('logits must have nonempty [T,C] shape and a valid blank')
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError('logits must be finite')
    if not isinstance(hypotheses, list) or not hypotheses:
        raise ValueError('hypotheses must be a nonempty list')
    for candidate in hypotheses:
        _validate_tokens(candidate, num_classes=tensor.size(1), blank_id=blank_id, label='hypothesis')
        minimum = len(candidate) + sum(a == b for a, b in zip(candidate, candidate[1:]))
        if minimum > tensor.size(0):
            raise ValueError('candidate has no CTC alignment (including repeated-token blank steps)')
    count = len(hypotheses)
    targets = torch.tensor([token for candidate in hypotheses for token in candidate], dtype=torch.long)
    with torch.no_grad():
        log_probs = tensor.log_softmax(-1)[:, None, :].expand(-1, count, -1).contiguous()
        scores = -F.ctc_loss(log_probs, targets,
                             torch.full((count,), tensor.size(0), dtype=torch.long),
                             torch.tensor([len(candidate) for candidate in hypotheses], dtype=torch.long),
                             blank=blank_id, reduction='none', zero_infinity=False)
    if not bool(torch.isfinite(scores).all()):
        raise ValueError('candidate CTC log probability is not finite')
    return [float(value) for value in scores]


def make_sequence_record(logits, reference_ids, *, blank_id=2004,
                         beam_width=8, token_top_k=12, nbest_size=8, allowed_token_ids=None):
    """Decode raw logits without a reference restriction, then append GT.

    The optional global lexical allowlist removes vocabulary specials from
    candidate search. Exact scoring still uses every raw logit in softmax.
    """
    # Validate the GT before decoding, including adjacency repeats.
    exact_ctc_log_probs(logits, [reference_ids], blank_id=blank_id)
    candidates = ctc_prefix_beam_nbest_decode(
        logits, blank_id=blank_id, beam_width=beam_width, nbest_size=nbest_size,
        token_top_k=token_top_k, allowed_token_ids=allowed_token_ids, language_model=None,
        lm_weight=0.0, word_bonus=0.0,
    )
    hypotheses = []
    seen = set()
    for item in candidates:
        tokens = list(item['tokens'])
        if tuple(tokens) not in seen and math.isfinite(item['score']):
            seen.add(tuple(tokens))
            hypotheses.append(tokens)
    if tuple(reference_ids) not in seen:
        hypotheses.append(list(reference_ids))
    return {'hypotheses': hypotheses,
            'teacher_log_probs': exact_ctc_log_probs(logits, hypotheses, blank_id=blank_id),
            'reference_ids': list(reference_ids)}


def validate_sequence_record(record, reference_ids, *, num_classes, blank_id, allowed_ids=None):
    """Validate a JSON record without reading teacher tensors or evaluation data."""
    if not isinstance(record, dict) or set(record) != {'hypotheses', 'teacher_log_probs', 'reference_ids'}:
        raise ValueError('sequence record fields must be hypotheses, teacher_log_probs, reference_ids')
    if record['reference_ids'] != reference_ids:
        raise RuntimeError('sequence cache reference does not match the Train global index')
    _validate_tokens(record['reference_ids'], num_classes=num_classes, blank_id=blank_id,
                     label='reference', allowed_ids=allowed_ids)
    hypotheses = record['hypotheses']
    scores = record['teacher_log_probs']
    if not isinstance(hypotheses, list) or not 1 <= len(hypotheses) <= 9:
        raise ValueError('sequence cache requires between one and nine hypotheses')
    if not isinstance(scores, list) or len(scores) != len(hypotheses):
        raise ValueError('teacher_log_probs must align with hypotheses')
    for candidate in hypotheses:
        _validate_tokens(candidate, num_classes=num_classes, blank_id=blank_id,
                         label='hypothesis', allowed_ids=allowed_ids)
    if len({tuple(candidate) for candidate in hypotheses}) != len(hypotheses):
        raise ValueError('sequence cache contains duplicate hypotheses')
    if reference_ids not in hypotheses:
        raise ValueError('sequence cache does not contain the GT hypothesis')
    if any(type(score) not in (int, float) or not math.isfinite(score) or score > 1e-5 for score in scores):
        raise ValueError('teacher_log_probs must be finite nonpositive raw CTC log probabilities')


def load_sequence_kd_cache(path, index_path, vocab_path, require_complete=True, *, require_canonical=True):
    """Load portable JSON, verifying pinned sources, Train coverage and GT.

    ``require_canonical=False`` is an explicit tiny-fixture escape hatch. The
    production builder and trainer use canonical CSL-Daily cardinalities.
    ``require_complete=False`` permits a smoke subset but never Dev/Test IDs.
    """
    path = Path(path)
    if path.is_dir():
        path = path / 'sequence_cache.json'
    value = _read_json(path)
    index = _read_json(index_path)
    vocab_payload = _read_json(vocab_path)
    vocab = vocab_payload.get('vocab', vocab_payload)
    if require_canonical:
        validate_mska_global_index(index)
    elif not isinstance(index, dict) or any(not isinstance(row, dict) or row.get('subset') not in
                                          {'train', 'dev', 'test'} for row in index.values()):
        raise ValueError('invalid global index')
    schema_version = value.get('schema_version')
    if schema_version not in {1, 2} or value.get('subset') != 'train':
        raise RuntimeError('sequence cache must have schema_version in {1, 2} and subset=train')
    if value.get('status') not in {'complete', 'partial'}:
        raise RuntimeError('sequence cache is not complete or a finished partial smoke cache')
    if require_complete and (value.get('status') != 'complete' or value.get('partial') is not False
                             or value.get('training_eligible') is not True):
        raise RuntimeError('training requires a complete, training-eligible sequence cache')
    identity = value.get('identity', {})
    if schema_version == 2 and identity.get('teacher_family') != 'omni-ensemble-kd':
        raise RuntimeError('schema_version=2 sequence cache requires teacher_family=omni-ensemble-kd')
    for key, source in (('index_sha256', index_path), ('vocab_sha256', vocab_path)):
        if identity.get(key) != sha256_file(source):
            raise RuntimeError(f'sequence cache {key} SHA256 does not match the supplied source')
    sources = identity.get('sources', {})
    required_source_names = REQUIRED_SOURCES_V2 if schema_version == 2 else REQUIRED_SOURCES
    if not isinstance(sources, dict) or not set(required_source_names).issubset(sources):
        raise RuntimeError('sequence cache is missing pinned source identities')
    for name, source in sources.items():
        if not isinstance(source, dict) or not isinstance(source.get('path'), str):
            raise ValueError(f'invalid pinned source: {name}')
        relative = Path(source['path'])
        resolved = (path.parent / relative).resolve()
        if relative.is_absolute() or not resolved.is_relative_to(path.parent.resolve()):
            raise ValueError('pinned source paths must be portable and inside the cache directory')
        if sha256_file(resolved) != source.get('sha256'):
            raise RuntimeError(f'sequence cache source {name} SHA256 does not match')
    num_classes = identity.get('num_classes')
    blank_id = identity.get('blank_id')
    if type(num_classes) is not int or type(blank_id) is not int or not 0 <= blank_id < num_classes:
        raise ValueError('invalid sequence cache class layout')
    if schema_version == 2:
        if (num_classes, blank_id, identity.get('logits_layout')) != (2005, 2004, 'student-already-mapped'):
            raise RuntimeError('schema_version=2 omni sequence cache requires student layout 2005/blank2004')
        pinned_manifest = _read_json(path.parent / sources['teacher_manifest']['path'])
        pinned_gate = _read_json(path.parent / sources['teacher_quality_gate']['path'])
        if pinned_manifest.get('teacher', {}).get('family') != 'omni-ensemble-kd':
            raise RuntimeError('pinned teacher manifest must have teacher.family=omni-ensemble-kd')
        if pinned_manifest.get('subset') not in {'train_dev', 'all'}:
            raise RuntimeError('pinned omni teacher manifest must have subset train_dev or all')
        if (identity.get('teacher_manifest_sha256') != sources['teacher_manifest']['sha256']
            or identity.get('teacher_quality_gate_sha256') != sources['teacher_quality_gate']['sha256']):
            raise RuntimeError('sequence cache provenance SHA256 identity conflicts with pinned sources')
        if pinned_gate.get('manifest_sha256') != sources['teacher_manifest']['sha256']:
            raise RuntimeError('pinned omni teacher quality gate does not match pinned manifest')
        gate_checks = pinned_gate.get('checks', {})
        gate_metrics = pinned_gate.get('metrics', {})
        if (not isinstance(gate_checks, dict) or gate_checks.get('exact_time_alignment') is not True
            or not isinstance(gate_metrics, dict) or gate_metrics.get('time_alignment_mismatches') != 0):
            raise RuntimeError('pinned omni teacher quality gate failed exact temporal alignment')
        if gate_checks.get('test_split_excluded') is not True:
            raise RuntimeError('pinned omni teacher quality gate missing test_split_excluded verification')
        if require_complete:
            if pinned_manifest.get('status') != 'complete':
                raise RuntimeError('pinned omni teacher manifest must be complete for training')
            if (pinned_gate.get('gate_type') != 'full-dev-quality'
                or pinned_gate.get('passed') is not True
                or pinned_gate.get('training_eligible') is not True):
                raise RuntimeError('pinned omni teacher quality gate does not pass full-dev training eligibility')
        else:
            if pinned_manifest.get('status') not in {'complete', 'partial'}:
                raise RuntimeError('pinned omni teacher manifest status is invalid')
        pinned_index_sha = pinned_manifest.get('dataset', {}).get('global_index', {}).get('sha256')
        if pinned_index_sha is not None and pinned_index_sha != identity['index_sha256']:
            raise RuntimeError('pinned omni teacher manifest global_index SHA256 does not match')
        pinned_vocab_sha = pinned_manifest.get('teacher', {}).get('gloss_vocab', {}).get('sha256')
        if pinned_vocab_sha is not None and pinned_vocab_sha != identity['vocab_sha256']:
            raise RuntimeError('pinned omni teacher manifest gloss_vocab SHA256 does not match')
    elif require_canonical:
        if (num_classes, blank_id, identity.get('logits_layout')) != (2005, 2004, 'student-already-mapped'):
            raise RuntimeError('canonical sequence cache requires student layout2005/blank2004')
        pinned_manifest = _read_json(path.parent / sources['teacher_manifest']['path'])
        pinned_gate = _read_json(path.parent / sources['teacher_quality_gate']['path'])
        if (pinned_manifest.get('status'), pinned_manifest.get('subset'),
            pinned_manifest.get('output_branch')) != ('complete', 'all', 'official-fused-head-logits'):
            raise RuntimeError('pinned teacher manifest must be the complete all-split fused cache')
        if (pinned_gate.get('gate_type') != 'full-dev-quality' or pinned_gate.get('passed') is not True
            or pinned_gate.get('training_eligible') is not True
            or pinned_gate.get('manifest_sha256') != sources['teacher_manifest']['sha256']):
            raise RuntimeError('pinned teacher quality gate does not validate the source manifest')
        teacher = pinned_manifest.get('teacher', {})
        if teacher.get('family') != 'mska-slr':
            raise RuntimeError('pinned teacher must be MSKA')
        expected_hashes = {
            'teacher_manifest_sha256': sources['teacher_manifest']['sha256'],
            'teacher_quality_gate_sha256': sources['teacher_quality_gate']['sha256'],
            'teacher_checkpoint_sha256': pinned_manifest.get('checkpoint', {}).get('sha256'),
            'teacher_config_sha256': sources['teacher_config']['sha256'],
        }
        if any(identity.get(key) != expected for key, expected in expected_hashes.items()):
            raise RuntimeError('sequence cache provenance SHA256 identity conflicts with pinned sources')
        if (teacher.get('config', {}).get('sha256') != sources['teacher_config']['sha256']
            or teacher.get('gloss_dict', {}).get('sha256') != sources['teacher_gloss_dict']['sha256']
            or teacher.get('gloss_vocab', {}).get('sha256') != identity['vocab_sha256']
            or pinned_manifest.get('dataset', {}).get('global_index', {}).get('sha256') != identity['index_sha256']):
            raise RuntimeError('pinned source SHA256 does not match the teacher manifest')
        mapping = build_class_mapping(
            load_mska_gloss_vocab(path.parent / sources['teacher_gloss_dict']['path']), vocab)
        if (identity.get('teacher_class_mapping') != mapping.teacher_to_student.tolist()
            or teacher.get('class_mapping') != mapping.teacher_to_student.tolist()):
            raise RuntimeError('pinned teacher-to-student class mapping does not match vocabulary')
    if not isinstance(vocab, dict) or any(type(token) is not int or token < 0 or token >= num_classes
                                          for token in vocab.values()):
        raise ValueError('invalid student vocabulary')
    train = {sample_id: row for sample_id, row in index.items() if row['subset'] == 'train'}
    records = value.get('records')
    if not isinstance(records, dict) or not records or not set(records).issubset(train):
        raise RuntimeError('sequence cache has no records or contains Dev/Test/unknown IDs')
    if (require_complete or value['status'] == 'complete') and set(records) != set(train):
        raise RuntimeError('sequence cache does not exactly cover all Train IDs')
    allowed_ids = set(vocab.values()) - ({0, 1, 2, 3} if require_canonical else set())
    for sample_id, record in records.items():
        validate_sequence_record(record, train[sample_id]['gloss_ids'], num_classes=num_classes,
                                 blank_id=blank_id, allowed_ids=allowed_ids)
    return value
