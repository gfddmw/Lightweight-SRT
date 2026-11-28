"""Training contracts for alignment-free n-best sequence CTC distillation."""
import json
import hashlib

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.student_model.architecture.logit_loss import MultiTaskLoss
from src.student_model.train_cslt import build_arg_parser, prepare_input, validate_args
from src.student_model import train_cslt


class Shorten:
    changes_time = True

    def __call__(self, sample):
        assert 'sequence_candidates' not in sample
        for key in ('joints', 'bones', 'motion'):
            sample[key] = sample[key][:, ::2]
        return sample


@pytest.fixture
def tiny_index(tmp_path):
    index = {}
    for vid, subset, ids in [('a', 'train', [1]), ('b', 'train', [1, 2]), ('d', 'dev', [2])]:
        skeleton = tmp_path / f'{vid}.npy'
        np.save(skeleton, np.zeros((16, 42, 9), dtype=np.float32))
        index[vid] = dict(subset=subset, skeleton=str(skeleton), gloss_ids=ids,
                          sentence_ids_word=[1], sentence_ids_char=[1],
                          teacher_feat='MUST_NOT_LOAD', teacher_logits='MUST_NOT_LOAD')
    path = tmp_path / 'index.json'
    path.write_text(json.dumps(index), encoding='utf-8')
    return path


def rows():
    return {vid: dict(hypotheses=[ids, []], teacher_log_probs=[-.3, -1.3], reference_ids=ids)
            for vid, ids in [('a', [1]), ('b', [1, 2])]}


def test_temporal_augmentation_preserves_sequence_candidates_and_collate_order(tiny_index):
    candidates = rows()
    dataset = CSLTDataset(global_index_path=tiny_index, load_teacher=False,
                          sequence_candidates=candidates, transform=Shorten())
    batch = cslt_collate_fn([dataset[1], dataset[0]])
    assert batch['vids'] == ['b', 'a']
    assert batch['input_lengths'].tolist() == [8, 8]
    assert batch['sequence_candidates'] == [candidates['b'], candidates['a']]
    assert batch['teacher_logits'].numel() == batch['teacher_feats'].numel() == 0
    prepared = prepare_input(batch, torch.device('cpu'))
    assert prepared[6] is None
    assert batch['sequence_candidates'][0]['reference_ids'] == [1, 2]


def test_dev_refuses_sequence_candidates(tiny_index):
    with pytest.raises(ValueError, match='train'):
        CSLTDataset(global_index_path=tiny_index, subset='dev', load_teacher=False,
                    sequence_candidates=rows())


def test_sequence_candidates_require_complete_matching_references(tiny_index):
    with pytest.raises(ValueError, match='coverage'):
        CSLTDataset(global_index_path=tiny_index, load_teacher=False, sequence_candidates={'a': rows()['a']})
    candidates = rows()
    candidates['a']['reference_ids'] = [2]
    with pytest.raises(ValueError, match='reference'):
        CSLTDataset(global_index_path=tiny_index, load_teacher=False, sequence_candidates=candidates)


def test_temporal_frame_logits_still_rejected(tiny_index):
    with pytest.raises(ValueError, match='temporal augmentation'):
        CSLTDataset(global_index_path=tiny_index, load_teacher=False,
                    load_teacher_logits=True, transform=Shorten())


def sequence_args(*extra):
    return build_arg_parser().parse_args(['--kd_type', 'ctc_sequence', '--sequence_kd_cache', 'candidates.json',
                                         '--kd_weight', '.2', '--ctc_normalization', 'token', *extra])


def test_sequence_cli_accepts_time_augmentation():
    validate_args(sequence_args('--temporal_augment_probability', '1'))


@pytest.mark.parametrize('extra,match', [
    (['--ctc_normalization', 'legacy'], 'normalization'),
    (['--kd_weight', '0'], 'positive'),
    (['--sequence_kd_cache', ''], 'sequence_kd_cache'),
    (['--teacher_cache_root', 'raw'], 'frame'),
    (['--hand_teacher_cache_root', 'raw'], 'frame'),
    (['--hand_kd_weight', '.2'], 'hand'),
    (['--aux_ctc_weight', '.2'], 'auxiliary'),
])
def test_sequence_cli_rejects_unsupported_combinations(extra, match):
    with pytest.raises(ValueError, match=match):
        validate_args(sequence_args(*extra))


def test_nonsequence_cli_rejects_sequence_cache():
    args = build_arg_parser().parse_args(['--sequence_kd_cache', 'candidates.json'])
    with pytest.raises(ValueError, match='ctc_sequence'):
        validate_args(args)


def test_main_ctc_and_sequence_loss_share_gt_token_normalization_and_gradient():
    torch.manual_seed(42)
    logits = torch.randn(2, 5, 4, requires_grad=True)
    lengths, gt_lengths = torch.tensor([5, 4]), torch.tensor([1, 2])
    ids = torch.tensor([[1, 0], [1, 2]])
    candidate_rows = list(rows().values())
    criterion = MultiTaskLoss(kd_type='ctc_sequence', kd_weight=.2, ctc_blank=3,
                              student_num_classes=4, ctc_normalization='token')
    result = criterion(logits, None, ids, lengths, None, gt_lengths,
                       sequence_candidates=candidate_rows)
    expected_ctc = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1), ids,
                            lengths, gt_lengths, blank=3, reduction='sum', zero_infinity=True) / 3
    torch.testing.assert_close(result['ctc'], expected_ctc)
    torch.testing.assert_close(result['total'], expected_ctc + .2 * result['kd'])
    result['total'].backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_token_ctc_control_and_legacy_defaults():
    logits = torch.randn(2, 5, 4)
    ids, lengths, gt_lengths = torch.tensor([[1, 0], [1, 2]]), torch.tensor([5, 4]), torch.tensor([1, 2])
    for normalization in ['legacy', 'token']:
        criterion = MultiTaskLoss(ctc_blank=3, ctc_normalization=normalization)
        result = criterion(logits, None, ids, lengths, None, gt_lengths)['ctc']
        expected = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1), ids, lengths,
                              gt_lengths, blank=3, reduction='mean' if normalization == 'legacy' else 'sum',
                              zero_infinity=True)
        if normalization == 'token':
            expected /= 3
        torch.testing.assert_close(result, expected)


def test_resume_refuses_normalization_or_candidate_identity_changes():
    checkpoint = {'run_metadata': {'ctc_normalization': 'token', 'sequence_kd_cache_sha256': 'old'}}
    with pytest.raises(ValueError, match='normalization'):
        train_cslt.validate_resume_objective(checkpoint, 'legacy', 'old')
    with pytest.raises(ValueError, match='cache'):
        train_cslt.validate_resume_objective(checkpoint, 'token', 'new')
    train_cslt.validate_resume_objective(checkpoint, 'token', 'old')
    train_cslt.validate_resume_objective({}, 'legacy', None)


@pytest.mark.parametrize('change', [
    {'kd_weight': .3}, {'kd_type': 'native_frame'}, {'kd_warmup_epochs': 2},
    {'kd_decay_start_epoch': 3}, {'kd_final_weight': .05}, {'epochs': 11},
])
def test_sequence_resume_refuses_changed_kd_recipe(change):
    args = sequence_args('--epochs', '10', '--kd_warmup_epochs', '1',
                         '--kd_decay_start_epoch', '5', '--kd_final_weight', '.1')
    metadata = dict(ctc_normalization='token', sequence_kd_cache_sha256='same',
                    kd_type='ctc_sequence', kd_weight=.2, fused_kd_weight=.2,
                    kd_warmup_epochs=1, kd_decay_start_epoch=5, kd_final_weight=.1, epochs=10)
    for key, value in change.items():
        setattr(args, key, value)
    with pytest.raises(ValueError, match='sequence KD'):
        train_cslt.validate_resume_objective({'run_metadata': metadata}, 'token', 'same', args=args)


def test_sequence_resume_accepts_effective_weight_alias_and_legacy_is_unchanged():
    args = sequence_args('--kd_weight', '0', '--fused_kd_weight', '.2')
    metadata = dict(ctc_normalization='token', sequence_kd_cache_sha256='same',
                    kd_type='ctc_sequence', kd_weight=.2, fused_kd_weight=.2,
                    kd_warmup_epochs=0, kd_decay_start_epoch=0, kd_final_weight=None, epochs=1)
    train_cslt.validate_resume_objective({'run_metadata': metadata}, 'token', 'same', args=args)
    legacy = build_arg_parser().parse_args(['--kd_weight', '.4'])
    train_cslt.validate_resume_objective({}, 'legacy', None, args=legacy)


@pytest.mark.parametrize('fraction', ['0', '1.1', 'nan'])
def test_cli_rejects_invalid_cuda_memory_fraction(fraction):
    args = build_arg_parser().parse_args(['--cuda_memory_fraction', fraction])
    with pytest.raises(ValueError, match='cuda_memory_fraction'):
        validate_args(args)


def test_sequence_main_uses_real_augmented_dataset_without_raw_teacher_loads(tiny_index, tmp_path, monkeypatch):
    import src.common.sequence_kd_cache as cache_module

    class TinyStudent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(1, 2)
            self.head = torch.nn.Linear(2, 2005)

        def forward(self, joints, bones, motion):
            time = (joints.size(2) - 1) // 4 + 1
            feature = joints.new_ones(joints.size(0), time, 1)
            return {'ctc_logits': self.head(self.encoder(feature))}

    cache = tmp_path / 'candidates.json'
    cache.write_text('{"validated_fixture":true}')
    vocab = tmp_path / 'vocab.json'
    vocab.write_text(json.dumps({'vocab': {'a': 1, 'b': 2}}))
    calls = []

    def load_candidates(path, index_path, vocab_path, require_complete):
        calls.append((path, index_path, vocab_path, require_complete))
        return {'records': rows()}

    def forbidden_raw_teacher(*args, **kwargs):
        raise AssertionError('sequence mode must never validate/load frame teacher caches')

    monkeypatch.setattr(cache_module, 'load_sequence_kd_cache', load_candidates)
    monkeypatch.setattr(train_cslt, 'validate_cache_for_training', forbidden_raw_teacher)
    monkeypatch.setattr(train_cslt, 'build_model', lambda args: TinyStudent())
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(train_cslt, 'evaluate_model', lambda **kwargs: {'wer': 38.4, 'num_sentences': 1})
    run = tmp_path / 'run'
    train_cslt.main(['--kd_type', 'ctc_sequence', '--sequence_kd_cache', str(cache),
                     '--ctc_normalization', 'token', '--kd_weight', '.2',
                     '--global_index_path', str(tiny_index), '--student_gloss_vocab_path', str(vocab),
                     '--work_dir', str(run), '--batch_size', '2', '--num_workers', '0',
                     '--accumulation_steps', '1', '--torch_threads', '1', '--epochs', '1',
                     '--eval_interval', '1', '--temporal_augment_probability', '1',
                     '--temporal_length_min', '.5', '--temporal_length_max', '.5'])
    saved = torch.load(next(run.glob('epoch_1_*.pt')), weights_only=True)
    metadata = saved['run_metadata']
    assert metadata['ctc_normalization'] == 'token'
    assert metadata['sequence_kd_training_config']['fused_kd_weight'] == .2
    assert metadata['sequence_kd_cache_sha256'] == hashlib.sha256(cache.read_bytes()).hexdigest()
    assert metadata['teacher_cache_root'] is None
    assert saved['kd_loss'] > 0 and saved['ctc_loss'] > 0
    assert saved['kd_alignment_diagnostics']['sequence']['total_samples'] == 2
    assert len(calls) == 1 and calls[0][-1] is True
    assert json.loads((run / 'run_metadata.json').read_text())['sequence_kd_cache_sha256'] == metadata['sequence_kd_cache_sha256']
