"""Optional local supervision training integration and checkpoint identity."""
import json

import numpy as np
import pytest
import torch

from src.student_model.architecture.logit_loss import MultiTaskLoss
from src.student_model import train_cslt


def test_local_multitask_sequence_combination_and_zero_default():
    default = MultiTaskLoss(ctc_blank=3, student_num_classes=4)
    explicit = MultiTaskLoss(ctc_blank=3, student_num_classes=4, local_gloss_weight=0)
    assert explicit.local_gloss is None and not list(explicit.parameters())
    assert explicit.state_dict().keys() == default.state_dict().keys()
    inputs = dict(student_logits=torch.tensor([[[0., 5., 0., 0.], [0., 0., 0., 5.],
                                                [0., 0., 5., 0.]]], requires_grad=True),
                  teacher_logits=None, gloss_ids=torch.tensor([[1, 2]]),
                  student_lengths=torch.tensor([3]), teacher_lengths=None,
                  gloss_lengths=torch.tensor([2]))
    torch.testing.assert_close(default(**inputs)['total'], explicit(**inputs)['total'])
    criterion = MultiTaskLoss(ctc_blank=3, student_num_classes=4, local_gloss_weight=.05,
                              local_gloss_in_channels=4, kd_type='ctc_sequence', kd_weight=.1,
                              ctc_normalization='token')
    candidates = [dict(hypotheses=[[1, 2], []], teacher_log_probs=[-.2, -1.2], reference_ids=[1, 2])]
    with pytest.raises(ValueError, match='encoder_features.*input_lengths'):
        criterion(**inputs, sequence_candidates=candidates)
    features = torch.randn(1, 3, 4, requires_grad=True)
    losses = criterion(**inputs, sequence_candidates=candidates, encoder_features=features,
                       input_lengths=torch.tensor([9]))
    torch.testing.assert_close(losses['total'], losses['ctc'] + .1 * losses['kd'] + .05 * losses['local_gloss'])
    assert criterion.last_local_gloss_diagnostics['accepted_tokens'] == 2
    losses['local_gloss'].backward()
    assert features.grad.abs().sum() > 0
    assert inputs['student_logits'].grad is None


@pytest.mark.parametrize('extra,match', [
    (['--local_gloss_weight', '-1'], 'local_gloss_weight'),
    (['--local_gloss_weight', 'nan'], 'local_gloss_weight'),
    (['--local_gloss_weight', 'inf'], 'local_gloss_weight'),
    (['--local_gloss_min_confidence', 'nan'], 'local_gloss_min_confidence'),
    (['--local_gloss_min_confidence', '1.1'], 'local_gloss_min_confidence'),
    (['--local_gloss_min_frames', '0'], 'local_gloss_min_frames'),
    (['--local_gloss_weight', '.05', '--aux_ctc_weight', '.1'], 'local.*auxiliary'),
])
def test_local_cli_rejects_invalid_configuration(extra, match):
    with pytest.raises(ValueError, match=match):
        train_cslt.validate_args(train_cslt.build_arg_parser().parse_args(extra))


@pytest.mark.parametrize('field,value', [('local_gloss_weight', 0), ('local_gloss_weight', .1),
    ('local_gloss_min_confidence', .4), ('local_gloss_min_frames', 2)])
def test_resume_rejects_changed_local_configuration(field, value):
    args = train_cslt.build_arg_parser().parse_args(['--local_gloss_weight', '.05'])
    saved = train_cslt.local_gloss_training_config(args)
    setattr(args, field, value)
    with pytest.raises(ValueError, match='local gloss'):
        train_cslt.validate_resume_objective({'run_metadata': {'local_gloss_training_config': saved}},
                                              'legacy', None, args=args)


def test_resume_cannot_enable_head_on_old_checkpoint():
    args = train_cslt.build_arg_parser().parse_args(['--local_gloss_weight', '.05'])
    with pytest.raises(ValueError, match='local gloss'):
        train_cslt.validate_resume_objective({}, 'legacy', None, args=args)
    args.local_gloss_weight = 0
    train_cslt.validate_resume_objective({}, 'legacy', None, args=args)


def test_multitask_rejects_local_with_old_auxiliary():
    with pytest.raises(ValueError, match='local.*auxiliary'):
        MultiTaskLoss(local_gloss_weight=.05, aux_ctc_weight=.1)


def test_main_updates_saves_restores_training_only_head_and_epoch_counts(tmp_path, monkeypatch):
    import src.common.sequence_kd_cache as cache_module

    class TinyStudent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(1, 768)
            self.head = torch.nn.Linear(768, 2005)

        def forward(self, joints, bones, motion):
            time = (joints.size(2) - 1) // 4 + 1
            features = self.encoder(joints.new_ones(joints.size(0), time, 1))
            return dict(ctc_logits=self.head(features), encoder_feat=features)

    index, records = {}, {}
    for vid, subset, ids in [('a', 'train', [1]), ('b', 'train', [1, 2]), ('d', 'dev', [2])]:
        skeleton = tmp_path / f'{vid}.npy'
        np.save(skeleton, np.zeros((16, 42, 9), dtype=np.float32))
        index[vid] = dict(subset=subset, skeleton=str(skeleton), gloss_ids=ids,
                          sentence_ids_word=[1], sentence_ids_char=[1],
                          teacher_feat='MUST_NOT_LOAD', teacher_logits='MUST_NOT_LOAD')
        if subset == 'train':
            records[vid] = dict(hypotheses=[ids, []], teacher_log_probs=[-.3, -1.3], reference_ids=ids)
    index_path = tmp_path / 'index.json'
    index_path.write_text(json.dumps(index))
    vocab = tmp_path / 'vocab.json'
    vocab.write_text(json.dumps({'vocab': {'a': 1, 'b': 2}}))
    cache = tmp_path / 'cache.json'
    cache.write_text('{}')
    monkeypatch.setattr(cache_module, 'load_sequence_kd_cache', lambda *a, **kw: {'records': records})
    def forbidden(*a, **kw):
        raise AssertionError('local sequence supervision must not open frame teacher caches')
    monkeypatch.setattr(train_cslt, 'validate_cache_for_training', forbidden)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(train_cslt, 'build_model', lambda args: TinyStudent())
    monkeypatch.setattr(train_cslt, 'evaluate_model', lambda **kw: {'wer': 38.4, 'num_sentences': 1})
    criteria, initial_states, loaded_states = [], [], []
    def capture_criterion(**kwargs):
        criterion = MultiTaskLoss(**kwargs)
        criteria.append(criterion)
        initial_states.append({k: v.detach().clone() for k, v in criterion.state_dict().items()})
        criterion.register_load_state_dict_post_hook(
            lambda module, keys: loaded_states.append({k: v.detach().clone() for k, v in module.state_dict().items()}))
        return criterion
    monkeypatch.setattr(train_cslt, 'MultiTaskLoss', capture_criterion)
    source = tmp_path / 'weights.pt'
    torch.save(TinyStudent().state_dict(), source)
    run = tmp_path / 'run'
    common = ['--kd_type', 'ctc_sequence', '--sequence_kd_cache', str(cache),
              '--ctc_normalization', 'token', '--kd_weight', '.1',
              '--local_gloss_weight', '.05', '--local_gloss_min_confidence', '0',
              '--global_index_path', str(index_path), '--student_gloss_vocab_path', str(vocab),
              '--work_dir', str(run), '--batch_size', '1', '--num_workers', '0',
              '--accumulation_steps', '1', '--torch_threads', '1', '--eval_interval', '1',
              '--lr', '.001']
    train_cslt.main([*common, '--epochs', '1', '--load_model_checkpoint', str(source)])
    path = next(run.glob('epoch_1_*.pt'))
    saved = torch.load(path, weights_only=True)
    assert saved['local_gloss_loss'] > 0
    assert saved['local_gloss_diagnostics']['total_tokens'] == 3
    assert saved['local_gloss_diagnostics']['accepted_tokens'] == 3
    assert any(not torch.equal(saved['loss_state_dict'][key], value) for key, value in initial_states[0].items())
    assert not any('local_gloss' in key for key in saved['model_state_dict'])
    assert saved['run_metadata']['training_only_auxiliary_parameters'] == sum(p.numel() for p in criteria[0].parameters())
    initial_head = MultiTaskLoss(local_gloss_weight=.05).local_gloss
    initial_head.load_state_dict({key.removeprefix('local_gloss.'): value
                                 for key, value in initial_states[0].items()}, strict=True)
    initial_head_hash = train_cslt.model_state_sha256(initial_head)
    assert saved['run_metadata']['local_gloss_initial_state_sha256'] == initial_head_hash
    assert train_cslt.model_state_sha256(criteria[0].local_gloss) != initial_head_hash
    metrics = json.loads((run / 'dev_metrics_epoch_1.json').read_text())
    assert metrics['local_gloss_diagnostics'] == saved['local_gloss_diagnostics']
    assert metrics['local_gloss_loss'] == saved['local_gloss_loss']
    train_cslt.main([*common, '--epochs', '2', '--resume_checkpoint', str(path)])
    assert loaded_states and loaded_states[0].keys() == saved['loss_state_dict'].keys()
    for key, value in loaded_states[0].items():
        torch.testing.assert_close(value, saved['loss_state_dict'][key], rtol=0, atol=0)
    initial_head.load_state_dict({key.removeprefix('local_gloss.'): value
                                 for key, value in saved['loss_state_dict'].items()}, strict=True)
    resumed = torch.load(next(run.glob('epoch_2_*.pt')), weights_only=True)
    assert resumed['local_gloss_diagnostics']['total_tokens'] == 3
    assert resumed['run_metadata']['local_gloss_initial_state_sha256'] == train_cslt.model_state_sha256(initial_head)
    assert any(not torch.equal(resumed['loss_state_dict'][key], value) for key, value in saved['loss_state_dict'].items())
    assert resumed['run_metadata']['local_gloss_training_config'] == saved['run_metadata']['local_gloss_training_config']


@pytest.mark.parametrize('channels', [0, -1, 1.5, float('inf'), float('nan')])
def test_local_multitask_rejects_invalid_feature_channels(channels):
    with pytest.raises(ValueError, match='local_gloss_in_channels'):
        MultiTaskLoss(local_gloss_weight=.05, local_gloss_in_channels=channels)


@pytest.mark.parametrize('frames', [0, -1, 1.5, float('inf'), float('nan')])
def test_local_multitask_rejects_invalid_min_frames(frames):
    with pytest.raises(ValueError, match='local_gloss_min_frames'):
        MultiTaskLoss(local_gloss_weight=.05, local_gloss_min_frames=frames)
