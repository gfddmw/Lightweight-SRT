"""Integration contracts for training-only augmentation and branch supervision."""
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from src.student_model import train_cslt as trainer


@pytest.mark.parametrize('flags', [
    ['--temporal_augment_probability', 'nan'],
    ['--temporal_augment_probability', '1', '--kd_weight', '.1', '--teacher_cache_root', 'cache'],
    ['--aux_ctc_weight', '-1'], ['--aux_ctc_warmup_steps', '2'],
    ['--expected_initial_dev_wer', '38.627187'],
])
def test_invalid_task2_recipe_is_rejected(flags):
    args = trainer.build_arg_parser().parse_args(flags)
    with pytest.raises(ValueError):
        trainer.validate_args(args)


def test_build_training_transform_is_explicit_and_training_only():
    args = trainer.build_arg_parser().parse_args(['--temporal_augment_probability', '1'])
    transform = trainer.build_training_transform(args)
    assert transform.changes_time
    assert trainer.build_training_transform(trainer.build_arg_parser().parse_args([])) is None


class SmallStudent(nn.Module):
    def __init__(self, channels=6, classes=9):
        super().__init__()
        self.channels = channels
        self.encoder = nn.Sequential(nn.Linear(3, channels), nn.BatchNorm1d(channels), nn.Dropout(.2))
        self.ctc_head = nn.Linear(3 * channels, classes)

    def forward(self, joints, bones, motion):
        features = {}
        for key, value in zip(('joint', 'bone', 'motion'), (joints, bones, motion)):
            x = value.mean(dim=(-1, -2)).transpose(1, 2)
            features[key] = self.encoder(x.reshape(-1, 3)).reshape(x.shape[0], x.shape[1], self.channels)[:, ::4]
        return dict(branch_features=features,
                    ctc_logits=self.ctc_head(torch.cat(list(features.values()), -1)))


def sample():
    x = torch.randn(3, 12, 42)
    return dict(vid='train_sample', joints=x, bones=x.clone(), motion=x.clone(),
                teacher_feat=torch.zeros(0, 1024), teacher_logits=torch.zeros(0, 2005),
                hand_teacher_logits=torch.zeros(0, 2005), gloss_ids=torch.tensor([4, 5]),
                sentence_ids_word=torch.tensor([4]), sentence_ids_char=torch.tensor([4]))


def test_warmup_changes_only_external_heads_and_preserves_bn_and_rng():
    from src.student_model.architecture.logit_loss import MultiTaskLoss
    torch.manual_seed(12)
    model = SmallStudent().train()
    loss = MultiTaskLoss(ctc_blank=8, student_num_classes=9,
                         aux_ctc_weight=.1, aux_ctc_in_channels=6)
    before = trainer.model_state_sha256(model)
    heads_before = {k: v.clone() for k, v in loss.state_dict().items()}
    generator = torch.Generator().manual_seed(10)
    loader = torch.utils.data.DataLoader([sample(), sample()], batch_size=2,
                                        collate_fn=trainer.cslt_collate_fn, generator=generator)
    rng_before = generator.get_state().clone()
    args = trainer.build_arg_parser().parse_args(['--aux_ctc_weight', '.1', '--aux_ctc_warmup_steps', '2'])
    report = trainer.warmup_auxiliary_ctc(model, loss, loader, torch.device('cpu'), args)
    assert report['steps'] == 2 and report['student_unchanged']
    assert trainer.model_state_sha256(model) == before
    assert all(p.grad is None for p in model.parameters())
    assert model.training and model.encoder[1].training
    assert torch.equal(generator.get_state(), rng_before)
    assert any(not torch.equal(v, heads_before[k]) for k, v in loss.state_dict().items())


def test_warmup_does_not_change_persistent_worker_training_order():
    from src.student_model.architecture.logit_loss import MultiTaskLoss
    records = [{**sample(), 'vid': str(i)} for i in range(20)]
    def loader(persistent):
        return torch.utils.data.DataLoader(records, batch_size=4, shuffle=True,
            collate_fn=trainer.cslt_collate_fn, num_workers=1, persistent_workers=persistent,
            generator=torch.Generator().manual_seed(42))
    expected = [vid for batch in loader(False) for vid in batch['vids']]
    training_loader = loader(True)
    args = trainer.build_arg_parser().parse_args(['--aux_ctc_weight', '.1', '--aux_ctc_warmup_steps', '1'])
    loss = MultiTaskLoss(ctc_blank=8, student_num_classes=9, aux_ctc_weight=.1, aux_ctc_in_channels=6)
    trainer.warmup_auxiliary_ctc(SmallStudent(), loss, training_loader, torch.device('cpu'), args)
    actual = [vid for batch in training_loader for vid in batch['vids']]
    assert actual == expected


def test_auxiliary_parameters_are_owned_by_optimizer_once():
    model = SmallStudent()
    aux = nn.Linear(6, 9)
    optimizer = trainer.build_optimizer(model, 'adamw', 1e-5, .5, 1e-4,
                                        extra_parameters=aux.parameters())
    ids = [id(p) for group in optimizer.param_groups for p in group['params']]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in list(model.parameters()) + list(aux.parameters())}


def test_aux_gradient_report_uses_weighted_branch_gradients():
    a = torch.ones(2, requires_grad=True)
    b = torch.ones(2, requires_grad=True)
    losses = {'ctc': a.square().sum() + b.square().sum(), 'aux_ctc': 2 * (a.sum() + b.sum())}
    report = trainer.auxiliary_gradient_diagnostics(losses, {'joint': a, 'bone': b}, .1)
    assert report['weighted_aux_to_main_ratio'] == pytest.approx(.1)
    assert all(torch.isfinite(torch.tensor(x)) for x in report['main_norm_by_branch'].values())


def test_epoch_zero_guard_prevents_training_on_wrong_baseline():
    with pytest.raises(ValueError, match='initial Dev'):
        trainer.validate_initial_dev_wer({'wer': 39.0}, 38.627187079407804)
    trainer.validate_initial_dev_wer({'wer': 38.627187079407804}, 38.627187079407804)


def test_dev_prediction_export_contains_verified_counts(tmp_path):
    class Predictor(nn.Module):
        def forward(self, joints, bones, motion):
            logits = joints.new_full((joints.shape[0], 3, 2005), -100.)
            logits[:, 0, 4] = 100
            logits[:, 1, 2004] = 100
            logits[:, 2, 5] = 100
            return {'ctc_logits': logits}
    loader = torch.utils.data.DataLoader([sample()], collate_fn=trainer.cslt_collate_fn)
    args = trainer.build_arg_parser().parse_args(['--save_dev_predictions', '--work_dir', str(tmp_path)])
    metrics, _ = trainer.evaluate_training_dev(Predictor(), loader, torch.device('cpu'), {4:'a',5:'b'}, args, 0)
    rows = json.loads((tmp_path/'dev_predictions_epoch_0.json').read_text())
    assert rows[0]['sample_id'] == 'train_sample'
    assert metrics['reference_tokens'] == 2 and metrics['wer'] == 0
    assert metrics['substitutions'] == metrics['deletions'] == metrics['insertions'] == 0


def test_training_saves_auxiliary_state_separately_and_resumes_without_rewarming(tmp_path, monkeypatch):
    class Dataset(torch.utils.data.Dataset):
        def __init__(self, **kwargs):
            self.item = sample()
        def __len__(self):
            return 1
        def __getitem__(self, index):
            return self.item
    monkeypatch.setattr(trainer, 'CSLTDataset', Dataset)
    monkeypatch.setattr(trainer, 'build_model', lambda args: SmallStudent(256, 2005))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(trainer, 'evaluate_model', lambda **kw: {'wer': 38.6, 'num_sentences': 1})
    index, vocab = tmp_path/'index.json', tmp_path/'vocab.json'
    index.write_text(json.dumps({'train_sample': {'subset': 'train'}}))
    vocab.write_text(json.dumps({'vocab': {'a': 4, 'b': 5}}))
    flags = ['--global_index_path', str(index), '--student_gloss_vocab_path', str(vocab),
             '--num_workers', '0', '--torch_threads', '1', '--batch_size', '1',
             '--accumulation_steps', '1', '--eval_interval', '1', '--aux_ctc_weight', '.1',
             '--aux_ctc_warmup_steps', '1', '--epochs', '1']
    run = tmp_path/'first'
    trainer.main(flags + ['--work_dir', str(run)])
    checkpoint_path = next(run.glob('epoch_1_*.pt'))
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    assert checkpoint['loss_state_dict']
    assert not any('auxiliary' in k for k in checkpoint['model_state_dict'])
    assert checkpoint['auxiliary_warmup']['student_unchanged']
    assert checkpoint['auxiliary_gradient_diagnostics']['weighted_aux_to_main_ratio'] is not None
    def unexpected_warmup(*args):
        raise AssertionError('must not rewarm trained auxiliary heads on resume')
    monkeypatch.setattr(trainer, 'warmup_auxiliary_ctc', unexpected_warmup)
    resumed = tmp_path/'resumed'
    trainer.main(flags + ['--epochs', '2', '--resume_checkpoint', str(checkpoint_path), '--work_dir', str(resumed)])
    result = torch.load(next(resumed.glob('epoch_2_*.pt')), weights_only=True)
    assert result['auxiliary_warmup'] == checkpoint['auxiliary_warmup']
    assert any(not torch.equal(v, checkpoint['loss_state_dict'][k]) for k,v in result['loss_state_dict'].items())
    with pytest.raises(ValueError, match='recipe differs'):
        trainer.main(flags + ['--aux_ctc_weight', '.2', '--resume_checkpoint', str(checkpoint_path),
                              '--work_dir', str(tmp_path/'incompatible')])


def test_three_consecutive_overflows_persist_all_affected_sample_ids_and_stop(tmp_path, monkeypatch):
    class Dataset(torch.utils.data.Dataset):
        def __init__(self, **kwargs):
            self.item = sample()
        def __len__(self):
            return 3
        def __getitem__(self, index):
            return {**self.item, 'vid': f'sample_{index}'}
    monkeypatch.setattr(trainer, 'CSLTDataset', Dataset)
    monkeypatch.setattr(trainer, 'build_model', lambda args: SmallStudent(256, 2005))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(trainer, 'step_optimizer_with_grad_scaler', lambda *args: dict(
        skipped=True, nonfinite_gradient_tensors=1, gradient_norm=None, scale_before=8., scale_after=4.))
    index, vocab = tmp_path/'index.json', tmp_path/'vocab.json'
    index.write_text(json.dumps({'train_sample': {'subset': 'train'}}))
    vocab.write_text(json.dumps({'vocab': {'a':4, 'b':5}}))
    run = tmp_path/'run'
    with pytest.raises(RuntimeError, match='Three consecutive AMP overflows'):
        trainer.main(['--global_index_path', str(index), '--student_gloss_vocab_path', str(vocab),
                      '--work_dir', str(run), '--num_workers', '0', '--torch_threads', '1',
                      '--epochs', '1', '--batch_size', '1', '--accumulation_steps', '1'])
    events=[json.loads(line) for line in (run/'amp_overflow_events.jsonl').read_text().splitlines()]
    assert len(events) == 3
    assert events[-1]['consecutive_skipped_updates'] == events[-1]['total_skipped_updates'] == 3
    assert {s for e in events for b in e['samples'] for s in b['sample_ids']} == {'sample_0','sample_1','sample_2'}
