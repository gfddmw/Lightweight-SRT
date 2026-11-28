"""A trained local head may initialize a fresh run only with identical students."""
import copy
import hashlib
import json

import pytest
import torch

from src.student_model import train_cslt
from src.student_model.architecture.logit_loss import MultiTaskLoss


def arguments(*extra):
    return train_cslt.build_arg_parser().parse_args([
        '--load_model_checkpoint', 'student.pt', '--local_gloss_weight', '.05', *extra])


def fixture_checkpoint(tmp_path):
    model = torch.nn.Module()
    model.encoder = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))
    criterion = MultiTaskLoss(local_gloss_weight=.05, local_gloss_in_channels=4,
                              ctc_blank=3, student_num_classes=4)
    args = arguments()
    source = dict(model_state_dict=copy.deepcopy(model.state_dict()),
                  loss_state_dict=copy.deepcopy(criterion.state_dict()), epoch=6,
                  run_metadata={'local_gloss_training_config': train_cslt.local_gloss_training_config(args)},
                  optimizer_state_dict={'state': {'unrelated': 'MUST_NOT_LOAD'}})
    path = tmp_path / 'epoch_6.pt'
    torch.save(source, path)
    args.load_local_gloss_checkpoint = str(path)
    target = MultiTaskLoss(local_gloss_weight=.05, local_gloss_in_channels=4,
                           ctc_blank=3, student_num_classes=4)
    return model, target, args, source, path


def test_optional_cli_defaults_off_and_preserves_old_resume_objective():
    args = train_cslt.build_arg_parser().parse_args([])
    assert args.load_local_gloss_checkpoint is None
    train_cslt.validate_args(args)
    train_cslt.validate_resume_objective({}, 'legacy', None, args=args)


@pytest.mark.parametrize('initialization', [[], ['--resume_checkpoint', 'resume.pt'],
    ['--load_weights', 'pretrained.pt'], ['--load_hand42_model_checkpoint', 'hand.pt']])
def test_warmstart_requires_fresh_complete_student(initialization):
    args = train_cslt.build_arg_parser().parse_args([
        *initialization, '--local_gloss_weight', '.05', '--load_local_gloss_checkpoint', 'source.pt'])
    with pytest.raises(ValueError, match='load_local_gloss_checkpoint.*load_model_checkpoint'):
        train_cslt.validate_args(args)


def test_warmstart_requires_enabled_head():
    args = arguments('--local_gloss_weight', '0', '--load_local_gloss_checkpoint', 'source.pt')
    with pytest.raises(ValueError, match='load_local_gloss_checkpoint.*local_gloss_weight'):
        train_cslt.validate_args(args)


def test_loads_only_head_and_keeps_optimizer_fresh(tmp_path):
    model, criterion, args, source, path = fixture_checkpoint(tmp_path)
    student_before = train_cslt.model_state_sha256(model)
    provenance = train_cslt.load_local_gloss_checkpoint(model, criterion, args)
    assert train_cslt.model_state_sha256(model) == student_before
    for key, value in criterion.state_dict().items():
        assert torch.equal(value, source['loss_state_dict'][key])
    optimizer = train_cslt.build_optimizer(model, 'adamw', .001, 1., 0.,
                                          extra_parameters=criterion.parameters())
    assert optimizer.state_dict()['state'] == {}
    assert provenance == dict(source_path=str(path.resolve()),
                              source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              source_epoch=6,
                              loaded_head_sha256=train_cslt.model_state_sha256(criterion.local_gloss))


@pytest.mark.parametrize('mutation,match', [
    ('student', 'student.*match'), ('bn', 'student.*match'),
    ('signed_zero', 'student.*match'), ('missing_student', 'model_state_dict'),
    ('missing_head', 'loss_state_dict'), ('extra_head', 'loss_state_dict'),
    ('wrong_shape', 'loss_state_dict'), ('wrong_dtype', 'loss_state_dict'),
    ('nonfinite', 'finite'), ('config', 'local gloss.*config'),
    ('missing_config', 'local gloss.*config'), ('missing_epoch', 'epoch'),
])
def test_rejects_incompatible_source_without_mutation(tmp_path, mutation, match):
    model, criterion, args, source, path = fixture_checkpoint(tmp_path)
    head_key = next(iter(source['loss_state_dict']))
    if mutation == 'student':
        source['model_state_dict']['encoder.0.weight'][0, 0] += .1
    elif mutation == 'bn':
        source['model_state_dict']['encoder.1.num_batches_tracked'] += 1
    elif mutation == 'signed_zero':
        with torch.no_grad():
            model.encoder[0].bias[0] = 0.
        source['model_state_dict']['encoder.0.bias'][0] = -0.
    elif mutation == 'missing_student':
        source.pop('model_state_dict')
    elif mutation == 'missing_head':
        source.pop('loss_state_dict')
    elif mutation == 'extra_head':
        source['loss_state_dict']['unrelated_trainable.weight'] = torch.ones(2)
    elif mutation == 'wrong_shape':
        source['loss_state_dict'][head_key] = torch.ones(1)
    elif mutation == 'wrong_dtype':
        source['loss_state_dict'][head_key] = source['loss_state_dict'][head_key].double()
    elif mutation == 'nonfinite':
        source['loss_state_dict'][head_key].flatten()[0] = float('nan')
    elif mutation == 'config':
        source['run_metadata']['local_gloss_training_config']['weight'] = .1
    elif mutation == 'missing_config':
        source['run_metadata'] = {}
    elif mutation == 'missing_epoch':
        source.pop('epoch')
    torch.save(source, path)
    student_before = train_cslt.model_state_sha256(model)
    head_before = train_cslt.model_state_sha256(criterion)
    with pytest.raises(ValueError, match=match):
        train_cslt.load_local_gloss_checkpoint(model, criterion, args)
    assert train_cslt.model_state_sha256(model) == student_before
    assert train_cslt.model_state_sha256(criterion) == head_before


def test_rejects_changed_file_before_loading_head(tmp_path, monkeypatch):
    model, criterion, args, source, path = fixture_checkpoint(tmp_path)
    before = train_cslt.model_state_sha256(criterion)
    loader = train_cslt.load_weights_only_checkpoint
    def changed_during_load(filename):
        result = loader(filename)
        with path.open('ab') as stream:
            stream.write(b'changed')
        return result
    monkeypatch.setattr(train_cslt, 'load_weights_only_checkpoint', changed_during_load)
    with pytest.raises(ValueError, match='changed'):
        train_cslt.load_local_gloss_checkpoint(model, criterion, args)
    assert train_cslt.model_state_sha256(criterion) == before


def test_resume_preserves_provenance_without_reopening_source(tmp_path, monkeypatch):
    model, criterion, args, source, path = fixture_checkpoint(tmp_path)
    provenance = train_cslt.load_local_gloss_checkpoint(model, criterion, args)
    path.unlink()
    args.load_local_gloss_checkpoint = None
    args.load_model_checkpoint = None
    args.resume_checkpoint = 'resume.pt'
    checkpoint = {'run_metadata': {'local_gloss_warmstart': provenance,
                  'local_gloss_training_config': train_cslt.local_gloss_training_config(args)}}
    train_cslt.validate_args(args)
    train_cslt.validate_resume_objective(checkpoint, 'legacy', None, args=args)
    def forbidden(*a, **kw):
        raise AssertionError('resume must not reopen the original warm-start source')
    monkeypatch.setattr(train_cslt, 'load_weights_only_checkpoint', forbidden)
    assert train_cslt.load_local_gloss_checkpoint(model, criterion, args,
                                                 resume_checkpoint=checkpoint) == provenance


def test_default_path_leaves_head_unchanged_and_has_no_provenance(tmp_path):
    model, criterion, args, _, _ = fixture_checkpoint(tmp_path)
    args.load_local_gloss_checkpoint = None
    before = train_cslt.model_state_sha256(criterion)
    assert train_cslt.load_local_gloss_checkpoint(model, criterion, args) is None
    assert train_cslt.load_local_gloss_checkpoint(model, criterion, args,
                                                 resume_checkpoint={'run_metadata': {}}) is None
    assert train_cslt.model_state_sha256(criterion) == before


@pytest.mark.parametrize('warmstart', [False, True])
def test_main_records_loaded_head_before_optimizer_and_preserves_resume_provenance(tmp_path, monkeypatch, warmstart):
    """Exercise startup/resume and metadata with no data iteration or updates."""
    model, _, args, source, source_path = fixture_checkpoint(tmp_path)
    student_path = tmp_path / 'student.pt'
    torch.save(model.state_dict(), student_path)
    index = tmp_path / 'index.json'
    index.write_text('{}')
    run = tmp_path / 'run'
    criteria, optimizers = [], []
    def build_model(args):
        # The CLI validates a real positive horizon. Stop before the epoch loop
        # so this startup-only integration cannot perform training updates.
        args.epochs = 0
        return copy.deepcopy(model)
    def criterion_factory(**kwargs):
        kwargs.update(local_gloss_in_channels=4, student_num_classes=4, ctc_blank=3)
        result = MultiTaskLoss(**kwargs)
        criteria.append(result)
        return result
    original_optimizer = train_cslt.build_optimizer
    def optimizer_factory(*args, **kwargs):
        if warmstart and not optimizers:
            for key, value in criteria[-1].state_dict().items():
                assert torch.equal(value, source['loss_state_dict'][key])
        result = original_optimizer(*args, **kwargs)
        assert result.state_dict()['state'] == {}
        optimizers.append(result)
        return result
    monkeypatch.setattr(train_cslt, 'build_model', build_model)
    monkeypatch.setattr(train_cslt, 'MultiTaskLoss', criterion_factory)
    monkeypatch.setattr(train_cslt, 'build_optimizer', optimizer_factory)
    monkeypatch.setattr(train_cslt, 'CSLTDataset', lambda **kwargs: torch.utils.data.TensorDataset(torch.ones(1)))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    common = ['--global_index_path', str(index), '--work_dir', str(run),
              '--local_gloss_weight', '.05', '--epochs', '1', '--eval_interval', '0',
              '--num_workers', '0', '--torch_threads', '1']
    extra = ['--load_local_gloss_checkpoint', str(source_path)] if warmstart else []
    train_cslt.main([*common, '--load_model_checkpoint', str(student_path), *extra])
    metadata = json.loads((run / 'run_metadata.json').read_text())
    assert ('local_gloss_warmstart' in metadata) == warmstart
    assert metadata['local_gloss_initial_state_sha256'] == train_cslt.model_state_sha256(criteria[0].local_gloss)
    if warmstart:
        assert metadata['local_gloss_warmstart']['loaded_head_sha256'] == metadata['local_gloss_initial_state_sha256']
    resume = run / 'resume.pt'
    torch.save(dict(model_state_dict=model.state_dict(), loss_state_dict=criteria[0].state_dict(),
                    optimizer_state_dict=optimizers[0].state_dict(), epoch=0,
                    evaluation_config=None, run_metadata=metadata), resume)
    source_path.unlink()
    train_cslt.main([*common, '--resume_checkpoint', str(resume)])
    resumed = json.loads((run / 'run_metadata.json').read_text())
    assert resumed.get('local_gloss_warmstart') == metadata.get('local_gloss_warmstart')
    assert ('local_gloss_warmstart' in resumed) == warmstart
