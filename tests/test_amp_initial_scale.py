"""AMP startup scale controls, without training or CUDA dependencies."""
import copy
import json

import pytest
import torch

from src.student_model import train_cslt


def test_cli_preserves_pytorch_initial_scale_default():
    args = train_cslt.build_arg_parser().parse_args([])
    assert args.amp_init_scale == 65536.0
    train_cslt.validate_args(args)


@pytest.mark.parametrize('value', ['0', '-1', 'nan', 'inf', '-inf'])
def test_initial_scale_rejects_nonpositive_or_nonfinite_values(value):
    args = train_cslt.build_arg_parser().parse_args([f'--amp_init_scale={value}'])
    with pytest.raises(ValueError, match='amp_init_scale.*finite.*positive'):
        train_cslt.validate_args(args)


def test_legacy_namespaces_without_initial_scale_remain_valid():
    args = train_cslt.build_arg_parser().parse_args([])
    if hasattr(args, 'amp_init_scale'):
        del args.amp_init_scale
    train_cslt.validate_args(args)


@pytest.fixture
def startup(tmp_path, monkeypatch):
    """Exercise actual startup/resume with a real CPU GradScaler and no epochs."""
    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(1, 2)
    model.ctc_head = torch.nn.Linear(2, 3)
    scalers, optimizers = [], []

    def build_model(args):
        args.epochs = 0
        return copy.deepcopy(model)

    def scaler_factory(**kwargs):
        scaler = torch.amp.GradScaler('cpu', **kwargs)
        scalers.append(scaler)
        return scaler

    original_optimizer = train_cslt.build_optimizer

    def optimizer_factory(*args, **kwargs):
        optimizer = original_optimizer(*args, **kwargs)
        optimizers.append(optimizer)
        return optimizer

    monkeypatch.setattr(train_cslt, 'build_model', build_model)
    monkeypatch.setattr(train_cslt, 'build_optimizer', optimizer_factory)
    monkeypatch.setattr(torch.cuda.amp, 'GradScaler', scaler_factory)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(train_cslt, 'CSLTDataset',
                        lambda **kwargs: torch.utils.data.TensorDataset(torch.ones(1)))
    index = tmp_path / 'index.json'
    index.write_text('{}')
    run = tmp_path / 'run'
    common = ['--global_index_path', str(index), '--work_dir', str(run),
              '--epochs', '1', '--eval_interval', '0', '--num_workers', '0']
    return model, scalers, optimizers, common, run


@pytest.mark.parametrize('initial_scale', [None, 1024.0])
def test_fresh_start_uses_configured_scale_and_records_effective_value(startup, initial_scale):
    _, scalers, _, common, run = startup
    extra = [] if initial_scale is None else ['--amp_init_scale', str(initial_scale)]
    train_cslt.main([*common, '--fp16', *extra])
    expected = 65536.0 if initial_scale is None else initial_scale
    assert scalers[0].get_scale() == expected
    metadata = json.loads((run / 'run_metadata.json').read_text())
    assert metadata['amp_init_scale'] == expected
    assert metadata['amp_start_scale'] == expected


def test_resume_restores_saved_scaler_scale_even_with_different_initial_scale(startup):
    model, scalers, optimizers, common, run = startup
    train_cslt.main([*common, '--fp16', '--amp_init_scale', '1024'])
    metadata = json.loads((run / 'run_metadata.json').read_text())
    state = scalers[0].state_dict()
    state.update(scale=64.0, _growth_tracker=7)
    # Legacy metadata need not contain AMP controls to restore scaler state.
    metadata.pop('amp_init_scale', None)
    metadata.pop('amp_start_scale', None)
    checkpoint = run / 'resume.pt'
    torch.save(dict(model_state_dict=model.state_dict(),
                    optimizer_state_dict=optimizers[0].state_dict(),
                    scaler_state_dict=state, epoch=0,
                    evaluation_config=None, run_metadata=metadata), checkpoint)
    train_cslt.main([*common, '--fp16', '--amp_init_scale', '2048',
                     '--resume_checkpoint', str(checkpoint)])
    assert scalers[1].state_dict() == state
    resumed = json.loads((run / 'run_metadata.json').read_text())
    assert resumed['amp_init_scale'] == 2048.0
    assert resumed['amp_start_scale'] == 64.0


def test_disabled_amp_records_unit_effective_scale(startup):
    _, scalers, _, common, run = startup
    train_cslt.main([*common, '--amp_init_scale', '1024'])
    assert not scalers[0].is_enabled()
    metadata = json.loads((run / 'run_metadata.json').read_text())
    assert metadata['amp_init_scale'] == 1024.0
    assert metadata['amp_start_scale'] == 1.0
