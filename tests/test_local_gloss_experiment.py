import json
from pathlib import Path

import pytest


def module():
    from scripts.train import run_cslt_local_gloss_experiment
    return run_cslt_local_gloss_experiment


def test_commands_only_differ_in_local_weight_and_destination(tmp_path):
    m = module()
    commands = m.build_commands(tmp_path, epochs=10, local_weight=.05, smoke=False)
    control, local = commands['control'], commands['local']
    def strip(command):
        command = list(command)
        for flag in ('--work_dir', '--local_gloss_weight'):
            i = command.index(flag)
            del command[i:i+2]
        return command
    assert strip(control) == strip(local)
    assert local[local.index('--load_model_checkpoint')+1] == str(m.CHECKPOINT)
    assert float(local[local.index('--expected_initial_dev_wer')+1]) == m.BASELINE_WER
    assert local[local.index('--local_gloss_weight')+1] == '0.05'
    assert control[control.index('--local_gloss_weight')+1] == '0.0'
    assert '--max_train_batches' not in local


def test_smoke_is_explicitly_limited_and_effective_batch_preserved(tmp_path):
    m = module()
    commands = m.build_commands(tmp_path, epochs=10, local_weight=.05, smoke=True)
    for command in commands.values():
        assert command[command.index('--epochs')+1] == '1'
        assert command[command.index('--max_train_batches')+1] == '32'
        assert int(command[command.index('--batch_size')+1])*int(command[command.index('--accumulation_steps')+1]) == 32


@pytest.mark.parametrize('weight,epochs', [(0., 10), (float('nan'), 10), (.05, 0), (.05, 11)])
def test_invalid_recipe_rejected(tmp_path, weight, epochs):
    with pytest.raises(ValueError):
        module().build_commands(tmp_path, epochs=epochs, local_weight=weight, smoke=False)


def test_full_run_requires_matching_completed_smoke():
    m = module()
    identity = {'source': 'pinned', 'cache': 'hash'}
    record = {'status': 'completed', 'smoke': True, 'identity': identity,
              'runs': {'control': {'status': 'completed'}, 'local': {'status': 'completed'}}}
    m.validate_preflight(record, identity, ['control', 'local'])
    with pytest.raises(RuntimeError):
        m.validate_preflight({**record, 'identity': {'source': 'changed'}}, identity, ['local'])
    with pytest.raises(RuntimeError):
        m.validate_preflight({**record, 'smoke': False}, identity, ['local'])
    with pytest.raises(RuntimeError):
        m.validate_preflight({**record, 'status': 'running'}, identity, ['local'])


def test_changed_frozen_input_rejected(tmp_path):
    m = module()
    file = tmp_path / 'file.py'
    file.write_text('before', encoding='utf-8')
    hashes = {str(file): m.sha256(file)}
    m.verify_frozen(hashes)
    file.write_text('after', encoding='utf-8')
    with pytest.raises(RuntimeError):
        m.verify_frozen(hashes)


def test_launch_refuses_existing_directory_before_input_loading(tmp_path, monkeypatch):
    m = module()
    destination = tmp_path / 'preserved'
    destination.mkdir()
    (destination / 'user-file').write_text('preserve', encoding='utf-8')
    monkeypatch.setattr(m, 'build_identity', lambda **kwargs: pytest.fail('must refuse first'))
    with pytest.raises(FileExistsError):
        m.main(['--smoke', '--output-root', str(destination)])
    assert (destination / 'user-file').read_text() == 'preserve'


def test_input_inventory_ignores_test_and_binds_actual_features(tmp_path, monkeypatch):
    import numpy as np
    m = module()
    monkeypatch.setattr(m, 'ROOT', tmp_path)
    array = np.ones((8, 42, 9), dtype=np.float32)
    np.save(tmp_path / 'train.npy', array)
    np.save(tmp_path / 'dev.npy', array)
    index = {'a': {'subset': 'train', 'skeleton': 'train.npy', 'gloss_ids': [4]},
             'b': {'subset': 'dev', 'skeleton': 'dev.npy', 'gloss_ids': [4]},
             'c': {'subset': 'test', 'skeleton': 'not-readable.npy', 'gloss_ids': [4]}}
    inputs, hashes, digest = m.input_inventory(index)
    assert set(inputs) == {'a', 'b'} and len(hashes) == 2
    np.save(tmp_path / 'train.npy', array*2)
    _, _, changed = m.input_inventory(index)
    assert changed != digest


def test_disabled_local_metadata_is_safe_in_smoke_summary(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m, 'validate_smoke_checkpoint', lambda *a, **kw: {'verified': True})
    counts = {'wer': m.BASELINE_WER, 'errors': 3133, 'reference_length': 8173, 'num_sentences': 1077}
    monkeypatch.setattr(m, 'prediction_totals', lambda rows, refs: dict(counts))
    config = {'subset': 'dev'}
    (tmp_path / 'run_metadata.json').write_text(json.dumps({'evaluation_config': config, 'local_gloss_training_config': None}))
    for epoch in (0, 1):
        path = tmp_path / f'dev_predictions_epoch_{epoch}.json'
        path.write_text('[]')
        record = {'evaluation_config': config, 'ctc': {'wer': m.BASELINE_WER, 'prediction_sha256': m.sha256(path)}}
        (tmp_path / f'dev_metrics_epoch_{epoch}.json').write_text(json.dumps(record))
    (tmp_path / 'best_dev_metrics.json').write_text(json.dumps({'epoch': 0, 'wer': m.BASELINE_WER}))
    (tmp_path / 'best_model_by_dev_wer.pt').write_bytes(b'best')
    (tmp_path / 'epoch_1_loss_1.0000.pt').write_bytes(b'epoch')
    (tmp_path / 'train.log').write_text('completed')
    assert m.summarize(tmp_path, 0, config, {}, 1, True)['status'] == 'completed'


def test_smoke_checkpoint_requires_real_updates_and_finite_changed_head(tmp_path):
    import torch
    m = module()
    initial = tmp_path / 'initial.pt'
    final = tmp_path / 'final.pt'
    old_model = {'weight': torch.zeros(2)}
    old_head = {'classifier.weight': torch.zeros(2)}
    torch.save({'model_state_dict': old_model}, initial)
    payload = {'model_state_dict': {'weight': torch.ones(2)},
               'loss_state_dict': {'local_gloss.classifier.weight': torch.ones(2)},
               'optimizer_state_dict': {'state': {0: {'step': torch.tensor(2.), 'exp_avg': torch.ones(2)}}},
               'amp_overflow_total': 0}
    old_hash = m.state_dict_sha256(old_head)
    torch.save(payload, final)
    assert m.validate_smoke_checkpoint(final, initial, old_hash)['verified']
    payload['amp_overflow_total'] = 2
    torch.save(payload, final)
    with pytest.raises(RuntimeError, match='overflow'):
        m.validate_smoke_checkpoint(final, initial, old_hash)
    payload['amp_overflow_total'] = 0
    payload['model_state_dict'] = old_model
    torch.save(payload, final)
    with pytest.raises(RuntimeError, match='change'):
        m.validate_smoke_checkpoint(final, initial, old_hash)
    payload['model_state_dict'] = {'weight': torch.ones(2)}
    payload['loss_state_dict']['local_gloss.classifier.weight'][0] = float('nan')
    torch.save(payload, final)
    with pytest.raises(RuntimeError, match='finite'):
        m.validate_smoke_checkpoint(final, initial, old_hash)
