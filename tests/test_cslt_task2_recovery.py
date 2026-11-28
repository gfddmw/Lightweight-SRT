import json
from pathlib import Path

import pytest


def test_recovery_commands_resume_only_e2_and_initialize_e3(tmp_path):
    from scripts.train.resume_cslt_task2_experiments import recovery_commands
    checkpoint = tmp_path / 'parent/E2/epoch_3_loss_0.5149.pt'
    commands = recovery_commands(tmp_path, tmp_path/'new', checkpoint)
    assert list(commands) == ['E2', 'E3']
    e2, e3 = commands.values()
    assert '--load_model_checkpoint' not in e2
    assert e2[e2.index('--resume_checkpoint') + 1] == str(checkpoint)
    assert '--expected_initial_dev_wer' not in e2
    assert '--resume_checkpoint' not in e3
    assert '--load_model_checkpoint' in e3
    assert all('--activation_offload' in c for c in commands.values())


def test_recovery_requires_failed_e2_and_never_restarts_completed_runs(tmp_path):
    from scripts.train.resume_cslt_task2_experiments import recovery_checkpoint
    manifest = dict(status='running', active_run='E2', runs={
        'E0': {'status':'early_stopped'}, 'E1':{'status':'early_stopped'},
        'E2':{'status':'running'}, 'E3':{'status':'pending'}})
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match='failed E2'):
        recovery_checkpoint(tmp_path)
    manifest['status'] = manifest['runs']['E2']['status'] = 'failed'
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    p=tmp_path/'E2'; p.mkdir()
    for epoch in range(4):
        (p/f'dev_metrics_epoch_{epoch}.json').write_text('{}')
        (p/f'dev_predictions_epoch_{epoch}.json').write_text('[]')
    checkpoint=p/'epoch_3_loss_0.5149.pt'; checkpoint.write_bytes(b'checkpoint')
    assert recovery_checkpoint(tmp_path) == (checkpoint, 3)
    (p/'epoch_3_loss_other.pt').write_bytes(b'other')
    with pytest.raises(RuntimeError, match='unique'):
        recovery_checkpoint(tmp_path)
