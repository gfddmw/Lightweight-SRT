import json
from pathlib import Path

import pytest

from scripts.train import run_cslt_alignment_comparison as runner


def test_commands_share_initialization_budget_and_protocol(tmp_path):
    commands = runner.build_commands(Path('repo'), tmp_path, {
        'arguments': ['-u', 'src/student_model/train_cslt.py', '--seed', '42',
                      '--load_model_checkpoint', 'anchor.pt', '--epochs', '10',
                      '--work_dir', 'old-run']})
    normalized = []
    for kind, cmd in commands.items():
        assert cmd[cmd.index('--kd_type') + 1] == kind
        assert cmd[cmd.index('--load_model_checkpoint') + 1] == 'anchor.pt'
        assert 'old-run' not in cmd
        assert cmd[cmd.index('--kd_weight') + 1] == '0.1'
        normalized.append([v if v not in (kind, str(tmp_path / kind)) else '<variant>' for v in cmd])
    assert normalized[0] == normalized[1]


def make_completed_run(path, epoch=5, wer=38.5):
    config = {'precision': 'fp32', 'decoder': 'beam'}
    (path / 'dev_metrics_epoch_0.json').write_text(json.dumps({
        'ctc': {'wer': runner.BASELINE_WER, 'num_sentences': 1077}, 'evaluation_config': config}))
    (path / f'dev_metrics_epoch_{epoch}.json').write_text(json.dumps({
        'epoch': epoch, 'ctc': {'wer': wer, 'num_sentences': 1077}, 'evaluation_config': config}))
    (path / 'best_dev_metrics.json').write_text(json.dumps({'epoch': epoch, 'wer': wer}))
    (path / f'epoch_{epoch}_loss_1.0000.pt').touch()
    (path / 'best_model_by_dev_wer.pt').touch()
    (path / 'train.log').write_text(f'Early stopping at epoch {epoch}.\n')
    return config


def test_completion_requires_exit_metrics_checkpoint_and_stop_evidence(tmp_path):
    config = make_completed_run(tmp_path)
    result = runner.summarize_completed_run(tmp_path, 0, config)
    assert result['status'] == 'early_stopped'
    assert result['best_epoch'] == 5
    assert result['delta_baseline_pp'] == pytest.approx(38.5 - runner.BASELINE_WER)
    with pytest.raises(RuntimeError, match='exit'):
        runner.summarize_completed_run(tmp_path, 1, config)
    (tmp_path / 'train.log').write_text('Interrupted')
    with pytest.raises(RuntimeError, match='completion'):
        runner.summarize_completed_run(tmp_path, 0, config)


def test_mismatched_epoch_zero_is_rejected(tmp_path):
    config = make_completed_run(tmp_path)
    p = tmp_path / 'dev_metrics_epoch_0.json'
    data = json.loads(p.read_text())
    data['ctc']['wer'] = 40.0
    p.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match='initial'):
        runner.summarize_completed_run(tmp_path, 0, config)


def test_queue_stops_after_first_process_failure(tmp_path, monkeypatch):
    baseline = tmp_path / 'baseline'
    baseline.mkdir()
    (baseline / 'launch.json').write_text(json.dumps({'arguments': [
        '-u', 'train.py', '--load_model_checkpoint', 'anchor.pt', '--work_dir', 'old']}))
    (baseline / 'run_metadata.json').write_text(json.dumps({'evaluation_config': {}}))
    monkeypatch.setattr(runner, 'BASELINE', baseline)
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'sha256', lambda path: 'unchanged')
    calls = []

    class FailedProcess:
        pid = 123

        def __init__(self, command, **kwargs):
            calls.append(command)

        def wait(self):
            return 1

    monkeypatch.setattr(runner.subprocess, 'Popen', FailedProcess)
    output = tmp_path / 'comparison'
    with pytest.raises(RuntimeError, match='exit code 1'):
        runner.main(['--output-root', str(output)])
    state = runner.read_json(output / 'comparison.json')
    assert state['status'] == 'failed'
    assert state['runs']['ctc_window']['status'] == 'pending'
    assert len(calls) == 1
    assert not (output / 'ctc_window').exists()
    with pytest.raises(RuntimeError, match='already exists'):
        runner.main(['--output-root', str(output)])
    assert len(calls) == 1
