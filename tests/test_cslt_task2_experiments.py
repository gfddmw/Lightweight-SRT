"""Lightweight queue contracts: no model construction or training."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/train/run_cslt_task2_experiments.py'


@pytest.fixture
def runner():
    assert SCRIPT.is_file(), 'Task 2 queue runner must exist'
    spec = importlib.util.spec_from_file_location('task2_runner', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_recipes_are_independent_and_frozen(runner, tmp_path):
    commands = runner.build_commands(ROOT, tmp_path)
    assert list(commands) == ['E0', 'E1', 'E2', 'E3']
    for name, command in commands.items():
        assert command[:3] == [sys.executable, '-u', str(ROOT / 'src/student_model/train_cslt.py')]
        assert command[command.index('--load_model_checkpoint') + 1] == str(ROOT / runner.CHECKPOINT)
        assert command[command.index('--work_dir') + 1] == str(tmp_path / name)
        assert '--fp16' in command and '--save_dev_predictions' in command
        assert command.count('--activation_offload') == 1
        assert command[command.index('--batch_size') + 1] == '4'
        assert command[command.index('--accumulation_steps') + 1] == '8'
        assert not {'--resume_checkpoint', '--freeze_bn_stats', '--teacher_cache_root'} & set(command)
        assert ('--spatial_augment_probability' in command) == (name == 'E1')
        assert ('--temporal_augment_probability' in command) == (name == 'E2')
        assert ('--aux_ctc_weight' in command) == (name == 'E3')
    assert commands['E2'][commands['E2'].index('--temporal_infeasible_policy') + 1] == 'error'
    assert commands['E3'][commands['E3'].index('--aux_ctc_infeasible_policy') + 1] == 'error'


def test_preflight_rejects_missing_or_changed_sources(runner, tmp_path):
    source = tmp_path / 'source.py'
    source.write_text('pass')
    checkpoint = tmp_path / 'anchor.pt'
    checkpoint.write_bytes(b'anchor')
    valid = dict(status='passed', activation_offload=True, source_sha256={'source.py': runner.sha256(source)},
                 checkpoint_sha256=runner.sha256(checkpoint))
    runner.validate_preflight(valid, tmp_path, checkpoint, {'source.py'})
    with pytest.raises(RuntimeError, match='required source'):
        runner.validate_preflight(valid, tmp_path, checkpoint, {'missing.py'})
    source.write_text('changed')
    with pytest.raises(RuntimeError, match='changed'):
        runner.validate_preflight(valid, tmp_path, checkpoint, {'source.py'})


@pytest.mark.parametrize('reported', [None, False, 'true', 1])
def test_preflight_requires_explicit_verified_activation_offload(runner, tmp_path, reported):
    checkpoint = tmp_path / 'anchor.pt'
    checkpoint.write_bytes(b'anchor')
    report = dict(status='passed', source_sha256={}, checkpoint_sha256=runner.sha256(checkpoint))
    if reported is not None:
        report['activation_offload'] = reported
    with pytest.raises(RuntimeError, match='activation_offload'):
        runner.validate_preflight(report, tmp_path, checkpoint, set())


def test_prepare_claim_is_exclusive_and_never_launches(runner, tmp_path, monkeypatch):
    output = tmp_path / 'queue'
    monkeypatch.setattr(runner, 'capture_provenance', lambda *args: {'test': True})
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *a, **k: pytest.fail('prepare launched training'))
    assert runner.main(['--output-root', str(output), '--prepare-only']) == 0
    manifest = runner.read_json(output / 'manifest.json')
    assert manifest['status'] == 'prepared'
    assert all(row['status'] == 'pending' for row in manifest['runs'].values())
    with pytest.raises(FileExistsError):
        runner.main(['--output-root', str(output), '--prepare-only'])


def test_launch_requires_passed_preflight(runner, tmp_path):
    with pytest.raises(SystemExit):
        runner.main(['--output-root', str(tmp_path / 'queue')])
    assert not (tmp_path / 'queue').exists()


def completed_fixture(runner, directory):
    refs = {f's{i}': list(range(8 if i < 634 else 7)) for i in range(1077)}
    assert sum(map(len, refs.values())) == 8173
    config = {'protocol': 'frozen'}
    runner.write_json(directory / 'run_metadata.json', {'evaluation_config': config})
    for epoch in range(4):
        remaining = 3157 if epoch == 0 else 3000
        rows = []
        for sample, ref in refs.items():
            count = min(remaining, len(ref))
            hyp = [999] * count + ref[count:]
            remaining -= count
            rows.append(dict(sample_id=sample, reference_ids=ref, hypothesis_ids=hyp))
        wer = (3157 if epoch == 0 else 3000) / 8173 * 100
        runner.write_json(directory / f'dev_predictions_epoch_{epoch}.json',
                          dict(epoch=epoch, evaluation_config=config, predictions=rows))
        runner.write_json(directory / f'dev_metrics_epoch_{epoch}.json',
                          dict(epoch=epoch, evaluation_config=config, ctc=dict(wer=wer, num_sentences=1077)))
    runner.write_json(directory / 'best_dev_metrics.json', dict(epoch=1, wer=3000 / 8173 * 100, evaluation_config=config))
    (directory / 'best_model_by_dev_wer.pt').write_bytes(b'checkpoint')
    (directory / 'epoch_3_loss_1.0000.pt').write_bytes(b'checkpoint')
    (directory / 'train.log').write_text('Early stopping at epoch 3.\n')
    return config, refs


def test_summary_recomputes_predictions_and_accepts_explicit_early_stop(runner, tmp_path):
    config, refs = completed_fixture(runner, tmp_path)
    summary = runner.summarize_completed_run(tmp_path, 0, config, refs)
    assert summary['status'] == 'early_stopped'
    assert summary['best_epoch'] == 1
    assert summary['epochs'][0]['errors'] == 3157
    assert summary['epochs'][1]['substitutions'] == 3000


@pytest.mark.parametrize('corruption', ['reference', 'duplicate', 'missing_epoch', 'best', 'config', 'empty_checkpoint', 'incomplete', 'nan', 'row_counts'])
def test_summary_rejects_inconsistent_artifacts(runner, tmp_path, corruption):
    config, refs = completed_fixture(runner, tmp_path)
    path = tmp_path / 'dev_predictions_epoch_2.json'
    payload = runner.read_json(path)
    if corruption == 'reference':
        payload['predictions'][0]['reference_ids'][0] = 50
    elif corruption == 'duplicate':
        payload['predictions'][0]['sample_id'] = 's1'
    elif corruption == 'row_counts':
        payload['predictions'][0]['errors'] = 0
    elif corruption == 'config':
        payload['evaluation_config'] = {}
    elif corruption == 'missing_epoch':
        (tmp_path / 'dev_metrics_epoch_2.json').unlink()
    elif corruption == 'best':
        runner.write_json(tmp_path / 'best_dev_metrics.json', dict(epoch=1, wer=1, evaluation_config=config))
    elif corruption == 'empty_checkpoint':
        (tmp_path / 'best_model_by_dev_wer.pt').write_bytes(b'')
    elif corruption == 'incomplete':
        (tmp_path / 'train.log').write_text('Stopped unexpectedly')
    elif corruption == 'nan':
        metric = runner.read_json(tmp_path / 'dev_metrics_epoch_2.json')
        metric['ctc']['wer'] = float('nan')
        runner.write_json(tmp_path / 'dev_metrics_epoch_2.json', metric)
    runner.write_json(path, payload)
    with pytest.raises(RuntimeError):
        runner.summarize_completed_run(tmp_path, 0, config, refs)


def test_integrity_detects_source_input_and_checkpoint_changes(runner, tmp_path):
    path = tmp_path / 'input.npy'
    path.write_bytes(b'original')
    hashes = {'input.npy': runner.sha256(path)}
    runner.verify_hashes(tmp_path, hashes)
    path.write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='changed'):
        runner.verify_hashes(tmp_path, hashes)


def test_owned_child_terminated_on_interrupt(runner):
    class Child:
        terminated = False
        def poll(self): return None
        def terminate(self): self.terminated = True
        def wait(self, timeout=None): return -15
    child = Child()
    runner.stop_owned_child(child)
    assert child.terminated


def test_trainer_bare_prediction_lists_and_digest_are_verified(runner, tmp_path):
    config, refs = completed_fixture(runner, tmp_path)
    for epoch in range(4):
        path = tmp_path / f'dev_predictions_epoch_{epoch}.json'
        runner.write_json(path, runner.read_json(path)['predictions'])
        metric_path = tmp_path / f'dev_metrics_epoch_{epoch}.json'
        metric = runner.read_json(metric_path)
        metric['ctc']['prediction_sha256'] = runner.sha256(path)
        metric['ctc']['reference_tokens'] = 8173
        runner.write_json(metric_path, metric)
    assert runner.summarize_completed_run(tmp_path, 0, config, refs)['best_epoch'] == 1
    path.write_text(path.read_text() + '\n')
    with pytest.raises(RuntimeError, match='digest'):
        runner.summarize_completed_run(tmp_path, 0, config, refs)


def test_inventory_audits_actual_frames_separately_from_index_length(runner, tmp_path, monkeypatch):
    import numpy as np
    monkeypatch.setattr(runner, 'required_sources', lambda root: {'source.py'})
    monkeypatch.setattr(runner, 'TRAIN_COUNT', 1, raising=False)
    monkeypatch.setattr(runner, 'DEV_COUNT', 1)
    monkeypatch.setattr(runner, 'DEV_TOKENS', 4)
    for name in ('source.py', runner.CHECKPOINT, runner.VOCAB):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'fixture')
    np.save(tmp_path / 'sample.npy', np.zeros((24, 42, 9), dtype=np.float32))
    entry = dict(skeleton='sample.npy', gloss_ids=[6, 79, 10, 149], length=10)
    runner.write_json(tmp_path / runner.INDEX, {
        'S006642_P0000_T00': dict(entry, subset='train'),
        'dev': dict(entry, subset='dev', length=24),
    })
    provenance = runner.capture_provenance(tmp_path)
    assert provenance['inherently_infeasible'] == {'train': [], 'dev': []}
    assert provenance['metadata_infeasible']['train'][0]['sample_id'] == 'S006642_P0000_T00'
    row = provenance['samples']['train']['S006642_P0000_T00']
    assert row['input_frames'] == 24 and row['metadata_frames'] == 10
    assert row['output_frames'] == 6


@pytest.mark.parametrize('interrupt', [False, True])
def test_queue_failure_stops_later_runs_and_records_terminal_status(runner, tmp_path, monkeypatch, interrupt):
    output = tmp_path / 'queue'
    provenance = dict(hashes={}, evaluation_config={}, samples={'dev': {}})
    monkeypatch.setattr(runner, 'capture_provenance', lambda *args: provenance)
    children = []
    class Child:
        pid = 123
        terminated = False
        def poll(self): return None if not self.terminated else -15
        def terminate(self): self.terminated = True
        def wait(self, timeout=None):
            if interrupt and not self.terminated:
                raise KeyboardInterrupt()
            return 1
    def launch(*args, **kwargs):
        children.append(Child())
        assert kwargs['creationflags'] == getattr(runner.subprocess, 'CREATE_NO_WINDOW', 0)
        return children[-1]
    monkeypatch.setattr(runner.subprocess, 'Popen', launch)
    monkeypatch.setattr(runner, 'stop_owned_child', lambda child: child.terminate() if child else None)
    with pytest.raises(KeyboardInterrupt if interrupt else RuntimeError):
        runner.main(['--output-root', str(output), '--preflight', str(tmp_path / 'preflight.json')])
    manifest = runner.read_json(output / 'manifest.json')
    assert len(children) == 1
    assert manifest['status'] == ('interrupted' if interrupt else 'failed')
    assert manifest['runs']['E0']['status'] == manifest['status']
    assert all(manifest['runs'][name]['status'] == 'pending' for name in ('E1', 'E2', 'E3'))
    if interrupt:
        assert children[0].terminated


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows process-tree cleanup')
def test_windows_cleanup_targets_only_owned_process_tree(runner, monkeypatch):
    calls = []
    class Child:
        pid = 12345
        def poll(self): return None
        def terminate(self): pass
        def wait(self, timeout=None): return -15
    def run(command, **kwargs):
        calls.append(command)
        return type('Result', (), {'returncode': 0})()
    monkeypatch.setattr(runner.subprocess, 'run', run)
    runner.stop_owned_child(Child())
    assert calls == [['taskkill', '/PID', '12345', '/T', '/F']]
