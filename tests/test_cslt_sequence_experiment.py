import json
from pathlib import Path

import pytest


def runner():
    from scripts.train import run_cslt_sequence_experiment
    return run_cslt_sequence_experiment


def test_commands_share_budget_and_normalization(tmp_path):
    module = runner()
    commands = module.build_commands(tmp_path, tmp_path / 'cache.json', .1, False, 3)
    left, right = (commands[k] for k in ('R0', 'R1'))
    for flag in ('--load_model_checkpoint', '--epochs', '--batch_size', '--accumulation_steps',
                 '--temporal_length_min', '--temporal_length_max', '--seed', '--ctc_normalization'):
        assert left[left.index(flag) + 1] == right[right.index(flag) + 1]
    assert left[left.index('--ctc_normalization') + 1] == 'token'
    assert '--sequence_kd_cache' not in left and '--sequence_kd_cache' in right
    assert '--activation_offload' not in left and '--activation_offload' not in right
    assert right[right.index('--kd_weight') + 1] == '0.1'
    assert int(left[left.index('--batch_size') + 1]) * int(left[left.index('--accumulation_steps') + 1]) == 32


def test_commands_reject_invalid_budget(tmp_path):
    module = runner()
    for weight, epochs in ((0, 3), (float('nan'), 3), (.1, 0), (.1, 11)):
        with pytest.raises(ValueError):
            module.build_commands(tmp_path, tmp_path / 'cache.json', weight, False, epochs)


def test_source_verification_rejects_changed_frozen_file(tmp_path):
    module = runner()
    path = tmp_path / 'source.py'
    path.write_text('original', encoding='utf-8')
    hashes = {str(path): module.sha256(path)}
    module.verify_frozen(hashes)
    path.write_text('changed', encoding='utf-8')
    with pytest.raises(RuntimeError, match='changed'):
        module.verify_frozen(hashes)


def test_preflight_rejects_different_initialization_or_cache():
    module = runner()
    record = {'status': 'passed', 'checkpoint_sha256': 'a', 'cache_sha256': 'b',
              'activation_offload': False, 'kd_weight': .1,
              'epoch_zero': {'wer': module.BASELINE_WER}, 'probes': {'R0': {'status': 'passed'}, 'R1': {'status': 'passed'}}}
    record['cache_path'] = str(Path('cache.json').resolve())
    record['frozen_hashes'] = {p: 'a' * 64 for p in module.required_preflight_sources(record['cache_path'])}
    module.validate_preflight(record, 'a', 'b', .1, False)
    with pytest.raises(RuntimeError):
        module.validate_preflight(record, 'wrong', 'b', .1, False)
    with pytest.raises(RuntimeError):
        module.validate_preflight(record, 'a', 'wrong', .1, False)
    with pytest.raises(RuntimeError):
        module.validate_preflight(record, 'a', 'b', .2, False)
    record['frozen_hashes'] = {}
    with pytest.raises(RuntimeError, match='identities'):
        module.validate_preflight(record, 'a', 'b', .1, False)


def test_summary_recomputes_complete_dev_and_requires_finished_training(tmp_path, monkeypatch):
    module = runner()
    refs = {'a': [1, 2]}
    config = {'subset': 'dev'}
    # Exercise wrapper bookkeeping; full-Dev identity itself is verified by the reused auditor.
    calls = []
    def totals(rows, references):
        calls.append((rows, references))
        if rows[0]['reference_ids'] != references['a']:
            raise RuntimeError('reference mismatch')
        return {'wer': module.BASELINE_WER, 'errors': 3143, 'substitutions': 1894,
                'deletions': 1024, 'insertions': 225, 'reference_length': 8173, 'num_sentences': 1077}
    monkeypatch.setattr(module, 'prediction_totals', totals)
    (tmp_path / 'run_metadata.json').write_text(json.dumps({'evaluation_config': config}))
    for epoch in (0, 1):
        payload = [{'sample_id': 'a', 'reference_ids': [1, 2]}]
        prediction_path = tmp_path / f'dev_predictions_epoch_{epoch}.json'
        prediction_path.write_text(json.dumps(payload))
        metrics = {'epoch': epoch, 'evaluation_config': config,
                   'ctc': {'wer': module.BASELINE_WER, 'num_sentences': 1077,
                           'prediction_sha256': module.sha256(prediction_path)}}
        (tmp_path / f'dev_metrics_epoch_{epoch}.json').write_text(json.dumps(metrics))
    (tmp_path / 'best_dev_metrics.json').write_text(json.dumps({'epoch': 0, 'wer': module.BASELINE_WER, 'evaluation_config': config}))
    (tmp_path / 'best_model_by_dev_wer.pt').write_bytes(b'checkpoint')
    (tmp_path / 'epoch_1_loss_0.1234.pt').write_bytes(b'epoch-checkpoint')
    (tmp_path / 'train.log').write_text('Epoch 1 finished\n')
    result = module.summarize_run(tmp_path, 0, config, refs, 1)
    assert result['best_epoch'] == 0 and result['best_trained']['epoch'] == 1 and len(calls) == 2
    with pytest.raises(RuntimeError, match='completion'):
        module.summarize_run(tmp_path, 0, config, refs, 3)
