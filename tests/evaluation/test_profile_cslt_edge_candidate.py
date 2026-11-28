import json

import pytest

from scripts.evaluation.profile_cslt_edge_candidate import (
    create_run_directory, digest_json, hash_file, input_inventory,
    verify_deployment, verify_predictions,
)
from src.student_model.evaluation.error_analysis import sentence_errors


def test_full_prediction_coverage_and_reference_integrity():
    refs = {'a': [4, 5], 'b': [6]}
    rows = [sentence_errors(k, v, [4], {}) for k, v in refs.items()]
    metrics = verify_predictions(rows, refs)
    assert metrics['reference_tokens'] == 3
    assert metrics['deletions'] == 1
    assert metrics['substitutions'] == 1
    assert metrics['wer'] == pytest.approx(200 / 3)
    for invalid in (rows[:1], rows + rows[:1]):
        with pytest.raises(ValueError, match='coverage'):
            verify_predictions(invalid, refs)
    rows[0]['reference_ids'] = [9, 5]
    with pytest.raises(ValueError, match='reference'):
        verify_predictions(rows, refs)


def test_prediction_counts_are_recomputed_not_trusted():
    row = sentence_errors('a', [4], [5], {})
    row['substitutions'] = 0
    with pytest.raises(ValueError, match='counts'):
        verify_predictions([row], {'a': [4]})


def test_input_digest_changes_when_features_change(tmp_path):
    data = tmp_path / 'x.npy'
    data.write_bytes(b'first')
    index = {'x': {'subset': 'dev', 'skeleton': str(data), 'gloss_ids': [4]},
             'train': {'subset': 'train', 'skeleton': 'does-not-exist'}}
    first = input_inventory(index, tmp_path)
    assert list(first) == ['x']
    data.write_bytes(b'second')
    assert digest_json(first) != digest_json(input_inventory(index, tmp_path))


def test_deployment_requires_matching_checkpoint_and_actual_file(tmp_path):
    asset = tmp_path / 'student.ptl'
    asset.write_bytes(b'model')
    manifest = dict(source_checkpoint_sha256='a' * 64,
                    input_shape=[1, 3, 'T', 77, 1], output_size_bytes=5,
                    output_sha256=hash_file(asset))
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest))
    assert verify_deployment(asset, path, 'a' * 64, 77)['bytes'] == 5
    with pytest.raises(ValueError, match='checkpoint'):
        verify_deployment(asset, path, 'b' * 64, 77)
    with pytest.raises(ValueError, match='layout'):
        verify_deployment(asset, path, 'a' * 64, 42)
    asset.write_bytes(b'other')
    with pytest.raises(ValueError, match='digest'):
        verify_deployment(asset, path, 'a' * 64, 77)


def test_run_output_is_exclusive(tmp_path):
    output = tmp_path / 'run'
    create_run_directory(output)
    with pytest.raises(FileExistsError):
        create_run_directory(output)


def test_interrupt_persists_ledger_terminal_state(tmp_path, monkeypatch):
    from scripts.evaluation import profile_cslt_edge_candidate as profile
    def interrupt(*args):
        raise KeyboardInterrupt()
    monkeypatch.setattr(profile, 'evaluate_baseline', interrupt)
    output = tmp_path / 'interrupted'
    with pytest.raises(KeyboardInterrupt):
        profile.main(['--output-dir', str(output), '--baseline', 'hand42', '--device', 'cpu'])
    assert json.loads((output / 'ledger.json').read_text())['state'] == 'interrupted'


def test_recursive_asset_inventory_detects_additions(tmp_path):
    from scripts.evaluation.profile_cslt_edge_candidate import model_asset_inventory
    (tmp_path / 'main.ptl').write_bytes(b'a')
    (tmp_path / 'models').mkdir()
    (tmp_path / 'models' / 'front.task').write_bytes(b'bb')
    before = model_asset_inventory(tmp_path)
    assert sum(row['bytes'] for row in before) == 3
    (tmp_path / 'other.pte').write_bytes(b'ccc')
    assert model_asset_inventory(tmp_path) != before


def test_overlay_feature_changes_are_in_input_identity(tmp_path):
    raw = tmp_path / 'raw'
    hands = tmp_path / 'hands'
    raw.mkdir()
    hands.mkdir()
    (raw / 'a.npy').write_bytes(b'raw')
    (hands / 'a.npy').write_bytes(b'hand')
    index = {'a': {'subset': 'dev', 'gloss_ids': [4]}}
    before = input_inventory(index, tmp_path, raw, hands)
    assert before['a']['hand42_overlay']['sha256'] == hash_file(hands / 'a.npy')
    (hands / 'a.npy').write_bytes(b'changed')
    assert digest_json(input_inventory(index, tmp_path, raw, hands)) != digest_json(before)
