import json
from pathlib import Path

import numpy as np
import pytest

from src.common import keypoint_source_comparison as comparison
from src.common.skeleton_layouts import compute_bones, compute_motion


def pair(frames=3):
    xy = np.linspace(0.1, 0.9, frames * 42 * 2, dtype=np.float32).reshape(frames, 42, 2)
    mp = np.full((frames, 42, 9), 9, dtype=np.float32)
    mp[..., :2] = xy
    hr = np.full((frames, 133, 3), 0.83, dtype=np.float32)
    hr[:, 91:133, :2] = xy * 512
    return mp, hr


def test_common_xy_equivalence_recomputes_bones_motion_and_discards_confidence():
    mp, hr = pair()
    a, b = comparison.convert_pair(mp, hr)
    np.testing.assert_array_equal(a, b)
    assert a.dtype == np.float32 and a.shape == (3, 42, 9)
    np.testing.assert_array_equal(a[..., 3:6], compute_bones(a[..., :3], 'hand42'))
    np.testing.assert_array_equal(a[..., 6:9], compute_motion(a[..., :3]))
    assert np.count_nonzero(a[..., [2, 5, 8]]) == 0
    hr[..., 2] = 0
    np.testing.assert_array_equal(b, comparison.convert_hrnet(hr))


def test_mapping_fingertips_and_clipping_preserve_missing_xy():
    mp, hr = pair()
    mp[:, :21, :3] = 0
    assert np.count_nonzero(comparison.convert_mediapipe(mp)[:, :21, :3]) == 0
    hr[:, 91:133, :2] = 0
    hr[0, 95, :2] = [128, 256]  # left thumb tip = local index 4
    hr[0, 132, :2] = [768, -1]  # right pinky tip = local index 41
    result = comparison.convert_hrnet(hr)
    np.testing.assert_array_equal(result[0, 4, :3], [0.25, 0.5, 0])
    np.testing.assert_array_equal(result[0, 41, :3], [1, 0, 0])


@pytest.mark.parametrize('kind', ['mp', 'hr'])
def test_rejects_nonfinite_wrong_shape_and_dtype(kind):
    mp, hr = pair()
    value, fn = (mp, comparison.convert_mediapipe) if kind == 'mp' else (hr, comparison.convert_hrnet)
    value[0, 0, -1] = np.nan
    with pytest.raises(ValueError, match='finite'):
        fn(value)
    value[0, 0, -1] = 0
    with pytest.raises(ValueError, match='shape'):
        fn(value[:, :-1])
    with pytest.raises(ValueError, match='float32'):
        fn(value.astype(np.float64))
    with pytest.raises(ValueError, match='frames|shape'):
        fn(value[:0])


def test_unequal_frame_lengths_fail_without_resampling():
    mp, hr = pair()
    with pytest.raises(ValueError, match='frame'):
        comparison.convert_pair(mp, hr[:2])


def dataset(tmp_path):
    (tmp_path / 'mp').mkdir()
    (tmp_path / 'hr').mkdir()
    mp, hr = pair()
    index = {}
    for name, subset in [('train_a', 'train'), ('dev_b', 'dev')]:
        np.save(tmp_path / 'mp' / f'{name}.npy', mp)
        np.save(tmp_path / 'hr' / f'{name}.npy', hr)
        index[name] = {'subset': subset, 'skeleton': f'mp/{name}.npy', 'gloss_ids': [2, 1],
                       'sentence_text': 'ground truth', 'length': 999}
    # No Test file exists: even checking/loading it would break the split contract.
    index['test_c'] = {'subset': 'test', 'skeleton': 'DO_NOT_ACCESS.npy'}
    path = tmp_path / 'index.json'
    path.write_text(json.dumps(index), encoding='utf-8')
    return path


def test_builder_skips_test_preserves_gt_records_hashes_and_refuses_overwrite(tmp_path):
    index = dataset(tmp_path)
    out = tmp_path / 'result'
    manifest = comparison.build_comparison_cache(index, tmp_path / 'hr', out, project_root=tmp_path)
    assert manifest['status'] == 'completed'
    assert manifest['artifact_eligible'] is True
    assert manifest['completed_samples'] == 2
    assert set(manifest['samples']) == {'train_a', 'dev_b'}
    canonical = json.loads((out / 'train_dev_index.json').read_text(encoding='utf-8'))
    assert set(canonical) == {'train_a', 'dev_b'}
    assert canonical['train_a']['gloss_ids'] == [2, 1]
    assert canonical['train_a']['length'] == 3
    record = manifest['samples']['train_a']
    assert record['frames'] == 3 and record['ground_truth']['sentence_text'] == 'ground truth'
    for arm in ('mediapipe', 'hrnet'):
        np.testing.assert_array_equal(np.load(out / arm / 'train_a.npy'), comparison.convert_mediapipe(pair()[0]))
        assert len(record['sources'][arm]['sha256']) == 64
        assert record['outputs'][arm]['sha256'] == comparison.file_sha256(out / arm / 'train_a.npy')
    before = (out / 'manifest.json').read_bytes()
    with pytest.raises(FileExistsError):
        comparison.build_comparison_cache(index, tmp_path / 'hr', out, project_root=tmp_path)
    assert (out / 'manifest.json').read_bytes() == before


def test_builder_marks_missing_source_failed_and_never_eligible(tmp_path):
    index = dataset(tmp_path)
    (tmp_path / 'hr' / 'dev_b.npy').unlink()
    out = tmp_path / 'failed'
    with pytest.raises(FileNotFoundError):
        comparison.build_comparison_cache(index, tmp_path / 'hr', out, project_root=tmp_path)
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['status'] == 'failed' and manifest['artifact_eligible'] is False
    assert 'dev_b' in manifest['error']


def test_builder_records_official_layout_metadata_when_present(tmp_path):
    index = dataset(tmp_path)
    metadata = tmp_path / '.venv-mska-hrnet/Lib/site-packages/mmpose/.mim/configs/_base_/datasets/coco_wholebody.py'
    metadata.parent.mkdir(parents=True)
    metadata.write_text('# official dataset mapping', encoding='utf-8')
    manifest = comparison.build_comparison_cache(index, tmp_path / 'hr', tmp_path / 'result', project_root=tmp_path)
    record = next((p for p in manifest['original_provenance'] if p['path'] == str(metadata.resolve())), None)
    assert record is not None
    assert record['sha256'] == comparison.file_sha256(metadata)


def test_source_change_during_read_fails_audit(tmp_path, monkeypatch):
    index = dataset(tmp_path)
    original_load = np.load
    source = tmp_path / 'mp/train_a.npy'

    def changing_load(path, *args, **kwargs):
        result = original_load(path, *args, **kwargs)
        if Path(path) == source:
            np.save(source, result + np.float32(1))
        return result

    monkeypatch.setattr(np, 'load', changing_load)
    with pytest.raises(RuntimeError, match='changed during read'):
        comparison.build_comparison_cache(index, tmp_path / 'hr', tmp_path / 'changed', project_root=tmp_path)
    assert json.loads((tmp_path / 'changed/manifest.json').read_text())['status'] == 'failed'


def test_array_hash_tracks_native_bytes_independent_of_container(tmp_path):
    value = pair()[0]
    np.savez(tmp_path / 'array.npz', value=value)
    with np.load(tmp_path / 'array.npz', allow_pickle=False) as zipped:
        assert comparison.array_sha256(value) == comparison.array_sha256(zipped['value'])
    assert comparison.array_sha256(value) != comparison.array_sha256(value + 1)
