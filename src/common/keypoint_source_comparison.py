"""Auditable Train/Dev conversion to a common hand42 xy+0 contract.

The historical source pipelines differ in interpolation and have no stored PTS.
Equal array lengths therefore do not establish frame timestamp alignment.
No extractor is imported here (the MediaPipe extractor mutates process state).
"""

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.common.skeleton_layouts import compute_bones, compute_motion


RECIPE = {
    'layout': 'hand42:left21,right21;wrist,thumb,index,middle,ring,pinky',
    'mediapipe': 'source [T,42,9] first xyz stream, retain xy',
    'hrnet': 'COCO-WholeBody left 91:112 right 112:133; xy / 512',
    'coordinates': 'clip both xy to [0,1]; z=0; no confidence threshold',
    'streams': 'concatenate joint,bone,motion using skeleton_layouts hand42',
    'dtype': 'float32',
    'interpolation': 'none added; retain historical source preprocessing',
    'alignment_limitation': 'equal T only; historical caches have no PTS',
}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(array):
    """Hash dtype/shape plus native contiguous bytes, independent of NPY/NPZ container."""
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(json.dumps({'dtype': array.dtype.str, 'shape': array.shape}, sort_keys=True).encode())
    digest.update(memoryview(array).cast('B'))
    return digest.hexdigest()


def _validate(source, shape, name):
    if not isinstance(source, np.ndarray) or source.ndim != 3 or source.shape[1:] != shape or source.shape[0] < 1:
        raise ValueError(f'{name} shape must be [T>0,{shape[0]},{shape[1]}]')
    if source.dtype != np.float32:
        raise ValueError(f'{name} dtype must be float32, got {source.dtype}')
    if not np.isfinite(source).all():
        raise ValueError(f'{name} must contain only finite values')


def _streams(xy):
    joints = np.zeros((*xy.shape[:2], 3), dtype=np.float32)
    joints[..., :2] = np.clip(xy, 0, 1)
    return np.concatenate([joints, compute_bones(joints, 'hand42'), compute_motion(joints)], axis=-1)


def convert_mediapipe(source):
    _validate(source, (42, 9), 'MediaPipe')
    return _streams(source[..., :2])


def convert_hrnet(source):
    _validate(source, (133, 3), 'HRNet')
    return _streams(source[:, 91:133, :2] / np.float32(512))


def convert_pair(mediapipe, hrnet):
    a, b = convert_mediapipe(mediapipe), convert_hrnet(hrnet)
    if a.shape[0] != b.shape[0]:
        raise ValueError(f'Unequal frame counts: MediaPipe={a.shape[0]}, HRNet={b.shape[0]}; no resampling permitted')
    return a, b


def _atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _resolve(path, project_root):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def _load_stable(path):
    before = file_sha256(path)
    array = np.load(path, allow_pickle=False)
    after = file_sha256(path)
    if before != after:
        raise RuntimeError(f'Source changed during read: {path}')
    return array, {'path': str(path), 'sha256': before, 'array_sha256': array_sha256(array)}


def _diagnostics(mp, hr):
    result = {}
    for arm, xy in [('mediapipe', mp[..., :2]), ('hrnet', hr[:, 91:133, :2] / np.float32(512))]:
        result[arm] = {
            'zero_left_hand_frames': int(np.all(xy[:, :21] == 0, axis=(1, 2)).sum()),
            'zero_right_hand_frames': int(np.all(xy[:, 21:] == 0, axis=(1, 2)).sum()),
            'clamped_coordinates': int(((xy < 0) | (xy > 1)).sum()),
        }
    result['hrnet']['confidence_quantiles_diagnostic_only'] = np.quantile(hr[:, 91:133, 2], [0, .25, .5, .75, 1]).tolist()
    return result


def build_comparison_cache(index_path, hrnet_dir, output_root, *, project_root=None,
                           provenance_paths=None, progress_interval=256):
    """Build a fresh immutable cache; a failed manifest is never training eligible.

    Only train/dev entries are traversed. Test skeletons are never accessed. The
    canonical index is shared by arms; training overrides its skeleton directory.
    Sources are hashed around reads and again before completion.
    """
    if progress_interval < 1:
        raise ValueError('progress_interval must be positive')
    project_root = Path(project_root or Path.cwd()).resolve()
    index_path = _resolve(index_path, project_root)
    hrnet_dir = _resolve(hrnet_dir, project_root)
    output_root = _resolve(output_root, project_root)
    output_root.mkdir(parents=True, exist_ok=False)
    manifest_path = output_root / 'manifest.json'
    manifest = {'schema_version': 1, 'status': 'building', 'artifact_eligible': False,
                'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'recipe': RECIPE, 'completed_samples': 0, 'samples': {},
                'source_stability_verified': False, 'output_root': str(output_root)}
    _atomic_json(manifest_path, manifest)
    try:
        index_hash = file_sha256(index_path)
        full_index = json.loads(index_path.read_text(encoding='utf-8-sig'))
        if not isinstance(full_index, dict):
            raise ValueError('index must map sample ids to metadata')
        index = {sid: meta for sid, meta in full_index.items() if str(meta.get('subset', '')).lower() in ('train', 'dev')}
        if not index:
            raise ValueError('index contains no Train/Dev samples')
        manifest['input_index'] = {'path': str(index_path), 'sha256': index_hash}
        manifest['expected_samples'] = len(index)
        manifest['subset_counts'] = {subset: sum(str(m['subset']).lower() == subset for m in index.values()) for subset in ('train', 'dev')}
        code_root = Path(__file__).resolve().parents[2]
        code_paths = [Path(__file__).resolve(), code_root / 'src/common/skeleton_layouts.py',
                      code_root / 'scripts/feature_extraction/prepare_keypoint_source_comparison.py']
        manifest['source_code'] = [{'path': str(path), 'sha256': file_sha256(path)} for path in code_paths]
        defaults = [project_root / 'scripts/feature_extraction/extract_skeleton_csl_daily.py',
                    project_root / 'scripts/feature_extraction/extract_hrnet_wholebody_keypoints.py',
                    project_root / '.venv-mska-hrnet/Lib/site-packages/mmpose/.mim/configs/_base_/datasets/coco_wholebody.py',
                    hrnet_dir.parent / 'manifest.json']
        provenance = [_resolve(p, project_root) for p in provenance_paths] if provenance_paths is not None else [p for p in defaults if p.is_file()]
        manifest['original_provenance'] = []
        for path in provenance:
            record = {'path': str(path), 'sha256': file_sha256(path)}
            if path.suffix == '.json':
                # Keep extraction settings without carrying Test sample metadata.
                original = json.loads(path.read_text(encoding='utf-8-sig'))
                if isinstance(original, dict):
                    record['extraction_metadata'] = {k: v for k, v in original.items() if k not in ('samples', 'failures', 'errors')}
            manifest['original_provenance'].append(record)
        for arm in ('mediapipe', 'hrnet'):
            (output_root / arm).mkdir()
        canonical = {}
        for position, (sample_id, meta) in enumerate(index.items(), 1):
            if Path(sample_id).name != sample_id or sample_id in ('.', '..') or '/' in sample_id or '\\' in sample_id:
                raise ValueError(f'Unsafe sample id: {sample_id}')
            mp_path = _resolve(meta['skeleton'], project_root)
            hr_path = hrnet_dir / f'{sample_id}.npy'
            if mp_path == hr_path:
                raise ValueError(f'Distinct source paths required: {sample_id}')
            mp, mp_record = _load_stable(mp_path)
            hr, hr_record = _load_stable(hr_path)
            a, b = convert_pair(mp, hr)
            outputs = {}
            for arm, array in [('mediapipe', a), ('hrnet', b)]:
                destination = output_root / arm / f'{sample_id}.npy'
                with destination.open('xb') as stream:
                    np.save(stream, array, allow_pickle=False)
                decoded = np.load(destination, allow_pickle=False)
                if decoded.dtype != np.float32 or decoded.shape != array.shape or not np.array_equal(decoded, array):
                    raise RuntimeError(f'Output verification failed: {destination}')
                outputs[arm] = {'path': str(destination), 'sha256': file_sha256(destination), 'array_sha256': array_sha256(decoded)}
            gt = {k: v for k, v in meta.items() if k in ('gloss_ids', 'gloss_text', 'sentence_ids_word', 'sentence_ids_char', 'sentence_text')}
            manifest['samples'][sample_id] = {
                'subset': str(meta['subset']).lower(), 'frames': int(a.shape[0]),
                'ground_truth': gt, 'sources': {'mediapipe': mp_record, 'hrnet': hr_record},
                'outputs': outputs, 'diagnostics': _diagnostics(mp, hr),
            }
            canonical[sample_id] = dict(meta, skeleton=str(output_root / 'mediapipe' / f'{sample_id}.npy'),
                                        length=int(a.shape[0]), has_skeleton=True)
            manifest['completed_samples'] = position
            if position % progress_interval == 0:
                _atomic_json(manifest_path, manifest)
                print(f'Converted {position}/{len(index)} Train/Dev pairs', flush=True)
        # A second pass detects changes to earlier sources while later pairs run.
        for sample in manifest['samples'].values():
            for record in [*sample['sources'].values(), *sample['outputs'].values()]:
                if file_sha256(record['path']) != record['sha256']:
                    raise RuntimeError(f'File changed during build: {record["path"]}')
        for record in [manifest['input_index'], *manifest['source_code'], *manifest['original_provenance']]:
            if file_sha256(record['path']) != record['sha256']:
                raise RuntimeError(f'Provenance changed during build: {record["path"]}')
        canonical_path = output_root / 'train_dev_index.json'
        with canonical_path.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(canonical, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        manifest['canonical_index'] = {'path': str(canonical_path), 'sha256': file_sha256(canonical_path)}
        manifest.update(status='completed', artifact_eligible=True, source_stability_verified=True,
                        completed_at_utc=datetime.now(timezone.utc).isoformat())
        _atomic_json(manifest_path, manifest)
        return manifest
    except BaseException as exc:
        manifest.update(status='failed', artifact_eligible=False, error=f'{type(exc).__name__}: {exc}')
        _atomic_json(manifest_path, manifest)
        raise
