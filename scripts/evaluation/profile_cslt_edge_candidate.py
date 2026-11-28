#!/usr/bin/env python
"""Reproduce retained Dev baselines and input controls in an immutable cost ledger.

No training, Test selection, export, or phone performance inference is performed.
Run from any directory; paths are resolved against the repository root.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

INDEX = ROOT / 'data/csl_daily/vocabularies/global_index.json'
VOCAB = INDEX.with_name('gloss_vocab.json')
ASSETS = ROOT / 'android/app/src/main/assets'
ARCHIVE = ROOT / 'weights/experiment_archive_20260907/checkpoints'
BASELINES = {
    'hand42': {
        'checkpoint': ARCHIVE / 'KD_accuracy_recovery_20260730/distilled_native_kd_l3/best_model_by_calibrated_dev_wer.pt',
        'blank_bias': -0.12, 'expected_wer': 38.627187079407804,
        'expected_source': 'output/cslt_dev_selection_verification_20261013.json',
        'points': 42, 'skeleton_dir': None,
    },
    'holistic77': {
        'checkpoint': ARCHIVE / 'holistic77_d3_residual_phase1_seed42_20260802/best_model_by_dev_wer.pt',
        'blank_bias': -0.16, 'expected_wer': 38.70059953505445,
        'expected_source': 'android/app/src/main/assets/csl_daily_holistic77_residual020_v1.ptl.manifest.json',
        'points': 77, 'skeleton_dir': ROOT / 'processed/csl_daily/skeletons77',
        'deployment': ASSETS / 'csl_daily_holistic77_residual020_v1.ptl',
    },
}
BASELINES['holistic77_overlay_control'] = {
    **BASELINES['holistic77'], 'layout': 'holistic77', 'batch_size': 4,
    'hand42_skeleton_dir': ROOT / 'processed/csl_daily/skeletons',
    'protocol_evidence': ROOT / 'weights/experiment_archive_20260907/evidence/holistic77_d3_residual_phase1_seed42_20260802/run_metadata.json',
}


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def create_run_directory(path):
    Path(path).mkdir(parents=True, exist_ok=False)


def file_record(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': hash_file(path), 'bytes': path.stat().st_size}


def model_asset_inventory(root):
    """Count the declared source-set assets recursively, independent of file placement."""
    extensions = {'.ptl', '.task', '.onnx', '.tflite', '.pt', '.pth', '.bin', '.pte', '.safetensors'}
    return [file_record(p) for p in sorted(Path(root).rglob('*'))
            if p.is_file() and p.suffix.lower() in extensions]


def input_inventory(index, root=ROOT, skeleton_dir=None, hand42_skeleton_dir=None):
    result = {}
    for sample_id, metadata in index.items():
        if metadata.get('subset') != 'dev':
            continue
        path = (Path(skeleton_dir) / f'{sample_id}.npy' if skeleton_dir
                else Path(root) / metadata['skeleton'])
        result[sample_id] = {**file_record(path), 'reference_ids': metadata['gloss_ids']}
        if hand42_skeleton_dir:
            result[sample_id]['hand42_overlay'] = file_record(Path(hand42_skeleton_dir) / f'{sample_id}.npy')
    return result


def verify_predictions(rows, references):
    """Require exact coverage and recompute every edit count from token sequences."""
    from src.student_model.evaluation.error_analysis import sentence_errors
    ids = [r['sample_id'] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(references):
        raise ValueError('prediction coverage differs from full Dev')
    counts = dict(substitutions=0, deletions=0, insertions=0)
    total = 0
    for row in rows:
        ref = references[row['sample_id']]
        if row['reference_ids'] != ref:
            raise ValueError(f"prediction reference mismatch: {row['sample_id']}")
        recalculated = sentence_errors(row['sample_id'], ref, row['hypothesis_ids'], {})
        for key in (*counts, 'errors', 'reference_length', 'hypothesis_length'):
            if row[key] != recalculated[key]:
                raise ValueError(f"prediction counts mismatch: {row['sample_id']}/{key}")
        for key in counts:
            counts[key] += recalculated[key]
        total += len(ref)
    if not total:
        raise ValueError('empty reference corpus')
    return {**counts, 'reference_tokens': total, 'num_sentences': len(rows),
            'wer': 100 * sum(counts.values()) / total, 'complete': True,
            'subset': 'dev', 'precision': 'fp32'}


def verify_deployment(asset, manifest_path, checkpoint_sha256, points):
    manifest = read_json(manifest_path)
    if manifest['source_checkpoint_sha256'] != checkpoint_sha256:
        raise ValueError('deployment source checkpoint mismatch')
    if manifest['input_shape'] != [1, 3, 'T', points, 1]:
        raise ValueError('deployment input layout mismatch')
    actual = file_record(asset)
    if actual['sha256'] != manifest['output_sha256']:
        raise ValueError('deployment digest mismatch')
    if actual['bytes'] != manifest['output_size_bytes']:
        raise ValueError('deployment byte count mismatch')
    return {**actual, 'manifest': file_record(manifest_path),
            'source_checkpoint_sha256': checkpoint_sha256,
            'parity_status': 'not_measured', 'manifest_claim': manifest}


def source_inventory():
    files = set((ROOT / 'src/common').rglob('*.py'))
    files.update((ROOT / 'src/student_model').rglob('*.py'))
    files.update([Path(__file__), ROOT / 'scripts/evaluation/android_run_contract.py',
                  ROOT / 'scripts/evaluation/summarize_camera_live_ab.py'])
    return {p.relative_to(ROOT).as_posix(): hash_file(p) for p in sorted(files)}


def historical_camera_reference(trace, contract_path=None):
    """Historical summaries never enter the candidate's current device fields."""
    from scripts.evaluation.summarize_camera_live_ab import summarize_trace
    result = {'evidence_use': 'historical_reference_only', 'trace': file_record(trace),
              'summary': summarize_trace(Path(trace)), 'contract': None}
    if contract_path:
        from scripts.evaluation.android_run_contract import run_id, validate_run_contract
        contract = read_json(contract_path)
        validate_run_contract(contract)
        result['contract'] = {'run_id': run_id(contract), **file_record(contract_path)}
    return result


def git_value(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True,
                                   encoding='utf-8').strip()


def evaluate_baseline(name, output, device, workers, threads):
    import torch
    from torch.utils.data import DataLoader
    from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
    from src.student_model import train_cslt as trainer
    from src.student_model.evaluate_cslt import evaluate_model, set_holistic77_residual_scale
    from src.student_model.evaluation.edge_candidate import assess_candidate

    spec = BASELINES[name]
    layout = spec.get('layout', name)
    batch_size = spec.get('batch_size', 8)
    overlay = spec.get('hand42_skeleton_dir')
    destination = output / name
    destination.mkdir()
    checkpoint = file_record(spec['checkpoint'])
    source = source_inventory()
    index_record, vocab_record = file_record(INDEX), file_record(VOCAB)
    index = read_json(INDEX)
    refs = {k: v['gloss_ids'] for k, v in index.items() if v.get('subset') == 'dev'}
    if len(refs) != 1077 or sum(map(len, refs.values())) != 8173:
        raise ValueError('expected canonical Dev: 1077 sentences and 8173 gloss tokens')
    inputs = input_inventory(index, skeleton_dir=spec['skeleton_dir'], hand42_skeleton_dir=overlay)
    write_json(destination / 'inputs.json', inputs)
    config = dict(subset='dev', precision='fp32', decoder='beam', beam_width=10,
                  token_top_k=12, ctc_temperature=1.9, ctc_blank_bias=spec['blank_bias'],
                  blank_id=2004, token_min_id=4, token_max_id=2003, lm_weight=0.0,
                  word_bonus=0.0, batch_size=batch_size, skeleton_layout=layout,
                  holistic_parts='all', residual_scale=0.2 if layout == 'holistic77' else None,
                  temporal_adapter='legacy', shuffle=False, seed=42,
                  overlay=str(overlay) if overlay else None, augmentation=None, torch_threads=threads)
    identity = dict(candidate_id=name, checkpoint_sha256=checkpoint['sha256'],
                    source_sha256=source, index_sha256=index_record['sha256'],
                    vocab_sha256=vocab_record['sha256'], input_sha256=digest_json(inputs),
                    evaluation_config=config, protocol_id=digest_json(config))
    record = {'schema_version': 1, 'identity': identity, 'checkpoint': checkpoint,
              'state': 'running', 'accuracy': dict(desktop_dev=None, deployed_dev=None,
                                                  android_video_dev=None, streaming_wer=None),
              'device': None,
              'model': dict(parameters=None, deployment_bytes=None, model_assets_bytes=None),
              'runtime': dict(python=platform.python_version(), torch=torch.__version__,
                              cuda=torch.version.cuda, device=str(device),
                              device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor(),
                              num_workers=workers, git_commit=git_value('rev-parse', 'HEAD'),
                              git_branch=git_value('branch', '--show-current'),
                              worktree_status=git_value('status', '--porcelain', '--untracked-files=no')),
              'pending_costs': dict(apk_bytes=None, native_libraries_bytes=None,
                                    installed_bytes_after_first_copy=None),
              'scope': 'CSL-Daily gloss recognition; does not certify Chinese translation quality'}
    if 'protocol_evidence' in spec:
        record['historical_protocol_evidence'] = file_record(spec['protocol_evidence'])
        record['input_scope'] = 'training control: hand42 streams replace nodes 9:51; not raw phone input'
    else:
        record['input_scope'] = 'original precomputed skeleton streams; no hand42 overlay'
    write_json(destination / 'candidate.json', record)
    try:
        trainer.set_random_seed(42)
        args = trainer.build_arg_parser().parse_args(['--skeleton_layout', layout])
        model = trainer.build_model(args)
        trainer.load_model_checkpoint(model, spec['checkpoint'])
        if layout == 'holistic77':
            if set_holistic77_residual_scale(model, 0.2) != 3:
                raise ValueError('expected three holistic77 streams')
        record['model'].update(parameters=sum(p.numel() for p in model.parameters()),
                               parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
                               buffers_bytes=sum(p.numel() * p.element_size() for p in model.buffers()),
                               parameter_breakdown={key: sum(p.numel() for p in module.parameters())
                                                    for key, module in model.named_children()})
        if 'deployment' in spec:
            artifact = spec['deployment']
            deployment = verify_deployment(artifact, str(artifact) + '.manifest.json',
                                           checkpoint['sha256'], spec['points'])
            manifest = deployment['manifest_claim']
            decoder = manifest['decoder']
            expected_decoder = dict(type='ctc_prefix_beam', blank_id=2004, token_min_id=4,
                                    token_max_id=2003, temperature=1.9, blank_bias=spec['blank_bias'],
                                    beam_width=10, token_top_k=12)
            if decoder != expected_decoder or manifest['residual_scale'] != 0.2:
                raise ValueError('deployment decoding/residual protocol mismatch')
            record['deployment'] = deployment
            model_assets = model_asset_inventory(ASSETS)
            record['model']['deployment_bytes'] = deployment['bytes']
            record['model']['model_assets_bytes'] = sum(item['bytes'] for item in model_assets)
            record['model']['asset_inventory'] = model_assets
            record['model']['asset_scope'] = {
                'source_set': 'android/app/src/main/assets',
                'frontend': 'three_tasks',
                'variant_overlays': 'not included; holisticCanary needs a separate inventory',
                'apk_or_installed_size': False,
            }
        dataset = CSLTDataset(global_index_path=str(INDEX), subset='dev',
                              skeleton_dir=spec['skeleton_dir'], expected_num_points=spec['points'],
                              hand42_skeleton_dir=overlay,
                              load_teacher=False, load_teacher_features=False, load_teacher_logits=False)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
                            collate_fn=cslt_collate_fn, pin_memory=device.type == 'cuda')
        vocabulary = {v: k for k, v in read_json(VOCAB)['vocab'].items()}
        allowed = {i for i in vocabulary if 4 <= i <= 2003}
        if len(allowed) != 2000:
            raise ValueError('unexpected gloss vocabulary')
        rows = []
        start = time.perf_counter()
        metrics = evaluate_model(model.to(device).eval(), loader, device, vocabulary,
                                 fp16=False, decoder='beam', skeleton_layout=layout,
                                 ctc_temperature=1.9, ctc_blank_bias=spec['blank_bias'],
                                 decoder_options=dict(beam_width=10, token_top_k=12,
                                                      allowed_token_ids=allowed, language_model=None,
                                                      lm_weight=0.0, word_bonus=0.0),
                                 prediction_records=rows, description=f'{name} full Dev FP32')
        record['runtime']['evaluation_wall_seconds'] = time.perf_counter() - start
        accuracy = verify_predictions(rows, refs)
        if not math.isclose(accuracy['wer'], metrics['wer'], abs_tol=1e-8):
            raise ValueError('aggregate evaluator WER and independent edits disagree')
        write_json(destination / 'predictions.json', rows)
        if (source_inventory() != source or hash_file(INDEX) != index_record['sha256']
                or hash_file(VOCAB) != vocab_record['sha256']
                or hash_file(spec['checkpoint']) != checkpoint['sha256']
                or input_inventory(index, skeleton_dir=spec['skeleton_dir'], hand42_skeleton_dir=overlay) != inputs):
            raise ValueError('source, checkpoint, index, vocabulary or inputs changed during evaluation')
        if 'deployment' in record:
            if model_asset_inventory(ASSETS) != record['model']['asset_inventory']:
                raise ValueError('deployment assets changed during evaluation')
            manifest_file = record['deployment']['manifest']
            if file_record(manifest_file['path']) != manifest_file:
                raise ValueError('deployment manifest changed during evaluation')
        record['accuracy']['desktop_dev'] = accuracy
        record['provenance_rechecked'] = True
        record['prediction_artifact'] = file_record(destination / 'predictions.json')
        delta = accuracy['wer'] - spec['expected_wer']
        record['baseline_reproduction'] = dict(expected_wer=spec['expected_wer'],
            expected_source=spec['expected_source'], delta_pp=delta,
            comparison_scope='historical metric; raw77 and historical hand42 overlay are different input protocols'
                             if layout == 'holistic77' else 'retained hand42 FP32 protocol',
            status='match' if abs(delta) < 1e-6 else 'mismatch', tolerance_pp=1e-6)
        record['assessment'] = {stage: assess_candidate(record, stage) for stage in ('A', 'B')}
        record['state'] = 'completed'
        write_json(destination / 'candidate.json', record)
        print(json.dumps({'candidate': name, 'wer': accuracy['wer'],
                          'baseline': record['baseline_reproduction'],
                          'stage_A': record['assessment']['A']['status']}), flush=True)
        del model, dataset, loader
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        return record
    except (Exception, KeyboardInterrupt) as error:
        record['state'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'error'
        record['error'] = f'{type(error).__name__}: {error}'
        write_json(destination / 'candidate.json', record)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--baseline', choices=['all', *BASELINES], default='all')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--torch-threads', type=int, default=1)
    parser.add_argument('--historical-camera-trace', type=Path)
    parser.add_argument('--historical-camera-contract', type=Path)
    args = parser.parse_args(argv)
    if args.num_workers < 0 or args.torch_threads < 1:
        parser.error('num-workers must be nonnegative and torch-threads positive')
    if args.historical_camera_contract and not args.historical_camera_trace:
        parser.error('historical-camera-contract requires historical-camera-trace')
    import torch
    torch.set_num_threads(args.torch_threads)
    device = torch.device(args.device)
    output = (ROOT / args.output_dir).resolve()
    create_run_directory(output)
    ledger = dict(schema_version=1, state='running',
                  started_at=datetime.now(timezone.utc).isoformat(), candidates={},
                  historical_references=[], notes=[
                      'Historical phone timings cannot populate current device measurements.',
                      'Desktop full-Dev wall time is not mobile latency.',
                      'hand42 and holistic77 use their own frozen decoder and input protocols.',
                      'holistic77_overlay_control reproduces training inputs, not raw phone inputs.',
                      'Null measurements mean missing evidence, never zero cost.'])
    write_json(output / 'ledger.json', ledger)
    try:
        if args.historical_camera_trace:
            ledger['historical_references'].append(historical_camera_reference(
                ROOT / args.historical_camera_trace,
                ROOT / args.historical_camera_contract if args.historical_camera_contract else None))
        names = BASELINES if args.baseline == 'all' else [args.baseline]
        for name in names:
            record = evaluate_baseline(name, output, device, args.num_workers, args.torch_threads)
            ledger['candidates'][name] = record
            write_json(output / 'ledger.json', ledger)
        ledger['state'] = 'completed'
        ledger['completed_at'] = datetime.now(timezone.utc).isoformat()
        ledger['baseline_reproduction_status'] = ('match' if all(
            r['baseline_reproduction']['status'] == 'match' for r in ledger['candidates'].values()) else 'mismatch')
        write_json(output / 'ledger.json', ledger)
        return 0 if ledger['baseline_reproduction_status'] == 'match' else 2
    except (Exception, KeyboardInterrupt) as error:
        ledger.update(state='interrupted' if isinstance(error, KeyboardInterrupt) else 'error',
                      error=f'{type(error).__name__}: {error}')
        write_json(output / 'ledger.json', ledger)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
