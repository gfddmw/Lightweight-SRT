"""Matched random-initialized hand42 xy+0 source comparison (Train/Dev only)."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.common.keypoint_source_comparison import RECIPE, array_sha256
from scripts.train.run_cslt_sequence_experiment import now, sha256, verify_frozen
from scripts.train.run_cslt_task2_experiments import prediction_totals, stop_owned_child, write_json
from scripts.train.run_cslt_local_gloss_experiment import state_dict_sha256, validate_smoke_checkpoint

ARMS = ('mediapipe', 'hrnet')
VOCAB = ROOT / 'data/csl_daily/vocabularies/gloss_vocab.json'
PARAMETERS = 15231674


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def build_commands(output, cache_root, initial_checkpoint, *, epochs=60, smoke=False):
    if type(epochs) is not int or not 1 <= epochs <= 60:
        raise ValueError('epochs must be an integer in 1..60')
    output, cache_root = Path(output).resolve(), Path(cache_root).resolve()
    common = [sys.executable, '-u', str(ROOT / 'src/student_model/train_cslt.py'),
              '--global_index_path', str(cache_root / 'train_dev_index.json'),
              '--student_gloss_vocab_path', str(VOCAB), '--skeleton_layout', 'hand42',
              '--temporal_adapter', 'legacy', '--load_model_checkpoint', str(initial_checkpoint),
              '--seed', '42', '--optimizer', 'adamw', '--lr', '0.001',
              '--encoder_lr_scale', '1.0', '--weight_decay', '1e-4',
              '--batch_size', '2', '--accumulation_steps', '16',
              '--epochs', str(1 if smoke else epochs), '--fp16', '--amp_init_scale', '1024',
              '--num_workers', '2', '--torch_threads', '1', '--require_cuda',
              '--cuda_memory_fraction', '0.7', '--ctc_normalization', 'token',
              '--kd_weight', '0.0', '--hand_kd_weight', '0.0', '--ce_weight', '0.0',
              '--local_gloss_weight', '0.0', '--mwer_weight', '0.0', '--aux_ctc_weight', '0.0',
              '--spatial_augment_probability', '0.0', '--temporal_augment_probability', '1',
              '--temporal_length_min', '0.8', '--temporal_length_max', '1.2',
              '--temporal_infeasible_policy', 'error', '--eval_interval', '1',
              '--eval_batch_size', '8', '--eval_decoder', 'beam', '--eval_beam_width', '10',
              '--eval_beam_token_top_k', '12', '--eval_ctc_temperature', '1.0',
              '--eval_ctc_blank_bias', '0.0', '--lr_scheduler', 'plateau',
              '--lr_scheduler_factor', '0.5', '--lr_scheduler_patience', '3', '--min_lr', '1e-5',
              '--early_stopping_patience', '10', '--early_stopping_start_epoch', '20',
              '--save_dev_predictions']
    if smoke:
        common += ['--max_train_batches', '64']
    return {arm: common + ['--work_dir', str(output / arm),
                           '--skeleton_dir', str(cache_root / arm)] for arm in ARMS}


def source_paths():
    files = set((ROOT / 'src/common').rglob('*.py')) | set((ROOT / 'src/student_model').rglob('*.py'))
    files |= {Path(__file__).resolve(), ROOT / 'scripts/feature_extraction/prepare_keypoint_source_comparison.py',
              ROOT / 'scripts/train/run_cslt_sequence_experiment.py',
              ROOT / 'scripts/train/run_cslt_local_gloss_experiment.py',
              ROOT / 'scripts/train/run_cslt_task2_experiments.py'}
    return sorted(files)


def fresh_model():
    import torch
    from src.student_model.train_cslt import build_model, build_arg_parser, set_random_seed
    torch.set_num_threads(1)
    set_random_seed(42)
    model = build_model(build_arg_parser().parse_args(['--skeleton_layout', 'hand42', '--temporal_adapter', 'legacy']))
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise RuntimeError('Expected the retained 15,231,674-parameter student')
    return model


def ensure_initialization(path, *, create=False):
    """Only a byte-identical fresh CPU seed42 model can be used by either arm."""
    import torch
    path = Path(path).resolve()
    model = fresh_model()
    expected = state_dict_sha256(model.state_dict())
    metadata = {'kind': 'random_cpu_initialization', 'seed': 42, 'parameter_count': PARAMETERS,
                'model_state_sha256': expected, 'temporal_adapter': 'legacy', 'skeleton_layout': 'hand42'}
    if not path.exists():
        if not create:
            raise RuntimeError('Full training requires the existing smoke initialization')
        path.parent.mkdir(parents=True, exist_ok=False)
        with path.open('xb') as stream:
            torch.save(model.state_dict(), stream)
        write_json(path.with_suffix('.json'), metadata)
    stored = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(stored, dict) or set(stored) != set(model.state_dict()):
        raise RuntimeError('Initialization must be a raw fresh student state dictionary')
    if state_dict_sha256(stored) != expected or read(path.with_suffix('.json')) != metadata:
        raise RuntimeError('Initialization differs from fresh CPU seed42 model; pretrained weights are forbidden')
    model.load_state_dict(stored, strict=True)
    del model, stored
    return {**metadata, 'path': str(path), 'sha256': sha256(path),
            'metadata_sha256': sha256(path.with_suffix('.json'))}


def cache_inventory(cache_root):
    """Validate the converted payload itself, never traverse Test source payloads."""
    import numpy as np
    from src.common.skeleton_layouts import compute_bones, compute_motion
    cache_root = Path(cache_root).resolve()
    manifest_path = cache_root / 'manifest.json'
    manifest = read(manifest_path)
    if (manifest.get('status') != 'completed' or manifest.get('artifact_eligible') is not True
            or manifest.get('source_stability_verified') is not True or manifest.get('recipe') != RECIPE):
        raise RuntimeError('Completed stable xy+0 comparison cache required')
    canonical = manifest['canonical_index']
    if Path(canonical['path']).resolve() != cache_root / 'train_dev_index.json':
        raise RuntimeError('Canonical index path does not match the cache root')
    hashes = {str(manifest_path): sha256(manifest_path)}
    for record in [canonical, manifest['input_index'], *manifest['source_code'], *manifest['original_provenance']]:
        path = str(Path(record['path']).resolve())
        if sha256(path) != record['sha256']:
            raise RuntimeError('Cache provenance changed: ' + path)
        hashes[path] = record['sha256']
    index = read(canonical['path'])
    original = {sid: meta for sid, meta in read(manifest['input_index']['path']).items()
                if str(meta.get('subset', '')).lower() in ('train', 'dev')}
    if set(index) != set(original):
        raise RuntimeError('Canonical index does not match original Train/Dev sample IDs')
    if set(index) != set(manifest['samples']):
        raise RuntimeError('Canonical index/cache sample IDs differ')
    counts = {s: sum(m.get('subset') == s for m in index.values()) for s in ('train', 'dev')}
    if counts != {'train': 18401, 'dev': 1077} or manifest.get('subset_counts') != counts:
        raise RuntimeError('Expected exactly Train18401/Dev1077 with no Test')
    if len(index) != 19478 or manifest.get('completed_samples') != len(index):
        raise RuntimeError('Cache has incomplete or unexpected samples')
    inputs = {}
    for sid, meta in index.items():
        sample = manifest['samples'][sid]
        gt = {k: v for k, v in meta.items() if k in ('gloss_ids', 'gloss_text', 'sentence_ids_word', 'sentence_ids_char', 'sentence_text')}
        original_gt = {k: v for k, v in original[sid].items()
                       if k in ('gloss_ids', 'gloss_text', 'sentence_ids_word', 'sentence_ids_char', 'sentence_text')}
        if gt != original_gt or meta['subset'] != str(original[sid]['subset']).lower():
            raise RuntimeError('Canonical GT differs from original Train/Dev references: ' + sid)
        if sample['subset'] != meta['subset'] or sample['ground_truth'] != gt or meta['length'] != sample['frames']:
            raise RuntimeError('Canonical references/frames changed: ' + sid)
        if not isinstance(meta.get('gloss_ids'), list) or not meta['gloss_ids']:
            raise RuntimeError('Missing GT CTC labels: ' + sid)
        outputs = sample['outputs']
        if Path(meta['skeleton']).resolve() != cache_root / 'mediapipe' / (sid + '.npy'):
            raise RuntimeError('Canonical skeleton path changed: ' + sid)
        for arm in ARMS:
            record = outputs[arm]
            path = Path(record['path']).resolve()
            if path != cache_root / arm / (sid + '.npy') or sha256(path) != record['sha256']:
                raise RuntimeError('Converted input path/hash changed: ' + sid)
            value = np.load(path, allow_pickle=False)
            if (value.dtype != np.float32 or value.shape != (sample['frames'], 42, 9)
                    or sample['frames'] < 1 or not np.isfinite(value).all()
                    or np.any(value[..., (2, 5, 8)] != 0)
                    or np.any(value[..., :2] < 0) or np.any(value[..., :2] > 1)
                    or array_sha256(value) != record['array_sha256']
                    or not np.array_equal(value[..., 3:6], compute_bones(value[..., :3], 'hand42'))
                    or not np.array_equal(value[..., 6:9], compute_motion(value[..., :3]))):
                raise RuntimeError('Invalid converted xy+0 joint/bone/motion contract: ' + sid)
            hashes[str(path)] = record['sha256']
        inputs[sid] = {'subset': meta['subset'], 'reference_ids': meta['gloss_ids'],
                       'input_frames': sample['frames'], 'outputs': outputs}
    return manifest, hashes, inputs


def build_identity(cache_root, initialization):
    manifest, hashes, inputs = cache_inventory(cache_root)
    init = ensure_initialization(initialization, create=False)
    paths = [*source_paths(), VOCAB, Path(initialization), Path(initialization).with_suffix('.json')]
    hashes.update({str(p.resolve()): sha256(p) for p in paths})
    # Smoke/training length is execution scope; the common recipe is identical.
    recipe = build_commands(ROOT / '_ARM_OUTPUT_', cache_root, initialization)['mediapipe']
    recipe[recipe.index('--work_dir') + 1] = 'ARM'
    recipe[recipe.index('--skeleton_dir') + 1] = 'ARM'
    identity = {'initialization': init, 'hashes': hashes, 'conversion_recipe': RECIPE,
                'training_recipe': recipe, 'subset_counts': manifest['subset_counts'],
                'stress_samples': longest_train_samples(inputs)}
    return identity, hashes, inputs


def validate_preflight(record, identity):
    if record.get('status') != 'completed' or record.get('smoke') is not True or record.get('identity') != identity:
        raise RuntimeError('A completed smoke with identical sources, inputs, initialization and recipe is required')
    for arm in ARMS:
        run = record.get('runs', {}).get(arm, {})
        audit = run.get('update_audit') or {}
        stress = record.get('stress', {}).get(arm, {})
        if (run.get('status') != 'completed' or audit.get('verified') is not True
                or audit.get('minimum_optimizer_steps', 0) < 4 or stress.get('status') != 'passed'
                or stress.get('initialization_sha256') != identity['initialization']['sha256']
                or stress.get('initial_model_state_sha256') != identity['initialization']['model_state_sha256']
                or stress.get('sample_ids') != [r['sample_id'] for r in identity['stress_samples']]
                or stress.get('original_frames') != [r['frames'] for r in identity['stress_samples']]
                or stress.get('augmented_frames') != [round(r['frames']*1.2) for r in identity['stress_samples']]
                or stress.get('factor') != 1.2 or stress.get('amp_init_scale') != 1024
                or stress.get('accumulation_steps') != 16
                or stress.get('optimizer_updates') != 0
                or not math.isfinite(stress.get('loss', float('nan')))
                or not math.isfinite(stress.get('gradient_norm', float('nan')))
                or stress.get('peak_allocated_bytes', 0) <= 0):
            raise RuntimeError('Both arms require completed four-update smoke and long-sample stress proof')


def evaluation_config(cache_root, arm):
    return {'subset': 'dev', 'precision': 'fp32', 'decoder': 'beam', 'beam_width': 10,
            'token_top_k': 12, 'ctc_temperature': 1.0, 'ctc_blank_bias': 0.0, 'blank_id': 2004,
            'lm_weight': 0.0, 'word_bonus': 0.0, 'batch_size': 8, 'skeleton_layout': 'hand42',
            'holistic_parts': 'all', 'global_index_sha256': sha256(Path(cache_root) / 'train_dev_index.json'),
            'gloss_vocab_sha256': sha256(VOCAB), 'skeleton_dir': str((Path(cache_root) / arm).resolve()),
            'hand42_skeleton_dir': None}


def summarize(work, code, config, references, epochs, smoke, initialization):
    import torch
    work = Path(work)
    if code != 0:
        raise RuntimeError(f'Trainer exit code {code}: {work}')
    metadata = read(work / 'run_metadata.json')
    if metadata.get('evaluation_config') != config:
        raise RuntimeError('Evaluation protocol changed')
    required = {'method': 'ctc_only', 'seed': 42, 'deployment_student_parameters': PARAMETERS,
                'training_only_auxiliary_parameters': 0, 'ctc_normalization': 'token',
                'load_model_checkpoint': str(initialization), 'resume_checkpoint': None,
                'kd_weight': 0.0, 'hand_kd_weight': 0.0, 'fp16': True,
                'amp_init_scale': 1024.0, 'amp_start_scale': 1024.0,
                'batch_size': 2, 'accumulation_steps': 16, 'torch_threads': 1}
    if any(metadata.get(key) != value for key, value in required.items()):
        raise RuntimeError('Training metadata differs from matched pure GT random-initialized recipe')
    paths = sorted(work.glob('dev_metrics_epoch_*.json'), key=lambda p: int(p.stem.rsplit('_', 1)[1]))
    numbers = [int(p.stem.rsplit('_', 1)[1]) for p in paths]
    limit = 1 if smoke else epochs
    if not numbers or numbers != list(range(numbers[-1] + 1)) or not 1 <= numbers[-1] <= limit:
        raise RuntimeError('Missing contiguous initial and trained full Dev evaluations')
    if {int(p.stem.rsplit('_', 1)[1]) for p in work.glob('dev_predictions_epoch_*.json')} != set(numbers):
        raise RuntimeError('Prediction epoch coverage mismatch')
    results = []
    for epoch, path in zip(numbers, paths):
        record = read(path)
        prediction = work / f'dev_predictions_epoch_{epoch}.json'
        if (record.get('epoch') != epoch or record.get('evaluation_config') != config
                or record['ctc'].get('prediction_sha256') != sha256(prediction)):
            raise RuntimeError('Dev prediction/config identity differs from epoch metrics')
        rows = read(prediction)
        if not isinstance(rows, list):
            raise RuntimeError('Expected full saved Dev prediction rows')
        totals = prediction_totals(rows, references)
        if (not math.isfinite(record['ctc']['wer']) or abs(totals['wer'] - record['ctc']['wer']) > 1e-8
                or record['ctc']['num_sentences'] != 1077):
            raise RuntimeError('Recomputed complete Dev WER differs')
        for key in ('substitutions', 'deletions', 'insertions'):
            if record['ctc'].get(key) != totals[key]:
                raise RuntimeError('Recomputed complete Dev edit counts differ')
        results.append({'epoch': epoch, **totals})
    last = numbers[-1]
    log = (work / 'train.log').read_text(encoding='utf-8-sig')
    early = bool(re.search(rf'^Early stopping at epoch {last}\.$', log, flags=re.MULTILINE))
    finals = list(work.glob(f'epoch_{last}_loss_*.pt'))
    if (last != limit and not early) or len(finals) != 1:
        raise RuntimeError('Missing normal completion evidence or unique final checkpoint')
    best = read(work / 'best_dev_metrics.json')
    minimum = min(results, key=lambda x: x['wer'])
    if best['epoch'] != minimum['epoch'] or abs(best['wer'] - minimum['wer']) > 1e-8 or best['evaluation_config'] != config:
        raise RuntimeError('Best selection differs from all evaluated epochs including epoch0')
    selected = work / 'best_model_by_dev_wer.pt'
    state = torch.load(selected, map_location='cpu', weights_only=True)
    if (state.get('epoch') != minimum['epoch'] or state.get('evaluation_config') != config
            or not math.isfinite(float(state.get('dev_metrics', {}).get('wer', float('nan'))))
            or abs(state['dev_metrics']['wer'] - minimum['wer']) > 1e-8
            or any(not torch.isfinite(t).all() for t in state['model_state_dict'].values())):
        raise RuntimeError('Selected checkpoint does not match the selected finite Dev optimum')
    update_audit = None
    if smoke:
        update_audit = validate_smoke_checkpoint(finals[0], initialization, None)
        if update_audit['minimum_optimizer_steps'] < 4:
            raise RuntimeError('Smoke requires four actual optimizer updates without AMP skip')
    trained = min(results[1:], key=lambda x: x['wer'])
    trained_paths = list(work.glob(f'epoch_{trained["epoch"]}_loss_*.pt'))
    if len(trained_paths) != 1:
        raise RuntimeError('Missing unique best trained epoch checkpoint')
    trained_state = torch.load(trained_paths[0], map_location='cpu', weights_only=True)
    if (trained_state.get('epoch') != trained['epoch'] or trained_state.get('evaluation_config') != config
            or abs(trained_state.get('dev_metrics', {}).get('wer', float('inf')) - trained['wer']) > 1e-8
            or any(not torch.isfinite(t).all() for t in trained_state['model_state_dict'].values())):
        raise RuntimeError('Best trained checkpoint differs from finite trained Dev optimum')
    trained_destination = work / 'best_trained_model_by_dev_wer.pt'
    with trained_paths[0].open('rb') as source, trained_destination.open('xb') as destination:
        shutil.copyfileobj(source, destination)
    if sha256(trained_paths[0]) != sha256(trained_destination):
        raise RuntimeError('Best trained checkpoint copy hash mismatch')
    trained = {**trained, 'checkpoint': str(trained_destination), 'checkpoint_sha256': sha256(trained_destination)}
    return {'status': 'early_stopped' if early else 'completed', 'last_epoch': last,
            'best_epoch': minimum['epoch'], 'best_wer': minimum['wer'], 'best_trained': trained,
            'initial_wer': results[0]['wer'], 'epochs': results, 'update_audit': update_audit,
            'checkpoint': str(selected), 'checkpoint_sha256': sha256(selected), 'exit_code': code,
            'completed_at': now()}


def longest_train_samples(inputs):
    ids = sorted((sid for sid, m in inputs.items() if m['subset'] == 'train'),
                 key=lambda sid: (-inputs[sid]['input_frames'], sid))[:2]
    if len(ids) != 2:
        raise RuntimeError('Stress requires two Train samples')
    return [{'sample_id': sid, 'frames': inputs[sid]['input_frames']} for sid in ids]


def prepare_stress_streams(clips, device):
    """Use the trainer's two-person hand input convention [B,C,T,21,2]."""
    import torch
    maximum = max(c['input_length'] for c in clips)
    streams = {}
    for name in ('joints', 'bones', 'motion'):
        padded = torch.stack([torch.nn.functional.pad(c[name], (0, 0, 0, maximum-c['input_length']))
                              for c in clips]).unsqueeze(-1)
        streams[name] = torch.cat([padded[..., :21, :], padded[..., 21:, :]], dim=-1).to(device)
    return streams


def stress_long_samples(cache_root, inputs, initialization):
    """Disposable no-step AMP backward on the same two longest Train clips per arm."""
    import numpy as np
    import torch
    from src.common.transforms.cslt_augment import SkeletonTemporalAugment
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for long-sample stress')
    torch.cuda.set_per_process_memory_fraction(.7)
    device = torch.device('cuda')
    longest = [record['sample_id'] for record in longest_train_samples(inputs)]
    results = {}
    for arm in ARMS:
        model = fresh_model()
        model.load_state_dict(torch.load(initialization, map_location='cpu', weights_only=True))
        initial_hash = state_dict_sha256(model.state_dict())
        model.to(device).train()
        augment = SkeletonTemporalAugment(1.0, 1.2, 1.2)
        clips = []
        for sid in longest:
            array = np.load(Path(cache_root) / arm / (sid + '.npy'), allow_pickle=False)
            sample = {name: torch.from_numpy(array[..., i:i+3].transpose(2, 0, 1).copy())
                      for name, i in [('joints', 0), ('bones', 3), ('motion', 6)]}
            sample['gloss_ids'] = torch.tensor(inputs[sid]['reference_ids'], dtype=torch.long)
            clips.append(augment(sample))
        lengths = [clip['input_length'] for clip in clips]
        streams = prepare_stress_streams(clips, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024)
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast('cuda', dtype=torch.float16):
            output = model(**streams)['ctc_logits']
        with torch.autocast('cuda', enabled=False):
            logits = output.float().log_softmax(-1).transpose(0, 1)
            labels = torch.cat([c['gloss_ids'] for c in clips]).to(device)
            target_lengths = torch.tensor([len(c['gloss_ids']) for c in clips], dtype=torch.long)
            output_lengths = torch.tensor([(n+3)//4 for n in lengths], dtype=torch.long)
            loss = torch.nn.functional.ctc_loss(logits, labels, output_lengths, target_lengths,
                                                blank=2004, reduction='sum', zero_infinity=False) / target_lengths.sum()
        if not torch.isfinite(loss):
            raise RuntimeError('Long-sample stress produced nonfinite CTC')
        # Match the trainer's microbatch objective before its accumulated step.
        backward_loss = loss / 16
        scaler.scale(backward_loss).backward()
        scaler.unscale_(optimizer)
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or any(not torch.isfinite(g).all() for g in grads):
            raise RuntimeError('Long-sample stress produced nonfinite gradients')
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True))
        # BatchNorm buffers evolve; no parameter is updated during this disposable probe.
        parameter_hash = state_dict_sha256(dict(model.named_parameters()))
        initial = torch.load(initialization, map_location='cpu', weights_only=True)
        original_parameters = {k: initial[k] for k, _ in model.named_parameters()}
        if parameter_hash != state_dict_sha256(original_parameters) or optimizer.state:
            raise RuntimeError('Stress probe must never update the student parameters')
        torch.cuda.synchronize()
        results[arm] = {'status': 'passed', 'sample_ids': longest, 'original_frames': [inputs[s]['input_frames'] for s in longest],
                        'augmented_frames': lengths, 'factor': 1.2, 'loss': float(loss.detach()),
                        'accumulation_steps': 16, 'scaled_backward_loss': float(backward_loss.detach()),
                        'gradient_norm': norm, 'amp_init_scale': 1024, 'optimizer_updates': 0,
                        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                        'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                        'initial_model_state_sha256': initial_hash, 'initialization_sha256': sha256(initialization)}
        del model, optimizer, scaler, output, logits, labels, loss, backward_loss, grads, streams, clips, initial
        gc.collect()
        torch.cuda.empty_cache()
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--cache-root', required=True, type=Path)
    parser.add_argument('--initialization', type=Path,
                        default=ROOT / 'output/keypoint-source-initialization-20261116/student_seed42.pt')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--preflight', type=Path)
    parser.add_argument('--print-only', action='store_true')
    args = parser.parse_args(argv)
    output, cache = args.output_root.resolve(), args.cache_root.resolve()
    initialization = args.initialization.resolve()
    commands = build_commands(output, cache, initialization, epochs=args.epochs, smoke=args.smoke)
    if args.print_only:
        print(json.dumps(commands, indent=2))
        return 0
    if output.exists():
        raise FileExistsError('Preserve previous results; choose a fresh output directory: ' + str(output))
    if not args.smoke and not args.preflight:
        parser.error('Full training requires --preflight from completed matching smoke')
    ensure_initialization(initialization, create=args.smoke)
    identity, hashes, inputs = build_identity(cache, initialization)
    preflight = None
    if not args.smoke:
        path = args.preflight.resolve()
        preflight = read(path / 'manifest.json' if path.is_dir() else path)
        validate_preflight(preflight, identity)
    output.mkdir(parents=True, exist_ok=False)
    state = {'status': 'preparing', 'smoke': args.smoke, 'identity': identity, 'runner_pid': os.getpid(),
             'started_at': now(), 'runs': {arm: {'status': 'pending', 'command': commands[arm]} for arm in ARMS},
             'scope': 'Train18401/Dev1077 only; new 2D xy+0 baseline; single seed42; smoke is not a quality claim',
             'limitations': RECIPE, 'max_epochs': args.epochs, 'run_order': list(ARMS)}
    manifest = output / 'manifest.json'
    write_json(manifest, state)
    child, active = None, None
    try:
        verify_frozen(hashes)
        configs = {arm: evaluation_config(cache, arm) for arm in ARMS}
        write_json(output / 'provenance.json', {'identity': identity, 'frozen_hashes': hashes,
                   'inputs': inputs, 'commands': commands, 'evaluation_configs': configs})
        for source in source_paths():
            destination = output / 'source' / source.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            if sha256(destination) != hashes[str(source.resolve())]:
                raise RuntimeError('Source snapshot changed during copy')
        state['stress'] = stress_long_samples(cache, inputs, initialization) if args.smoke else preflight['stress']
        verify_frozen(hashes)
        write_json(output / 'long_sample_stress.json', state['stress'])
        write_json(manifest, state)
        references = {sid: m['reference_ids'] for sid, m in inputs.items() if m['subset'] == 'dev'}
        for active in ARMS:
            verify_frozen(hashes)
            work = output / active
            work.mkdir()
            write_json(work / 'launch.json', {'command': commands[active], 'working_directory': str(ROOT),
                       'started_at': now(), 'initialization_sha256': identity['initialization']['sha256']})
            with (work / 'launcher.stdout.log').open('x', encoding='utf-8') as stdout, \
                    (work / 'launcher.stderr.log').open('x', encoding='utf-8') as stderr:
                child = subprocess.Popen(commands[active], cwd=ROOT, stdin=subprocess.DEVNULL,
                                         stdout=stdout, stderr=stderr,
                                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                state.update(status='running', active_run=active)
                state['runs'][active].update(status='running', process_id=child.pid, started_at=now())
                write_json(manifest, state)
                print(f'{now()} Started {active}: PID={child.pid}', flush=True)
                code = child.wait()
                child = None
            verify_frozen(hashes)
            summary = summarize(work, code, configs[active], references, args.epochs, args.smoke, initialization)
            write_json(work / 'training_summary.json', summary)
            state['runs'][active].update(summary)
            write_json(manifest, state)
        state.update(status='completed', active_run=None, completed_at=now())
        write_json(output / 'comparison.json', {'mediapipe': state['runs']['mediapipe'], 'hrnet': state['runs']['hrnet'],
                   'hrnet_minus_mediapipe_pp': state['runs']['hrnet']['best_wer']-state['runs']['mediapipe']['best_wer'],
                   'note': 'Current source pipelines including historical interpolation; equal T lacks PTS proof; no old 3D baseline comparison or Test claim'})
        write_json(manifest, state)
        return 0
    except BaseException as error:
        stop_owned_child(child)
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=repr(error), stopped_at=now())
        if active:
            state['runs'][active]['status'] = state['status']
        write_json(manifest, state)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
