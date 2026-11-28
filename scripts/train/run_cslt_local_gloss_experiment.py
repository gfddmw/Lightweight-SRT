"""Verified control/local-gloss training commands; complete runs require a smoke run."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.train.run_cslt_sequence_experiment import (
    build_commands as sequence_commands, now, sha256, verify_frozen,
)
from scripts.train.run_cslt_task2_experiments import prediction_totals, stop_owned_child, write_json

CHECKPOINT = ROOT / 'work_dir/CSL/sequence_kd_20261111/R1/best_model_by_dev_wer.pt'
CHECKPOINT_HASH = 'dafaaffae0c4d93638c48a793a1bcebbbe34c09ea2ee4a5b8bcd7e5f262b704e'
BASELINE_WER = 38.33353725682124
CACHE = ROOT / 'processed/csl_daily/mska_sequence_train_20261111/sequence_cache.json'
INDEX = ROOT / 'data/csl_daily/vocabularies/global_index.json'
VOCAB = INDEX.with_name('gloss_vocab.json')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def build_commands(output, *, epochs=10, local_weight=.05, smoke=False):
    if not math.isfinite(local_weight) or local_weight <= 0 or type(epochs) is not int or not 1 <= epochs <= 10:
        raise ValueError('local weight must be finite positive; epochs must be 1..10')
    base = sequence_commands(output, CACHE, .1, False, 1 if smoke else epochs, batch_size=2)['R1']
    for flag, value in (('--load_model_checkpoint', CHECKPOINT), ('--expected_initial_dev_wer', BASELINE_WER)):
        base[base.index(flag)+1] = str(value)
    base += ['--local_gloss_min_confidence', '0.3', '--local_gloss_min_frames', '1']
    if smoke:
        base += ['--max_train_batches', '32']
    result = {}
    for variant, weight in (('control', 0.), ('local', local_weight)):
        command = list(base)
        command[command.index('--work_dir')+1] = str(Path(output).resolve() / variant)
        result[variant] = command + ['--local_gloss_weight', str(weight)]
    return result


def source_paths():
    sources = set((ROOT / 'src/common').rglob('*.py')) | set((ROOT / 'src/student_model').rglob('*.py'))
    sources |= {Path(__file__).resolve(), ROOT / 'scripts/train/run_cslt_sequence_experiment.py',
                ROOT / 'scripts/train/run_cslt_task2_experiments.py'}
    return sorted(sources)


def build_identity(*, local_weight):
    from src.common.sequence_kd_cache import load_sequence_kd_cache
    from src.common.teacher_cache import validate_mska_global_index
    if sha256(CHECKPOINT) != CHECKPOINT_HASH:
        raise RuntimeError('Initial student checkpoint changed')
    cache = load_sequence_kd_cache(CACHE, INDEX, VOCAB, require_complete=True)
    index = read(INDEX)
    validate_mska_global_index(index)
    hashes = {str(path): sha256(path) for path in [*source_paths(), CHECKPOINT, CACHE, INDEX, VOCAB]}
    inputs, input_hashes, input_digest = input_inventory(index)
    hashes.update(input_hashes)
    return {'initial_checkpoint_sha256': CHECKPOINT_HASH, 'cache_sha256': hashes[str(CACHE)],
            'index_sha256': hashes[str(INDEX)], 'vocab_sha256': hashes[str(VOCAB)],
            'sources': {str(p): hashes[str(p)] for p in source_paths()},
            'recipe': {'kd_weight': .1, 'local_weight': local_weight, 'min_confidence': .3,
                       'min_frames': 1, 'batch_size': 2, 'accumulation_steps': 16,
                       'ctc_normalization': 'token', 'seed': 42},
            'input_sha256': input_digest,
            'cache_identity': cache['identity']}, hashes, inputs


def input_inventory(index):
    import numpy as np
    inputs, hashes = {}, {}
    for sample_id, metadata in index.items():
        if metadata['subset'] not in ('train', 'dev'):
            continue
        path = (ROOT / metadata['skeleton']).resolve()
        array = np.load(path, mmap_mode='r', allow_pickle=False)
        if array.ndim != 3 or array.shape[1:] != (42, 9):
            raise RuntimeError('Unexpected hand42 input: '+sample_id)
        hashes[str(path)] = sha256(path)
        inputs[sample_id] = {'subset': metadata['subset'], 'reference_ids': metadata['gloss_ids'],
                             'input_frames': len(array), 'path': str(path), 'sha256': hashes[str(path)]}
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True, ensure_ascii=False,
                            separators=(',', ':')).encode('utf-8')).hexdigest()
    return inputs, hashes, digest


def state_dict_sha256(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode('utf-8'))
        digest.update(str((value.dtype, tuple(value.shape))).encode('ascii'))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def validate_smoke_checkpoint(final_path, initial_path, initial_local_hash):
    import torch
    final = torch.load(final_path, map_location='cpu', weights_only=True)
    initial = torch.load(initial_path, map_location='cpu', weights_only=True)
    if final.get('amp_overflow_total', 0) != 0:
        raise RuntimeError('Smoke updates encountered AMP overflow; no valid update proof')
    for name in ('model_state_dict', 'loss_state_dict'):
        if name not in final or any(not torch.isfinite(value).all() for value in final[name].values()):
            raise RuntimeError('Smoke parameters must be finite')
    model_before = initial.get('model_state_dict', initial)
    if set(model_before) != set(final['model_state_dict']):
        raise RuntimeError('Smoke model structure changed')
    if state_dict_sha256(model_before) == state_dict_sha256(final['model_state_dict']):
        raise RuntimeError('Smoke student parameters did not change')
    states = final.get('optimizer_state_dict', {}).get('state', {})
    steps = []
    for state in states.values():
        for value in state.values():
            if torch.is_tensor(value) and not torch.isfinite(value).all():
                raise RuntimeError('Smoke optimizer state must be finite')
        step = state.get('step', 0)
        steps.append(float(step))
    if not steps or min(steps) < 2:
        raise RuntimeError('Smoke must establish at least two actual optimizer updates')
    if initial_local_hash is not None:
        head = {k.removeprefix('local_gloss.'): v for k, v in final['loss_state_dict'].items()
                if k.startswith('local_gloss.')}
        if not head or state_dict_sha256(head) == initial_local_hash:
            raise RuntimeError('Smoke local head did not change')
    return {'verified': True, 'minimum_optimizer_steps': min(steps),
            'final_checkpoint_sha256': sha256(final_path), 'changed_local_head': initial_local_hash is not None}


def validate_preflight(record, identity, variants):
    if record.get('status') != 'completed' or record.get('smoke') is not True or record.get('identity') != identity:
        raise RuntimeError('A completed smoke with identical sources, initialization and recipe is required')
    if any(record.get('runs', {}).get(k, {}).get('status') != 'completed' for k in variants):
        raise RuntimeError('Smoke did not complete the requested variants')


def summarize(work, code, config, references, epochs, smoke):
    work = Path(work)
    if code != 0:
        raise RuntimeError(f'Trainer exit code {code}: {work}')
    meta = read(work / 'run_metadata.json')
    if meta['evaluation_config'] != config:
        raise RuntimeError('Evaluation protocol changed')
    paths = sorted(work.glob('dev_metrics_epoch_*.json'), key=lambda p: int(p.stem.rsplit('_', 1)[1]))
    numbers = [int(p.stem.rsplit('_', 1)[1]) for p in paths]
    if not numbers or numbers != list(range(numbers[-1]+1)) or numbers[-1] < 1:
        raise RuntimeError('Missing initial or completed epoch evaluations')
    result = []
    for epoch, path in zip(numbers, paths):
        record = read(path)
        prediction_path = work / f'dev_predictions_epoch_{epoch}.json'
        rows = read(prediction_path)
        if (not isinstance(rows, list) or record['evaluation_config'] != config
                or record['ctc'].get('prediction_sha256') != sha256(prediction_path)):
            raise RuntimeError('Prediction identity differs from epoch metrics')
        counts = prediction_totals(rows, references)
        if abs(counts['wer']-record['ctc']['wer']) > 1e-8:
            raise RuntimeError('Recomputed Dev WER differs')
        if epoch == 0 and abs(counts['wer']-BASELINE_WER) > 1e-8:
            raise RuntimeError('Initial full Dev reproduction failed')
        result.append({'epoch': epoch, **counts})
    last = numbers[-1]
    log = (work / 'train.log').read_text(encoding='utf-8-sig')
    early = f'Early stopping at epoch {last}.' in log
    if (last != (1 if smoke else epochs) and not early) or not any(work.glob(f'epoch_{last}_loss_*.pt')):
        raise RuntimeError('No normal completion evidence')
    best = read(work / 'best_dev_metrics.json')
    minimum = min(result, key=lambda x: x['wer'])
    if best['epoch'] != minimum['epoch'] or abs(best['wer']-minimum['wer']) > 1e-8:
        raise RuntimeError('Best checkpoint selection differs from evaluated epochs')
    checkpoint = work / 'best_model_by_dev_wer.pt'
    if not checkpoint.stat().st_size:
        raise RuntimeError('Empty selected checkpoint')
    if smoke and (meta.get('local_gloss_training_config') or {}).get('weight', 0) > 0:
        # Local smoke must demonstrate actual accepted training words, not only a zero auxiliary graph.
        local = read(paths[-1]).get('local_gloss_diagnostics', {})
        if local.get('accepted_tokens', 0) <= 0:
            raise RuntimeError('Local smoke accepted no word segments')
    update_audit = None
    if smoke:
        final_paths = list(work.glob(f'epoch_{last}_loss_*.pt'))
        if len(final_paths) != 1:
            raise RuntimeError('Smoke requires a unique final checkpoint')
        update_audit = validate_smoke_checkpoint(final_paths[0], CHECKPOINT,
                                                meta.get('local_gloss_initial_state_sha256'))
    return {'status': 'early_stopped' if early else 'completed', 'last_epoch': last,
            'best_epoch': minimum['epoch'], 'best_wer': minimum['wer'],
            'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
            'epochs': result, 'smoke': smoke, 'exit_code': code, 'completed_at': now(),
            'update_audit': update_audit}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--variant', choices=('control', 'local', 'both'), default='both')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--local-weight', type=float, default=.05)
    parser.add_argument('--smoke', action='store_true', help='Only32 microbatches,2 updates per arm; NOT a quality experiment')
    parser.add_argument('--preflight', type=Path, help='Completed matching --smoke output directory or manifest.json')
    parser.add_argument('--print-only', action='store_true', help='Print exact commands without creating outputs or training')
    args = parser.parse_args(argv)
    output = args.output_root.resolve()
    if output.exists() and not args.print_only:
        raise FileExistsError(f'Preserve previous results: choose a new directory: {output}')
    commands = build_commands(output, epochs=args.epochs, local_weight=args.local_weight, smoke=args.smoke)
    variants = ['control', 'local'] if args.variant == 'both' else [args.variant]
    if args.print_only:
        print(json.dumps({k: commands[k] for k in variants}, ensure_ascii=False, indent=2))
        return 0
    if not args.smoke and not args.preflight:
        parser.error('Full training requires --preflight from a completed --smoke run')
    identity, hashes, inputs = build_identity(local_weight=args.local_weight)
    if not args.smoke:
        path = args.preflight.resolve()
        if path.is_dir():
            path = path / 'manifest.json'
        validate_preflight(read(path), identity, variants)
    output.mkdir(parents=True, exist_ok=False)
    state = {'status': 'preparing', 'smoke': args.smoke, 'identity': identity,
             'started_at': now(), 'runner_pid': os.getpid(), 'runs': {},
             'scope': 'Train18401/Dev1077; no Test; smoke metrics are NOT quality claims'}
    manifest_path = output / 'manifest.json'
    write_json(manifest_path, state)
    child, active = None, None
    try:
        # Input identity was already bound before accepting an earlier smoke.
        references = {k: v['reference_ids'] for k, v in inputs.items() if v['subset'] == 'dev'}
        config = read(CHECKPOINT.parent / 'best_dev_metrics.json')['evaluation_config']
        verify_frozen(hashes)
        write_json(output / 'provenance.json', {'identity': identity, 'hashes': hashes,
                   'inputs': inputs, 'commands': commands, 'evaluation_config': config})
        for path in source_paths():
            destination = output / 'source' / path.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        state['runs'] = {k: {'status': 'pending', 'command': commands[k]} for k in variants}
        write_json(manifest_path, state)
        for active in variants:
            verify_frozen(hashes)
            work = output / active
            work.mkdir()
            write_json(work / 'launch.json', {'command': commands[active], 'working_directory': str(ROOT),
                       'started_at': now(), 'smoke': args.smoke})
            with (work / 'launcher.stdout.log').open('x', encoding='utf-8') as stdout, \
                    (work / 'launcher.stderr.log').open('x', encoding='utf-8') as stderr:
                child = subprocess.Popen(commands[active], cwd=ROOT, stdin=subprocess.DEVNULL,
                                         stdout=stdout, stderr=stderr,
                                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                state.update(status='running', active_run=active)
                state['runs'][active].update(status='running', process_id=child.pid, started_at=now())
                write_json(manifest_path, state)
                print(f'{now()} Started {active}: PID={child.pid}', flush=True)
                code = child.wait()
                child = None
            verify_frozen(hashes)
            summary = summarize(work, code, config, references, args.epochs, args.smoke)
            write_json(work / 'training_summary.json', summary)
            state['runs'][active].update(summary)
            write_json(manifest_path, state)
        state.update(status='completed', active_run=None, completed_at=now())
        write_json(manifest_path, state)
        if not args.smoke and len(variants) == 2:
            write_json(output / 'comparison.json', {'control': state['runs']['control'],
                       'local': state['runs']['local'],
                       'local_minus_control_pp': state['runs']['local']['best_wer']-state['runs']['control']['best_wer'],
                       'note': 'single-seed Dev results; no automatic deployment or Test evaluation'})
        return 0
    except BaseException as error:
        stop_owned_child(child)
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                     error=repr(error), stopped_at=now())
        if active in state['runs']:
            state['runs'][active]['status'] = state['status']
        write_json(manifest_path, state)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
