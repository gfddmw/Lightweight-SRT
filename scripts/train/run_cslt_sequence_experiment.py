"""Run matched complete-Train temporal CTC and sequence-KD experiments."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.train.run_cslt_task2_experiments import (
    build_commands as old_commands, capture_provenance, prediction_totals,
    stop_owned_child, write_json,
)

BASELINE_WER = 38.45589134956564
CHECKPOINT = ROOT / 'work_dir/CSL/edge_task2_recovery_20261016/E2/best_model_by_dev_wer.pt'
INDEX = ROOT / 'data/csl_daily/vocabularies/global_index.json'
VOCAB = INDEX.with_name('gloss_vocab.json')


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def build_commands(output, cache, weight, offload, epochs, batch_size=2):
    if not math.isfinite(weight) or weight <= 0 or type(epochs) is not int or not 1 <= epochs <= 10:
        raise ValueError('positive finite KD weight and 1..10 epochs required')
    if batch_size not in (2, 4):
        raise ValueError('batch size must be 2 or 4 with effective batch32')
    base = old_commands(ROOT, Path(output))['E2']
    for flag, value in (('--load_model_checkpoint', CHECKPOINT), ('--expected_initial_dev_wer', BASELINE_WER),
                        ('--epochs', epochs), ('--work_dir', Path(output) / 'R0')):
        base[base.index(flag) + 1] = str(value)
    if not offload:
        base.remove('--activation_offload')
    base[base.index('--batch_size') + 1] = str(batch_size)
    base[base.index('--accumulation_steps') + 1] = str(32 // batch_size)
    base += ['--ctc_normalization', 'token', '--cuda_memory_fraction', '0.7', '--require_cuda']
    kd = list(base)
    kd[kd.index('--work_dir') + 1] = str(Path(output) / 'R1')
    kd += ['--kd_type', 'ctc_sequence', '--sequence_kd_cache', str(Path(cache).resolve()),
           '--kd_weight', str(weight)]
    return {'R0': base, 'R1': kd}


def verify_frozen(hashes):
    for filename, expected in hashes.items():
        if not Path(filename).is_file() or sha256(filename) != expected:
            raise RuntimeError('Frozen source/input changed: ' + filename)


def required_preflight_sources(cache):
    sources = set((ROOT / 'src/common').rglob('*.py')) | set((ROOT / 'src/student_model').rglob('*.py'))
    sources |= {ROOT / 'scripts/evaluation/smoke_cslt_sequence_kd.py',
                ROOT / 'scripts/train/run_cslt_sequence_experiment.py',
                ROOT / 'scripts/train/run_cslt_task2_experiments.py',
                ROOT / 'scripts/feature_extraction/cache_ctc_teacher_sequences.py', CHECKPOINT, INDEX, VOCAB,
                Path(cache).resolve()}
    return {str(p.resolve()) for p in sources}


def validate_preflight(record, checkpoint_hash, cache_hash, weight, offload):
    if (record.get('status') != 'passed' or record.get('checkpoint_sha256') != checkpoint_hash
            or record.get('cache_sha256') != cache_hash or record.get('kd_weight') != weight
            or record.get('activation_offload') is not offload
            or abs(record.get('epoch_zero', {}).get('wer', -1) - BASELINE_WER) > 1e-8
            or any(record.get('probes', {}).get(k, {}).get('status') != 'passed' for k in ('R0', 'R1'))):
        raise RuntimeError('Preflight does not match checkpoint/cache/weight/memory policy')
    hashes = record.get('frozen_hashes', {})
    cache_path = record.get('cache_path')
    if (not cache_path or not required_preflight_sources(cache_path).issubset(hashes)
            or any(not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value) for value in hashes.values())):
        raise RuntimeError('Preflight missing complete frozen source/input identities')


def summarize_run(work, exit_code, expected_config, references, epochs):
    work = Path(work)
    if exit_code != 0:
        raise RuntimeError(f'Training returned {exit_code}: {work}')
    if read(work / 'run_metadata.json')['evaluation_config'] != expected_config:
        raise RuntimeError('Evaluation config changed')
    paths = sorted(work.glob('dev_metrics_epoch_*.json'), key=lambda p: int(p.stem.rsplit('_', 1)[1]))
    numbers = [int(p.stem.rsplit('_', 1)[1]) for p in paths]
    if not numbers or numbers != list(range(numbers[-1] + 1)) or not 1 <= numbers[-1] <= epochs:
        raise RuntimeError('Missing contiguous completed epoch records')
    if {int(p.stem.rsplit('_', 1)[1]) for p in work.glob('dev_predictions_epoch_*.json')} != set(numbers):
        raise RuntimeError('Prediction epoch coverage mismatch')
    summaries = []
    for epoch, path in zip(numbers, paths):
        metrics = read(path)
        prediction_path = work / f'dev_predictions_epoch_{epoch}.json'
        if metrics['epoch'] != epoch or metrics['evaluation_config'] != expected_config:
            raise RuntimeError('Epoch identity changed')
        reported = metrics['ctc']
        payload = read(prediction_path)
        if isinstance(payload, list):
            if reported.get('prediction_sha256') != sha256(prediction_path):
                raise RuntimeError('Prediction hash mismatch')
            rows = payload
        else:
            if payload['epoch'] != epoch or payload['evaluation_config'] != expected_config:
                raise RuntimeError('Prediction protocol changed')
            rows = payload['predictions']
        totals = prediction_totals(rows, references)
        if abs(totals['wer'] - reported['wer']) > 1e-8 or reported['num_sentences'] != 1077:
            raise RuntimeError('Reported WER differs from complete Dev predictions')
        for key in ('substitutions', 'deletions', 'insertions'):
            if key in reported and totals[key] != reported[key]:
                raise RuntimeError('Reported edit counts differ from predictions')
        if epoch == 0 and abs(totals['wer'] - BASELINE_WER) > 1e-8:
            raise RuntimeError('Initial Dev WER mismatch')
        summaries.append({'epoch': epoch, **totals})
    last = numbers[-1]
    log = (work / 'train.log').read_text(encoding='utf-8-sig')
    early = bool(re.search(rf'^Early stopping at epoch {last}\.$', log, flags=re.MULTILINE))
    if (last != epochs and not early) or not any(work.glob(f'epoch_{last}_loss_*.pt')):
        raise RuntimeError('Missing normal completion evidence')
    best = read(work / 'best_dev_metrics.json')
    minimum = min(summaries, key=lambda x: x['wer'])
    if (best['epoch'] != minimum['epoch'] or abs(best['wer'] - minimum['wer']) > 1e-8
            or best['evaluation_config'] != expected_config):
        raise RuntimeError('Selected best does not match all evaluated epochs')
    path = work / 'best_model_by_dev_wer.pt'
    if not path.is_file() or not path.stat().st_size:
        raise RuntimeError('Selected best checkpoint missing')
    return {'status': 'early_stopped' if early else 'completed', 'last_epoch': last,
            'best_epoch': minimum['epoch'], 'best_wer': minimum['wer'],
            'best_trained': min(summaries[1:], key=lambda x: x['wer']),
            'delta_initial_pp': minimum['wer'] - BASELINE_WER, 'epochs': summaries,
            'checkpoint': str(path), 'checkpoint_sha256': sha256(path), 'finished_at': now()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--preflight', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--kd-weight', type=float, default=.1)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--activation-offload', action='store_true')
    parser.add_argument('--batch-size', type=int, choices=(2, 4), default=2)
    parser.add_argument('--first-run', choices=('R0', 'R1'), default='R1')
    args = parser.parse_args()
    from src.common.sequence_kd_cache import load_sequence_kd_cache
    cache = args.cache.resolve()
    if cache.is_dir():
        cache = cache / 'sequence_cache.json'
    validated = load_sequence_kd_cache(cache, INDEX, VOCAB, require_complete=True)
    preflight = read(args.preflight)
    validate_preflight(preflight, sha256(CHECKPOINT), sha256(cache), args.kd_weight, args.activation_offload)
    if preflight.get('batch_size') != args.batch_size or preflight.get('accumulation_steps') != 32 // args.batch_size:
        raise RuntimeError('Preflight microbatch/accumulation configuration changed')
    verify_frozen(preflight['frozen_hashes'])
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=False)
    state = {'status': 'preparing', 'started_at': now(), 'runner_pid': os.getpid(),
             'scope': 'complete Train18401 / Dev1077; no Test', 'candidate_cache': str(cache),
             'baseline_wer': BASELINE_WER, 'kd_weight': args.kd_weight,
             'ctc_normalization': 'token', 'max_epochs': args.epochs,
             'activation_offload': args.activation_offload, 'batch_size': args.batch_size,
             'accumulation_steps': 32 // args.batch_size, 'runs': {}}
    manifest = output / 'manifest.json'
    write_json(manifest, state)
    child, active = None, None
    try:
        provenance = capture_provenance(ROOT)
        # capture_provenance also records the old anchor as historical control;
        # the actual initialization is explicitly pinned here and in each command.
        frozen = {str((ROOT / p).resolve()): value for p, value in provenance['hashes'].items()}
        frozen.update(preflight['frozen_hashes'])
        frozen[str(CHECKPOINT)] = sha256(CHECKPOINT)
        frozen[str(cache)] = sha256(cache)
        frozen[str(Path(__file__).resolve())] = sha256(__file__)
        verify_frozen(frozen)
        commands = build_commands(output, cache, args.kd_weight, args.activation_offload, args.epochs, args.batch_size)
        provenance.update(actual_initial_checkpoint={'path': str(CHECKPOINT), 'sha256': sha256(CHECKPOINT)},
                          initial_dev_wer=BASELINE_WER, frozen_hashes=frozen,
                          sequence_cache_identity=validated['identity'], commands=commands)
        write_json(output / 'provenance.json', provenance)
        # Reviewable copies of all executable sources; immutable originals also checked between runs.
        for filename in frozen:
            path = Path(filename)
            if path.suffix == '.py' and path.is_relative_to(ROOT):
                destination = output / 'source' / path.relative_to(ROOT)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
        references = {k: v['reference_ids'] for k, v in provenance['samples']['dev'].items()}
        config = provenance['evaluation_config']
        state['runs'] = {k: {'status': 'pending', 'command': v} for k, v in commands.items()}
        state['provenance_sha256'] = sha256(output / 'provenance.json')
        order = [args.first_run, 'R0' if args.first_run == 'R1' else 'R1']
        state['run_order'] = order
        write_json(manifest, state)
        for active in order:
            verify_frozen(frozen)
            work = output / active
            work.mkdir()
            command = commands[active]
            write_json(work / 'launch.json', {'command': command, 'working_directory': str(ROOT),
                       'provenance_sha256': state['provenance_sha256'], 'started_at': now()})
            with (work / 'launcher.stdout.log').open('x', encoding='utf-8') as stdout, \
                    (work / 'launcher.stderr.log').open('x', encoding='utf-8') as stderr:
                child = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr,
                                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                state.update(status='running', active_run=active)
                state['runs'][active].update(status='running', process_id=child.pid, started_at=now())
                write_json(manifest, state)
                print(f'{now()} Started {active}: PID={child.pid}', flush=True)
                code = child.wait()
                child = None
            verify_frozen(frozen)
            summary = summarize_run(work, code, config, references, args.epochs)
            write_json(work / 'training_summary.json', summary)
            state['runs'][active].update(summary, exit_code=code)
            write_json(manifest, state)
        state.update(status='completed', active_run=None, completed_at=now())
        r0, r1 = (state['runs'][k] for k in ('R0', 'R1'))
        write_json(output / 'comparison.json', {'R0': r0, 'R1': r1,
                   'kd_minus_control_pp': r1['best_wer'] - r0['best_wer'],
                   'target_wer_below35': r1['best_wer'] < 35,
                   'note': 'single-seed Dev selection; no Test or phone latency claim'})
        write_json(manifest, state)
    except BaseException as error:
        stop_owned_child(child)
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                     error=repr(error), stopped_at=now())
        if active and active in state['runs']:
            state['runs'][active].update(status=state['status'])
        write_json(manifest, state)
        raise


if __name__ == '__main__':
    main()
