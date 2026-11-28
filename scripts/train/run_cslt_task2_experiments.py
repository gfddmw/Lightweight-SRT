"""Frozen, serial Task 2 queue. No retries, resume, or output-directory reuse.

Normal execution requires --preflight JSON with status="passed", activation_offload=true,
source_sha256={repository_relative_python_path: sha256}, checkpoint_sha256=sha256.
The source map must include required_sources(ROOT); every supplied entry is
verified. --prepare-only records a fresh immutable recipe/input inventory without
launching. A prepared directory cannot subsequently be reused for execution.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = 'weights/experiment_archive_20260907/checkpoints/KD_accuracy_recovery_20260730/distilled_native_kd_l3/best_model_by_calibrated_dev_wer.pt'
INDEX = 'data/csl_daily/vocabularies/global_index.json'
VOCAB = 'data/csl_daily/vocabularies/gloss_vocab.json'
BASELINE_WER = 38.627187079407804
DEV_COUNT = 1077
DEV_TOKENS = 8173
TRAIN_COUNT = 18401


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def build_commands(root, output_root):
    root, output_root = Path(root).resolve(), Path(output_root).resolve()
    common = [sys.executable, '-u', str(root / 'src/student_model/train_cslt.py'),
              '--global_index_path', str(root / INDEX),
              '--student_gloss_vocab_path', str(root / VOCAB),
              '--skeleton_layout', 'hand42', '--load_model_checkpoint', str(root / CHECKPOINT),
              '--seed', '42', '--optimizer', 'adamw', '--lr', '1e-5',
              '--encoder_lr_scale', '0.5', '--weight_decay', '1e-4',
              '--batch_size', '4', '--accumulation_steps', '8', '--epochs', '10',
              '--fp16', '--activation_offload', '--num_workers', '2', '--torch_threads', '1',
              '--eval_interval', '1', '--eval_batch_size', '8', '--eval_decoder', 'beam',
              '--eval_beam_width', '10', '--eval_beam_token_top_k', '12',
              '--eval_ctc_temperature', '1.9', '--eval_ctc_blank_bias', '-0.12',
              '--lr_scheduler', 'plateau', '--lr_scheduler_factor', '0.5',
              '--lr_scheduler_patience', '1', '--min_lr', '1e-6',
              '--early_stopping_patience', '3', '--early_stopping_start_epoch', '3',
              '--save_dev_predictions', '--expected_initial_dev_wer', str(BASELINE_WER)]
    variants = {
        'E0': [],
        'E1': ['--spatial_augment_probability', '0.5', '--spatial_augment_rotation_deg', '5',
               '--spatial_augment_scale_min', '1', '--spatial_augment_scale_max', '1',
               '--spatial_augment_translation', '0'],
        'E2': ['--temporal_augment_probability', '1', '--temporal_length_min', '0.8',
               '--temporal_length_max', '1.2', '--temporal_infeasible_policy', 'error'],
        'E3': ['--aux_ctc_weight', '0.1', '--aux_ctc_warmup_steps', '200',
               '--aux_ctc_warmup_lr', '0.001', '--aux_ctc_infeasible_policy', 'error'],
    }
    return {key: common + extra + ['--work_dir', str(output_root / key)]
            for key, extra in variants.items()}


def required_sources(root):
    root = Path(root)
    files = set((root / 'src/student_model').rglob('*.py'))
    files.update((root / 'src/common').rglob('*.py'))
    files.add(root / 'scripts/train/run_cslt_task2_experiments.py')
    recovery = root / 'scripts/train/resume_cslt_task2_experiments.py'
    if recovery.is_file():
        files.add(recovery)
    return {path.relative_to(root).as_posix() for path in files}


def verify_hashes(root, hashes):
    for relative, expected in hashes.items():
        path = (Path(root) / relative).resolve()
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f'Frozen source/input changed: {relative}')


def validate_preflight(preflight, root, checkpoint, required):
    if preflight.get('status') != 'passed':
        raise RuntimeError('Preflight status must be passed')
    if preflight.get('activation_offload') is not True:
        raise RuntimeError('Preflight must explicitly verify activation_offload=true for all experiments')
    sources = preflight.get('source_sha256', {})
    if not isinstance(sources, dict) or not required.issubset(sources):
        raise RuntimeError('Preflight missing required source hashes')
    for relative in sources:
        path = Path(relative)
        if path.is_absolute() or '..' in path.parts:
            raise RuntimeError('Preflight source paths must be repository-relative')
    verify_hashes(root, sources)
    if preflight.get('checkpoint_sha256') != sha256(checkpoint):
        raise RuntimeError('Preflight checkpoint changed')


def evaluation_config(hashes):
    return dict(subset='dev', precision='fp32', decoder='beam', beam_width=10,
                token_top_k=12, ctc_temperature=1.9, ctc_blank_bias=-0.12,
                blank_id=2004, lm_weight=0.0, word_bonus=0.0, batch_size=8,
                skeleton_layout='hand42', holistic_parts='all',
                global_index_sha256=hashes[INDEX], gloss_vocab_sha256=hashes[VOCAB],
                skeleton_dir=None, hand42_skeleton_dir=None)


def capture_provenance(root, preflight_path=None):
    # NumPy mmap reads only the header for the length audit; no model is imported.
    import numpy as np
    root = Path(root)
    sources = required_sources(root)
    hashes = {name: sha256(root / name) for name in sorted(sources)}
    hashes.update({name: sha256(root / name) for name in (CHECKPOINT, INDEX, VOCAB)})
    if preflight_path:
        preflight = read_json(preflight_path)
        validate_preflight(preflight, root, root / CHECKPOINT, sources)
        hashes.update(preflight['source_sha256'])
        hashes[str(Path(preflight_path).resolve())] = sha256(preflight_path)
    index = read_json(root / INDEX)
    samples = {'train': {}, 'dev': {}}
    infeasible = {'train': [], 'dev': []}
    metadata_infeasible = {'train': [], 'dev': []}
    for sample_id, entry in index.items():
        subset = entry.get('subset')
        if subset not in samples:
            continue
        path = (root / entry['skeleton']).resolve()
        relative = path.relative_to(root.resolve()).as_posix()
        hashes[relative] = sha256(path)
        array = np.load(path, mmap_mode='r', allow_pickle=False)
        if array.ndim != 3 or array.shape[1:] != (42, 9):
            raise RuntimeError(f'Unexpected hand42 skeleton shape: {sample_id}: {array.shape}')
        frames = int(array.shape[0])
        del array
        reference = list(entry['gloss_ids'])
        required = len(reference) + sum(a == b for a, b in zip(reference, reference[1:]))
        output_frames = (frames + 3) // 4
        row = dict(skeleton=relative, sha256=hashes[relative], input_frames=frames,
                   metadata_frames=int(entry['length']), reference_ids=reference,
                   required_ctc_frames=required, output_frames=output_frames)
        samples[subset][sample_id] = row
        if output_frames < required:
            infeasible[subset].append(dict(sample_id=sample_id, **row))
        if (row['metadata_frames'] + 3) // 4 < required:
            metadata_infeasible[subset].append(dict(sample_id=sample_id, **row))
    dev = samples['dev']
    if len(dev) != DEV_COUNT or sum(len(row['reference_ids']) for row in dev.values()) != DEV_TOKENS:
        raise RuntimeError('Full Dev inventory differs from frozen 1077 samples / 8173 references')
    if len(samples['train']) != TRAIN_COUNT:
        raise RuntimeError('Full train inventory differs from frozen 18401 samples')
    # The index says 10 frames for this sample; the actual skeleton is 24.
    # Dataset input_length comes from array.shape, so metadata is not substituted.
    known = metadata_infeasible['train']
    if (len(known) != 1 or known[0]['sample_id'] != 'S006642_P0000_T00'
            or known[0]['metadata_frames'] != 10 or known[0]['input_frames'] != 24
            or len(known[0]['reference_ids']) != 4 or metadata_infeasible['dev']
            or infeasible['train'] or infeasible['dev']):
        raise RuntimeError('Unexpected inherently infeasible CTC inventory')
    verify_hashes(root, hashes)
    return dict(hashes=hashes, source_sha256={name: hashes[name] for name in sorted(sources)},
                checkpoint_sha256=hashes[CHECKPOINT], evaluation_config=evaluation_config(hashes),
                samples=samples, counts={subset: len(rows) for subset, rows in samples.items()},
                inherently_infeasible=infeasible, metadata_infeasible=metadata_infeasible,
                length_policy='Actual NPY shape determines input length; global-index length is diagnostic only',
                sample_policy='No sample drops or reference changes; main CTC zero_infinity')


def prediction_totals(rows, expected_references):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.student_model.evaluation.error_analysis import sentence_errors
    ids = [row['sample_id'] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected_references):
        raise RuntimeError('Predictions must contain the same unique full Dev sample IDs')
    keys = ('errors', 'substitutions', 'deletions', 'insertions', 'reference_length')
    totals = dict.fromkeys(keys, 0)
    for row in rows:
        reference = expected_references[row['sample_id']]
        if row['reference_ids'] != reference:
            raise RuntimeError(f"Reference changed: {row['sample_id']}")
        calculated = sentence_errors(row['sample_id'], reference, row['hypothesis_ids'], {})
        for key in keys:
            if key in row and row[key] != calculated[key]:
                raise RuntimeError(f'Prediction {key} disagrees with recomputation')
            totals[key] += calculated[key]
        if 'wer' in row and row['wer'] != calculated['wer']:
            raise RuntimeError('Prediction WER disagrees with recomputation')
    if len(rows) != DEV_COUNT or totals['reference_length'] != DEV_TOKENS:
        raise RuntimeError('Unexpected Dev sample/reference count')
    totals.update(wer=100 * totals['errors'] / totals['reference_length'], num_sentences=len(rows))
    return totals


def summarize_completed_run(work_dir, exit_code, expected_config, expected_references):
    work_dir = Path(work_dir)
    if exit_code != 0:
        raise RuntimeError(f'Training exit code {exit_code}: {work_dir}')
    if read_json(work_dir / 'run_metadata.json')['evaluation_config'] != expected_config:
        raise RuntimeError('Run metadata evaluation config changed')
    paths = sorted(work_dir.glob('dev_metrics_epoch_*.json'), key=lambda p: int(p.stem.rsplit('_', 1)[1]))
    epochs = [int(path.stem.rsplit('_', 1)[1]) for path in paths]
    if not epochs or epochs != list(range(epochs[-1] + 1)) or not 1 <= epochs[-1] <= 10:
        raise RuntimeError('Missing contiguous epoch evaluations')
    predictions = {int(p.stem.rsplit('_', 1)[1]) for p in work_dir.glob('dev_predictions_epoch_*.json')}
    if predictions != set(epochs):
        raise RuntimeError('Prediction epochs differ from metrics')
    summaries = []
    for epoch, path in zip(epochs, paths):
        metric = read_json(path)
        prediction_path = work_dir / f'dev_predictions_epoch_{epoch}.json'
        payload = read_json(prediction_path)
        if metric['epoch'] != epoch or metric['evaluation_config'] != expected_config:
            raise RuntimeError('Epoch evaluation protocol changed')
        reported = metric['ctc']
        if isinstance(payload, list):
            if reported.get('prediction_sha256') != sha256(prediction_path):
                raise RuntimeError('Prediction digest differs from saved metrics')
            rows = payload
        else:
            if payload['epoch'] != epoch or payload['evaluation_config'] != expected_config:
                raise RuntimeError('Epoch prediction evaluation protocol changed')
            rows = payload['predictions']
        totals = prediction_totals(rows, expected_references)
        for field in ('substitutions', 'deletions', 'insertions'):
            if field in reported and reported[field] != totals[field]:
                raise RuntimeError('Reported edit counts disagree with predictions')
        if 'reference_tokens' in reported and reported['reference_tokens'] != DEV_TOKENS:
            raise RuntimeError('Reported reference count differs from predictions')
        if (reported['num_sentences'] != DEV_COUNT or not math.isfinite(reported['wer'])
                or abs(totals['wer'] - reported['wer']) > 1e-8):
            raise RuntimeError('Reported Dev metrics disagree with predictions')
        if epoch == 0 and abs(totals['wer'] - BASELINE_WER) > 1e-8:
            raise RuntimeError('Epoch 0 baseline mismatch')
        summaries.append(dict(epoch=epoch, **totals))
    final_epoch = epochs[-1]
    log = (work_dir / 'train.log').read_text(encoding='utf-8-sig')
    early = bool(re.search(rf'^Early stopping at epoch {final_epoch}\.$', log, re.MULTILINE))
    final_checkpoints = list(work_dir.glob(f'epoch_{final_epoch}_loss_*.pt'))
    if ((not early and final_epoch != 10) or not final_checkpoints
            or any(p.stat().st_size == 0 for p in final_checkpoints)):
        raise RuntimeError('Missing normal completion/checkpoint evidence')
    best = read_json(work_dir / 'best_dev_metrics.json')
    minimum = min(summaries, key=lambda row: row['wer'])
    checkpoint = work_dir / 'best_model_by_dev_wer.pt'
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise RuntimeError('Missing nonempty best checkpoint')
    if (best['evaluation_config'] != expected_config or best['epoch'] != minimum['epoch']
            or not math.isfinite(best['wer']) or abs(best['wer'] - minimum['wer']) > 1e-8):
        raise RuntimeError('Best WER/epoch differs from all evaluated epochs')
    return dict(status='early_stopped' if early else 'completed', last_epoch=final_epoch,
                best_epoch=best['epoch'], best_wer=best['wer'], delta_baseline_pp=best['wer'] - BASELINE_WER,
                latest_wer=summaries[-1]['wer'], checkpoint=str(checkpoint),
                checkpoint_sha256=sha256(checkpoint), epochs=summaries, completed_at_utc=now())


def stop_owned_child(child):
    if child is not None and child.poll() is None:
        # The trainer owns DataLoader workers. Limit Windows tree cleanup to the
        # still-running Popen child PID; never enumerate or kill other trainers.
        if os.name == 'nt' and hasattr(child, 'pid'):
            result = subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    creationflags=subprocess.CREATE_NO_WINDOW, timeout=15)
            if result.returncode == 0:
                child.wait(timeout=15)
                return
        child.terminate()
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=15)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--preflight', type=Path)
    args = parser.parse_args(argv)
    if not args.prepare_only and args.preflight is None:
        parser.error('Normal execution requires --preflight pointing to a passed verification JSON')
    output = (ROOT / args.output_root).resolve()
    preflight = (ROOT / args.preflight).resolve() if args.preflight else None
    # mkdir is the atomic exclusive claim; even an empty existing directory fails.
    output.mkdir(parents=True, exist_ok=False)
    commands = build_commands(ROOT, output)
    state = dict(status='preparing', runner_pid=os.getpid(), started_at_utc=now(),
                 baseline_wer=BASELINE_WER, preflight=str(preflight) if preflight else None,
                 runs={name: dict(status='pending', command=cmd) for name, cmd in commands.items()})
    manifest = output / 'manifest.json'
    write_json(manifest, state)
    current, child = None, None
    try:
        provenance = capture_provenance(ROOT, preflight)
        provenance_path = output / 'provenance.json'
        write_json(provenance_path, provenance)
        state['provenance_sha256'] = sha256(provenance_path)
        if args.prepare_only:
            state.update(status='prepared', prepared_at_utc=now())
            write_json(manifest, state)
            return 0
        config = provenance['evaluation_config']
        references = {key: row['reference_ids'] for key, row in provenance['samples']['dev'].items()}
        state['evaluation_config'] = config
        for name, command in commands.items():
            current = name
            if sha256(provenance_path) != state['provenance_sha256']:
                raise RuntimeError('Frozen provenance manifest changed')
            verify_hashes(ROOT, provenance['hashes'])
            work = output / name
            work.mkdir()
            write_json(work / 'launch.json', dict(command=command, working_directory=str(ROOT),
                       provenance_sha256=state['provenance_sha256'], started_at_utc=now()))
            with (work / 'launcher.stdout.log').open('x', encoding='utf-8') as stdout, \
                    (work / 'launcher.stderr.log').open('x', encoding='utf-8') as stderr:
                child = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr,
                                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                state.update(status='running', active_run=name)
                state['runs'][name].update(status='running', process_id=child.pid, started_at_utc=now())
                write_json(manifest, state)
                print(f'{now()} Started {name}: PID={child.pid}', flush=True)
                code = child.wait()
                child = None
            state['runs'][name]['exit_code'] = code
            verify_hashes(ROOT, provenance['hashes'])
            if sha256(provenance_path) != state['provenance_sha256']:
                raise RuntimeError('Frozen provenance manifest changed')
            summary = summarize_completed_run(work, code, config, references)
            write_json(work / 'training_summary.json', summary)
            state['runs'][name].update(summary)
            write_json(manifest, state)
            print(f"{now()} Finished {name}: {summary['status']}, best WER={summary['best_wer']}", flush=True)
        state.update(status='completed', active_run=None, completed_at_utc=now())
        write_json(manifest, state)
        return 0
    except BaseException as error:
        stop_owned_child(child)
        status = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        state.update(status=status, error=str(error) or type(error).__name__, stopped_at_utc=now())
        if current:
            state['runs'][current].update(status=status, stopped_at_utc=now())
        write_json(manifest, state)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
