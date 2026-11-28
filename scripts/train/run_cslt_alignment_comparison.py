"""Run the authorized ordered/window KD pair sequentially from the CTC anchor.

No retries or resume: an existing manifest is an exclusive claim on the output
directory. Nonzero exit or incomplete artifacts stop the entire queue.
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
BASELINE = ROOT / 'work_dir/CSL/hand42_ctc_calibrated_seed42_20261013'
BASELINE_WER = 38.627187079407804
TEACHER = 'processed/csl_daily/mska_teacher_all_fp32_rawlen/fused'


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def build_commands(root, output_root, baseline_launch):
    # Reuse the exact successful CTC command, including its optimizer and budget.
    args = list(baseline_launch['arguments'])
    index = args.index('--work_dir')
    del args[index:index + 2]
    args[1] = str(root / args[1])
    if '--seed' not in args:
        args += ['--seed', '42']
    args += ['--teacher_cache_root', TEACHER, '--kd_weight', '0.1',
             '--kd_temperature', '2.0', '--kd_warmup_epochs', '0',
             '--kd_gloss_min_confidence', '0.1', '--kd_window_radius', '2',
             '--kd_blank_frame_weight', '0.1',
             '--eval_decoder', 'beam', '--eval_beam_width', '10',
             '--eval_beam_token_top_k', '12', '--eval_ctc_temperature', '1.9',
             '--eval_ctc_blank_bias', '-0.12']
    return {kind: [sys.executable, *args, '--kd_type', kind,
                   '--work_dir', str(output_root / kind)]
            for kind in ('ctc_gloss', 'ctc_window')}


def summarize_completed_run(work_dir, exit_code, expected_config):
    if exit_code != 0:
        raise RuntimeError(f'Training exit code {exit_code}: {work_dir}')
    initial = read_json(work_dir / 'dev_metrics_epoch_0.json')
    if (abs(initial['ctc']['wer'] - BASELINE_WER) > 1e-8 or
            initial['ctc']['num_sentences'] != 1077 or
            initial['evaluation_config'] != expected_config):
        raise RuntimeError('Different initialization or evaluation protocol')
    evaluations = sorted(work_dir.glob('dev_metrics_epoch_*.json'),
                         key=lambda p: int(p.stem.rsplit('_', 1)[1]))
    latest = read_json(evaluations[-1])
    epoch = latest['epoch']
    if (epoch == 0 or latest['evaluation_config'] != expected_config or
            latest['ctc']['num_sentences'] != 1077 or
            not math.isfinite(latest['ctc']['wer'])):
        raise RuntimeError('Invalid final evaluation')
    log = (work_dir / 'train.log').read_text(encoding='utf-8')
    early = bool(re.search(rf'Early stopping at epoch {epoch}\.', log))
    if ((not early and epoch != 10) or
            not list(work_dir.glob(f'epoch_{epoch}_loss_*.pt'))):
        raise RuntimeError('Missing normal completion/checkpoint evidence')
    best = read_json(work_dir / 'best_dev_metrics.json')
    checkpoint = work_dir / 'best_model_by_dev_wer.pt'
    if not checkpoint.is_file():
        raise RuntimeError('Missing best checkpoint')
    wer = best['wer']
    if not math.isfinite(wer):
        raise RuntimeError('Non-finite best WER')
    return dict(status='early_stopped' if early else 'completed', last_epoch=epoch,
                best_epoch=best['epoch'], best_wer=wer,
                delta_baseline_pp=wer - BASELINE_WER, checkpoint=str(checkpoint),
                latest_wer=latest['ctc']['wer'], completed_at_utc=now())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    output = args.output_root.resolve()
    commands = build_commands(ROOT, output, read_json(BASELINE / 'launch.json'))
    if args.dry_run:
        print(json.dumps(commands, indent=2))
        return
    output.mkdir(parents=True, exist_ok=True)
    for kind in commands:
        if (output / kind).exists():
            raise RuntimeError(f'Output already exists: {output / kind}')
    # Exclusive creation prevents a duplicate queue, including concurrent starts.
    with (output / 'comparison.json').open('x', encoding='utf-8') as file:
        json.dump(dict(status='preparing', created_at_utc=now()), file)
    state = dict(status='preparing', runner_pid=os.getpid(), started_at_utc=now(),
                 baseline_wer=BASELINE_WER, baseline_directory=str(BASELINE),
                 runs={kind: dict(status='pending', command=cmd) for kind, cmd in commands.items()})
    current = None
    try:
        paths = sorted(set((ROOT / 'src/student_model').rglob('*.py')) |
                       set((ROOT / 'src/common').rglob('*.py')) | {Path(__file__).resolve()})
        hashes = {str(p): sha256(p) for p in paths}
        checkpoint = ROOT / commands['ctc_gloss'][commands['ctc_gloss'].index('--load_model_checkpoint') + 1]
        hashes[str(checkpoint)] = sha256(checkpoint)
        hashes[str(ROOT / TEACHER / 'manifest.json')] = sha256(ROOT / TEACHER / 'manifest.json')
        config = read_json(BASELINE / 'run_metadata.json')['evaluation_config']
        state.update(source_sha256=hashes, evaluation_config=config)
        write_json(output / 'comparison.json', state)
        for kind, command in commands.items():
            current = kind
            for filename, expected in hashes.items():
                if sha256(Path(filename)) != expected:
                    raise RuntimeError(f'Experiment input changed: {filename}')
            work = output / kind
            work.mkdir()
            with (work / 'launcher.stdout.log').open('w', encoding='utf-8') as stdout, (
                    work / 'launcher.stderr.log').open('w', encoding='utf-8') as stderr:
                child = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr)
                launch = dict(process_id=child.pid, executable=sys.executable,
                              arguments=command[1:], working_directory=str(ROOT),
                              started_at_utc=now(), baseline_wer=BASELINE_WER, max_epochs=10)
                write_json(work / 'launch.json', launch)
                state['status'] = 'running'
                state['active_run'] = kind
                state['runs'][kind].update(status='running', process_id=child.pid,
                                          started_at_utc=launch['started_at_utc'])
                write_json(output / 'comparison.json', state)
                print(f'{now()} Started {kind}: PID={child.pid}', flush=True)
                code = child.wait()
            state['runs'][kind]['exit_code'] = code
            summary = summarize_completed_run(work, code, config)
            write_json(work / 'training_summary.json', summary)
            state['runs'][kind].update(summary)
            write_json(output / 'comparison.json', state)
            print(f'{now()} Finished {kind}: {json.dumps(summary)}', flush=True)
        state.update(status='completed', active_run=None, completed_at_utc=now())
        write_json(output / 'comparison.json', state)
    except Exception as error:
        state.update(status='failed', error=str(error), failed_at_utc=now())
        if current:
            state['runs'][current]['status'] = 'failed'
        write_json(output / 'comparison.json', state)
        raise


if __name__ == '__main__':
    main()
