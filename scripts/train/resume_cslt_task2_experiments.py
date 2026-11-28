"""Continue the failed E2 at its last complete epoch, then start E3 in a new directory."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.train.run_cslt_task2_experiments import (
    build_commands, capture_provenance, now, read_json, sha256,
    stop_owned_child, summarize_completed_run, verify_hashes, write_json,
)


def recovery_checkpoint(parent):
    parent = Path(parent)
    state = read_json(parent / 'manifest.json')
    runs = state['runs']
    if (state['status'] != 'failed' or state.get('active_run') != 'E2'
            or runs['E2']['status'] != 'failed' or runs['E3']['status'] != 'pending'
            or any(runs[k]['status'] not in ('early_stopped', 'completed') for k in ('E0', 'E1'))):
        raise RuntimeError('Recovery requires failed E2, completed E0/E1 and pending E3')
    work = parent / 'E2'
    epochs = sorted(int(p.stem.rsplit('_', 1)[1]) for p in work.glob('dev_metrics_epoch_*.json'))
    if not epochs or epochs != list(range(epochs[-1] + 1)) or epochs[-1] < 1:
        raise RuntimeError('Recovery needs contiguous complete epoch evaluations')
    checkpoint = list(work.glob(f'epoch_{epochs[-1]}_loss_*.pt'))
    if len(checkpoint) != 1:
        raise RuntimeError('Recovery needs a unique last complete epoch checkpoint')
    for epoch in epochs:
        if not (work / f'dev_predictions_epoch_{epoch}.json').is_file():
            raise RuntimeError('Recovery is missing inherited Dev predictions')
    return checkpoint[0], epochs[-1]


def recovery_commands(root, output, checkpoint):
    commands = build_commands(root, output)
    e2 = commands['E2']
    index = e2.index('--load_model_checkpoint')
    e2[index:index + 2] = ['--resume_checkpoint', str(checkpoint)]
    index = e2.index('--expected_initial_dev_wer')
    del e2[index:index + 2]
    return {key: commands[key] for key in ('E2', 'E3')}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-root', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--preflight', required=True, type=Path)
    args = parser.parse_args(argv)
    parent, output, preflight = [(ROOT / p).resolve() for p in
                                (args.parent_root, args.output_root, args.preflight)]
    checkpoint, epoch = recovery_checkpoint(parent)
    output.mkdir(parents=True, exist_ok=False)
    commands = recovery_commands(ROOT, output, checkpoint)
    state = dict(status='preparing', started_at_utc=now(), parent_root=str(parent),
                 resume_epoch=epoch, resume_checkpoint=str(checkpoint), resume_rng_exact=False,
                 note='Restart next full epoch; old checkpoints do not store worker/RNG states.',
                 runs={k:dict(status='pending', command=v) for k,v in commands.items()})
    manifest = output / 'manifest.json'
    write_json(manifest, state)
    child, current = None, None
    try:
        old = read_json(parent / 'provenance.json')
        if sha256(parent / 'provenance.json') != read_json(parent / 'manifest.json')['provenance_sha256']:
            raise RuntimeError('Parent provenance changed')
        # Source changes are the explicit recovery fix; all original data and
        # checkpoint inputs must still agree with the failed experiment.
        verify_hashes(ROOT, {k:v for k,v in old['hashes'].items() if not k.endswith('.py')})
        provenance = capture_provenance(ROOT, preflight)
        evidence = read_json(preflight)
        if (evidence.get('resume_checkpoint_sha256') != sha256(checkpoint)
                or evidence.get('amp_overflow_recovery', {}).get('status') != 'passed'
                or evidence.get('probes', {}).get('E2_resume', {}).get('status') != 'passed'):
            raise RuntimeError('Recovery requires verified AMP recovery and the exact resumed checkpoint CUDA probe')
        inherited = [parent/'manifest.json', parent/'provenance.json', checkpoint,
                     parent/'E2/best_model_by_dev_wer.pt', parent/'E2/best_dev_metrics.json']
        for i in range(epoch + 1):
            inherited += [parent/'E2'/f'dev_metrics_epoch_{i}.json',
                          parent/'E2'/f'dev_predictions_epoch_{i}.json']
        provenance['hashes'].update({str(p):sha256(p) for p in inherited})
        provenance['recovery'] = dict(parent_root=str(parent), epoch=epoch,
                                      resume_rng_exact=False, source_changes_expected=True)
        provenance_path = output / 'provenance.json'
        write_json(provenance_path, provenance)
        state['provenance_sha256'] = sha256(provenance_path)
        references = {k:v['reference_ids'] for k,v in provenance['samples']['dev'].items()}
        config = provenance['evaluation_config']
        for name, command in commands.items():
            current = name
            verify_hashes(ROOT, provenance['hashes'])
            if sha256(provenance_path) != state['provenance_sha256']:
                raise RuntimeError('Recovery provenance changed')
            work = output / name
            work.mkdir()
            if name == 'E2':
                for p in inherited:
                    if p.name.startswith(('dev_metrics_epoch_', 'dev_predictions_epoch_')):
                        shutil.copy2(p, work / p.name)
                write_json(work/'inherited_history.json', dict(parent=str(parent/'E2'), epochs=list(range(epoch+1))))
            write_json(work/'launch.json', dict(command=command, started_at_utc=now()))
            with (work/'launcher.stdout.log').open('x', encoding='utf-8') as stdout, \
                    (work/'launcher.stderr.log').open('x', encoding='utf-8') as stderr:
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
                raise RuntimeError('Recovery provenance changed')
            summary = summarize_completed_run(work, code, config, references)
            summary['inherited_epochs'] = list(range(epoch+1)) if name == 'E2' else []
            write_json(work/'training_summary.json', summary)
            state['runs'][name].update(summary)
            write_json(manifest, state)
        state.update(status='completed', active_run=None, completed_at_utc=now())
        write_json(manifest, state)
    except BaseException as error:
        stop_owned_child(child)
        state.update(status='failed', error=str(error), stopped_at_utc=now())
        if current:
            state['runs'][current]['status'] = 'failed'
        write_json(manifest, state)
        raise


if __name__ == '__main__':
    main()
