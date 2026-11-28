"""Prepare (do not launch) a matched two-epoch selective KD experiment."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
INITIAL = 'weights/experiment_archive_20260907/checkpoints/KD_accuracy_recovery_20260730/distilled_native_kd_l3/best_model_by_calibrated_dev_wer.pt'
TEACHER = 'processed/csl_daily/mska_teacher_all_fp32_rawlen/fused'


def sha256(path):
    result = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def build_commands(root, output):
    common = [sys.executable, '-u', str(root / 'src/student_model/train_cslt.py'),
        '--skeleton_layout', 'hand42', '--load_model_checkpoint', str(root / INITIAL),
        '--global_index_path', str(root / 'data/csl_daily/vocabularies/global_index.json'),
        '--student_gloss_vocab_path', str(root / 'data/csl_daily/vocabularies/gloss_vocab.json'),
        '--seed', '42', '--optimizer', 'adamw', '--lr', '1e-5', '--encoder_lr_scale', '0.5',
        '--weight_decay', '1e-4', '--batch_size', '4', '--accumulation_steps', '8',
        '--epochs', '2', '--fp16', '--eval_interval', '1', '--eval_batch_size', '8',
        '--lr_scheduler', 'plateau', '--lr_scheduler_patience', '1',
        '--early_stopping_patience', '3', '--early_stopping_start_epoch', '3',
        '--eval_decoder', 'beam', '--eval_beam_width', '10', '--eval_beam_token_top_k', '12',
        '--eval_ctc_temperature', '1.9', '--eval_ctc_blank_bias', '-0.12',
        '--kd_temperature', '2', '--kd_gloss_min_confidence', '0.1',
        '--kd_warmup_epochs', '0', '--spatial_augment_probability', '0']
    commands = {}
    for name, kind, weight, preserve in [
        ('ctc', 'ctc_gloss', '0', '0'), ('gloss', 'ctc_gloss', '.1', '0'),
        ('selective', 'ctc_selective', '.1', '0'),
        ('selective_preserve', 'ctc_selective', '.1', '.1'),
    ]:
        command = common + ['--kd_type', kind, '--kd_weight', weight,
                            '--kd_preserve_weight', preserve, '--work_dir', str(output / name)]
        if weight != '0':
            command += ['--teacher_cache_root', str(root / TEACHER)]
        commands[name] = command
    return commands


def input_paths(root, commands):
    return sorted(set((root / 'src/student_model').rglob('*.py')) |
        set((root / 'src/common').rglob('*.py')) | {
            Path(__file__).resolve(), root / INITIAL, root / TEACHER / 'manifest.json',
            root / TEACHER / 'quality_gate.json',
            root / 'data/csl_daily/vocabularies/global_index.json',
            root / 'data/csl_daily/vocabularies/gloss_vocab.json',
        })


def prepare(root, output):
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    commands = build_commands(root, output)
    hashes = {str(p): sha256(p) for p in input_paths(root, commands)}
    manifest = dict(status='prepared_not_started', created_at_utc=datetime.now(timezone.utc).isoformat(),
        working_directory=str(root), baseline_wer=38.627187079407804, dev_sample_count=1077,
        epochs=2, commands=commands, input_sha256=hashes,
        evaluation=dict(precision='fp32', decoder='beam', beam_width=10, token_top_k=12,
                        temperature=1.9, blank_bias=-0.12, lm_weight=0, word_bonus=0),
        primary_comparison=['gloss', 'selective_preserve'],
        optional_ablations=['ctc', 'selective'],
        note='Two epochs screen for a signal, not convergence or proof of generalization.')
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'experiment_manifest.json').open('x', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = prepare(ROOT, args.output_root.resolve())
    print(json.dumps(dict(status=manifest['status'], output=str(args.output_root.resolve()),
                         methods=list(manifest['commands'])), indent=2))


if __name__ == '__main__':
    main()
