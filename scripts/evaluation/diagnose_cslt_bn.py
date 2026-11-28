"""Evaluate existing CSL-Daily checkpoints with paired error and BN diagnostics.

Uses the completed comparison's exact Dev protocol. Never trains, saves model
weights, uses teacher caches, or recalibrates on Dev. Outputs are exclusive.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader
from src.student_model import train_cslt as trainer
from src.student_model.evaluate_cslt import evaluate_model, replace_batchnorm_statistics
from src.student_model.evaluation.error_analysis import summarize_errors, compare_predictions


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison-root', type=Path,
        default=ROOT / 'work_dir/CSL/hand42_alignment_comparison_seed42_20261013')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--num-workers', type=int, default=2)
    args = parser.parse_args()
    os.chdir(ROOT)
    comparison = read(args.comparison_root / 'comparison_summary.json')
    if comparison['status'] != 'completed':
        raise ValueError('Diagnostics require a completed experiment comparison')
    protocol = comparison['evaluation_config']
    config = trainer.build_arg_parser().parse_args([])
    if protocol['precision'] != 'fp32' or protocol['skeleton_layout'] != 'hand42':
        raise ValueError('This diagnostic entry point requires FP32 hand42')
    if protocol['lm_weight'] != 0 or protocol['word_bonus'] != 0:
        raise ValueError('This diagnostic entry point requires the no-LM reference protocol')
    anchor_dir = Path(comparison['runs']['ctc_only']['retained_checkpoint']).parent
    anchor_meta = read(anchor_dir / 'run_metadata.json')
    anchor_path = ROOT / anchor_meta['load_model_checkpoint']
    anchor_state = trainer.checkpoint_state_dict(trainer.load_weights_only_checkpoint(anchor_path), anchor_path)
    index = ROOT / config.global_index_path
    vocab_path = ROOT / config.student_gloss_vocab_path
    if sha256(index) != protocol['global_index_sha256'] or sha256(vocab_path) != protocol['gloss_vocab_sha256']:
        raise ValueError('Dataset index or vocabulary changed since the comparison')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    status = dict(status='running', process_id=os.getpid(), started_at_utc=now(),
                  evaluation_config=protocol, anchor_checkpoint=str(anchor_path), variants={})
    write(args.output_dir / 'status.json', status)
    try:
        trainer.set_random_seed(42)
        dataset = trainer.CSLTDataset(subset='dev', global_index_path=str(index),
            load_teacher=False, load_teacher_logits=False, load_teacher_features=False,
            skeleton_dir=protocol['skeleton_dir'], hand42_skeleton_dir=protocol['hand42_skeleton_dir'])
        expected_ids = set(dataset.sample_ids)
        if len(expected_ids) != 1077 or len(dataset) != 1077:
            raise ValueError('Expected exactly 1077 unique Dev examples')
        loader = DataLoader(dataset, batch_size=protocol['batch_size'], shuffle=False,
            collate_fn=trainer.cslt_collate_fn, num_workers=args.num_workers,
            pin_memory=True, persistent_workers=args.num_workers > 0,
            generator=torch.Generator().manual_seed(42))
        vocab = read(vocab_path)['vocab']
        id_to_gloss = {v: k for k, v in vocab.items()}
        model = trainer.build_model(config).to(args.device).eval()
        variants = [('anchor', anchor_path, False, comparison['baseline_wer'])]
        for kind, run in comparison['runs'].items():
            path = Path(run['best_trained_checkpoint'])
            variants += [(kind, path, False, run['best_trained_wer']),
                         (kind + '_anchor_bn', path, True, None)]
        input_paths = {anchor_path, index, vocab_path} | {v[1] for v in variants}
        hashes = {str(p): sha256(p) for p in input_paths}
        status['input_sha256'] = hashes
        status['code_sha256'] = {str(p): sha256(p) for p in [Path(__file__),
            ROOT/'src/student_model/evaluate_cslt.py', ROOT/'src/student_model/evaluation/error_analysis.py']}
        records_by_name = {}
        for name, checkpoint_path, swap_bn, expected_wer in variants:
            status['active_variant'] = name
            write(args.output_dir / 'status.json', status)
            print(f'{now()} Evaluating {name}', flush=True)
            state = trainer.checkpoint_state_dict(trainer.load_weights_only_checkpoint(checkpoint_path), checkpoint_path)
            model.load_state_dict(state, strict=True)
            del state
            replaced = replace_batchnorm_statistics(model, anchor_state) if swap_bn else []
            records = []
            metrics = evaluate_model(model, loader, torch.device(args.device), id_to_gloss,
                fp16=False, show_progress=False, decoder=protocol['decoder'],
                decoder_options={'beam_width': protocol['beam_width'], 'token_top_k': protocol['token_top_k']},
                ctc_temperature=protocol['ctc_temperature'], ctc_blank_bias=protocol['ctc_blank_bias'],
                prediction_records=records)
            if len(records) != 1077 or {r['sample_id'] for r in records} != expected_ids:
                raise RuntimeError('Incomplete or duplicate Dev prediction coverage')
            errors = summarize_errors(records)
            if abs(metrics['wer'] - errors['wer']) > 1e-8:
                raise RuntimeError('Edit accounting disagrees with existing WER implementation')
            if expected_wer is not None and abs(metrics['wer'] - expected_wer) > 1e-8:
                raise RuntimeError(f'Reference WER did not reproduce: {name}: {metrics["wer"]} != {expected_wer}')
            result = dict(checkpoint=str(checkpoint_path), bn_source=str(anchor_path) if swap_bn else None,
                          replaced_bn_buffers=replaced, metrics=metrics, errors=errors)
            records_by_name[name] = records
            if name != 'anchor':
                result['paired_vs_anchor'] = compare_predictions(records_by_name['anchor'], records)
            if swap_bn:
                result['paired_vs_original_bn'] = compare_predictions(records_by_name[name.removesuffix('_anchor_bn')], records)
            with (args.output_dir / f'{name}.predictions.jsonl').open('x', encoding='utf-8') as file:
                for row in records:
                    file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            write(args.output_dir / f'{name}.json', result)
            status['variants'][name] = dict(wer=metrics['wer'], substitutions=errors['substitutions'],
                deletions=errors['deletions'], insertions=errors['insertions'],
                exact_sentences=errors['exact_sentences'], delta_anchor_pp=metrics['wer']-comparison['baseline_wer'])
            write(args.output_dir / 'status.json', status)
            print(f'{now()} {name}: {json.dumps(status["variants"][name])}', flush=True)
        if any(sha256(p) != h for p, h in hashes.items()):
            raise RuntimeError('An input changed while evaluating')
        status.update(status='completed', active_variant=None, completed_at_utc=now(),
                      input_hashes_verified=True)
        write(args.output_dir / 'status.json', status)
    except Exception as error:
        status.update(status='failed', error=str(error), failed_at_utc=now())
        write(args.output_dir / 'status.json', status)
        raise


if __name__ == '__main__':
    main()
