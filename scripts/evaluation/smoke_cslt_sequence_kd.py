"""Actual CUDA/complete-Dev preflight for matched sequence distillation training."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.common.sequence_kd_cache import load_sequence_kd_cache
from src.student_model import train_cslt as trainer
from src.student_model.architecture.logit_loss import MultiTaskLoss
from scripts.train.run_cslt_sequence_experiment import (
    BASELINE_WER, CHECKPOINT, INDEX, VOCAB, now, read, sha256, verify_frozen, write_json,
    required_preflight_sources,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--kd-weight', type=float, default=.1)
    parser.add_argument('--activation-offload', action='store_true')
    parser.add_argument('--batch-size', type=int, choices=(2, 4), default=2)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('Actual CUDA GPU required')
    cache_path = args.cache.resolve()
    if cache_path.is_dir():
        cache_path = cache_path / 'sequence_cache.json'
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'started_at': now(), 'gpu': torch.cuda.get_device_name(0),
              'torch': torch.__version__, 'checkpoint_sha256': sha256(CHECKPOINT),
              'cache_sha256': sha256(cache_path), 'kd_weight': args.kd_weight,
              'cache_path': str(cache_path),
              'activation_offload': args.activation_offload, 'cuda_memory_fraction': .7,
              'batch_size': args.batch_size, 'accumulation_steps': 32 // args.batch_size,
              'probes': {}}
    path = output / 'preflight.json'
    write_json(path, report)
    try:
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.7)
        cache = load_sequence_kd_cache(cache_path, INDEX, VOCAB, require_complete=True)
        hashes = {p: sha256(p) for p in sorted(required_preflight_sources(cache_path))}
        report['frozen_hashes'] = hashes
        base = trainer.build_arg_parser().parse_args([
            '--work_dir', str(output), '--eval_interval', '1', '--save_dev_predictions',
            '--ctc_normalization', 'token', '--fp16', '--num_workers', '0', '--torch_threads', '1'])
        trainer.set_random_seed(42)
        model = trainer.build_model(base)
        trainer.load_model_checkpoint(model, CHECKPOINT)
        model = model.cuda()
        state_hash = trainer.model_state_sha256(model)
        report['initial_model_state_sha256'] = state_hash
        dev = CSLTDataset(global_index_path=str(INDEX), subset='dev', load_teacher=False)
        id_to_gloss = {value: key for key, value in read(VOCAB)['vocab'].items()}
        metrics, _ = trainer.evaluate_training_dev(model,
            DataLoader(dev, batch_size=8, collate_fn=cslt_collate_fn, num_workers=0),
            torch.device('cuda'), id_to_gloss, base, 0)
        trainer.validate_initial_dev_wer(metrics, BASELINE_WER)
        report['epoch_zero'] = metrics
        if dev.executor:
            dev.executor.shutdown(wait=True)
        del dev
        write_json(path, report)
        train = CSLTDataset(global_index_path=str(INDEX), subset='train', load_teacher=False,
                            sequence_candidates=cache['records'])
        # The four known longest actual arrays were independently audited by Task2.
        longest = ['S005751_P0009_T00', 'S001898_P0005_T00', 'S001861_P0005_T00', 'S005786_P0009_T00']
        random_ids = sorted(np.random.default_rng(20261111).choice(sorted(train.sample_ids), 16, replace=False).tolist())
        sample_ids = longest + random_ids
        samples = {key: train._apply_transform(train._load_sample(train.sample_ids.index(key))) for key in sample_ids}
        report['samples'] = {key: {'input_frames': len(value['joints'][0]),
                                   'sha256': sha256(ROOT / train.global_index[key]['skeleton'])}
                             for key, value in samples.items()}
        for name in ('R0', 'R1'):
            trainer.set_random_seed(42)
            trainer.load_model_checkpoint(model, CHECKPOINT)
            assert trainer.model_state_sha256(model) == state_hash
            model.train()
            mode = 'ctc_sequence' if name == 'R1' else 'native_frame'
            criterion = MultiTaskLoss(ctc_weight=1., kd_weight=args.kd_weight if name == 'R1' else 0.,
                                      ctc_normalization='token', kd_type=mode).cuda()
            optimizer = trainer.build_optimizer(model, 'adamw', 1e-5, .5, 1e-4)
            scaler = torch.amp.GradScaler('cuda')
            torch.cuda.reset_peak_memory_stats()
            update_reports, loss_records, gradient_probe = [], [], None
            started = time.perf_counter()
            # Include live accumulated gradients AND initialized Adam state.
            accumulation = 32 // args.batch_size
            for update in range(2):
                optimizer.zero_grad(set_to_none=True)
                for microbatch in range(accumulation):
                    if microbatch < 4 // args.batch_size:
                        chosen = longest[microbatch*args.batch_size:(microbatch+1)*args.batch_size]
                    else:
                        offset = microbatch % (16 // args.batch_size) * args.batch_size
                        chosen = random_ids[offset:offset+args.batch_size]
                    transform = trainer.SkeletonTemporalAugment(probability=1., length_min=1.2,
                                                               length_max=1.2, layout='hand42')
                    batch = cslt_collate_fn([transform(samples[k]) for k in chosen])
                    joints, bones, motion, lengths, gloss, gloss_lengths, *_ = trainer.prepare_input(
                        batch, torch.device('cuda'), 'hand42', load_teacher_logits=False,
                        load_hand_teacher_logits=False)
                    with trainer.training_activation_context(args.activation_offload, torch.device('cuda')):
                        with torch.amp.autocast('cuda', enabled=True):
                            prediction = model(joints=joints, bones=bones, motion=motion)
                        losses = criterion(prediction['ctc_logits'].float(), None, gloss, (lengths+3)//4,
                                           None, gloss_lengths, sequence_candidates=batch['sequence_candidates'])
                        if not all(torch.isfinite(v).all() for v in losses.values()):
                            raise RuntimeError('Nonfinite losses in actual Train probe')
                        if update == 0 and microbatch == 0 and name == 'R1':
                            logits = prediction['ctc_logits']
                            main_grad = torch.autograd.grad(losses['ctc'], logits, retain_graph=True)[0]
                            kd_grad = torch.autograd.grad(losses['kd'], logits, retain_graph=True)[0]
                            main_norm, kd_norm = float(main_grad.float().norm()), float(kd_grad.float().norm())
                            if not main_norm > 0 or not kd_norm > 0:
                                raise RuntimeError('Sequence probe requires nonzero GT and KD gradients')
                            gradient_probe = {'gt_logits_gradient_norm': main_norm,
                                              'kd_logits_gradient_norm': kd_norm,
                                              'weighted_kd_to_gt_ratio': args.kd_weight*kd_norm/main_norm}
                        scaler.scale(losses['total']/accumulation).backward()
                    loss_records.append({key: float(value.detach()) for key, value in losses.items()})
                    del prediction, losses, joints, bones, motion, batch
                parameters = [p for group in optimizer.param_groups for p in group['params']]
                step = trainer.step_optimizer_with_grad_scaler(optimizer, scaler, parameters)
                if step['skipped']:
                    raise RuntimeError('Unexpected overflow during normal preflight update')
                update_reports.append(step)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if trainer.model_state_sha256(model) == state_hash:
                raise RuntimeError('Actual optimizer probe did not change the student')
            report['probes'][name] = {'status': 'passed', 'optimizer_updates': 2,
                                     'microbatches_per_update': accumulation, 'batch_size': args.batch_size,
                                     'elapsed_seconds': elapsed, 'microbatch_mean_seconds': elapsed/(2*accumulation),
                                     'gradient_probe': gradient_probe, 'loss_records': loss_records,
                                     'update_reports': update_reports,
                                     'memory': trainer.training_memory_snapshot(torch.device('cuda')),
                                     'last_kd_diagnostics': criterion.last_kd_diagnostics,
                                     'student_parameters': sum(p.numel() for p in model.parameters())}
            write_json(path, report)
            print(json.dumps({'arm': name, **report['probes'][name]}, ensure_ascii=False), flush=True)
            del optimizer, criterion, scaler, parameters
            model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
        if train.executor:
            train.executor.shutdown(wait=True)
        verify_frozen(hashes)
        report.update(status='passed', completed_at=now())
    except BaseException as error:
        report.update(status='failed', error=repr(error), failed_at=now())
        raise
    finally:
        write_json(path, report)


if __name__ == '__main__':
    main()
