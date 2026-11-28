"""Actual CUDA/long-clip preflight for the frozen Task 2 training queue."""
import argparse
import gc
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader
from src.student_model import train_cslt as trainer
from src.student_model.architecture.logit_loss import MultiTaskLoss
from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from scripts.train.run_cslt_task2_experiments import (
    required_sources, sha256, read_json, write_json, CHECKPOINT, INDEX, VOCAB,
    BASELINE_WER, now,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--activation-offload', action='store_true')
    parser.add_argument('--resume-checkpoint', type=Path)
    cli = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA preflight requires the actual training GPU')
    output = cli.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    sources = required_sources(ROOT) | {Path(__file__).relative_to(ROOT).as_posix()}
    hashes = {p: sha256(ROOT / p) for p in sorted(sources)}
    checkpoint_hash = sha256(ROOT / CHECKPOINT)
    input_hashes = {p: sha256(ROOT / p) for p in (INDEX, VOCAB)}
    report = dict(status='running', started_at=now(), source_sha256=hashes,
                  checkpoint_sha256=checkpoint_hash, input_sha256=input_hashes,
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                  activation_offload=cli.activation_offload, probes={})
    write_json(output / 'preflight.json', report)
    try:
        resume_payload = None
        if cli.resume_checkpoint:
            resume_path = cli.resume_checkpoint.resolve()
            resume_payload = torch.load(resume_path, map_location='cpu', weights_only=True)
            report['resume_checkpoint'] = str(resume_path)
            report['resume_checkpoint_sha256'] = sha256(resume_path)
            assert all(torch.isfinite(v).all() for v in resume_payload['model_state_dict'].values())
            for values in resume_payload['optimizer_state_dict']['state'].values():
                assert all(not isinstance(v, torch.Tensor) or torch.isfinite(v).all() for v in values.values())
        # Real CUDA scaler: a deliberately injected overflow must leave weights
        # untouched, back off, then allow the next finite update.
        probe = torch.nn.Parameter(torch.ones(1, device='cuda'))
        probe_optimizer = torch.optim.AdamW([probe], lr=.01)
        probe_scaler = torch.amp.GradScaler('cuda', init_scale=8.)
        probe_scaler.scale(probe.sum()).backward()
        probe.grad.fill_(float('inf'))
        overflow = trainer.step_optimizer_with_grad_scaler(probe_optimizer, probe_scaler, [probe])
        assert overflow['skipped'] and probe.item() == 1 and not probe_optimizer.state
        probe_optimizer.zero_grad(set_to_none=True)
        probe_scaler.scale(probe.sum()).backward()
        finite = trainer.step_optimizer_with_grad_scaler(probe_optimizer, probe_scaler, [probe])
        assert not finite['skipped'] and probe.item() < 1
        report['amp_overflow_recovery'] = dict(status='passed', overflow=overflow, finite=finite)
        del probe, probe_optimizer, probe_scaler
        base = trainer.build_arg_parser().parse_args([
            '--work_dir', str(output), '--eval_interval', '1', '--save_dev_predictions',
            '--fp16', '--num_workers', '0', '--torch_threads', '1'])
        trainer.set_random_seed(42)
        model = trainer.build_model(base).cuda()
        trainer.load_model_checkpoint(model, ROOT / CHECKPOINT)
        state_hash = trainer.model_state_sha256(model)
        dev = CSLTDataset(global_index_path=str(ROOT / INDEX), subset='dev', load_teacher=False)
        vocabulary = {value: key for key, value in read_json(ROOT / VOCAB)['vocab'].items()}
        metrics, _ = trainer.evaluate_training_dev(
            model, DataLoader(dev, batch_size=8, collate_fn=cslt_collate_fn, num_workers=0),
            torch.device('cuda'), vocabulary, base, 0)
        trainer.validate_initial_dev_wer(metrics, BASELINE_WER)
        report['epoch_zero'] = metrics
        if dev.executor:
            dev.executor.shutdown(wait=True)
        del dev
        train = CSLTDataset(global_index_path=str(ROOT / INDEX), subset='train', load_teacher=False)
        # These are the four longest actual train arrays, audited independently.
        ids = ['S005751_P0009_T00', 'S001898_P0005_T00', 'S001861_P0005_T00', 'S005786_P0009_T00']
        long_samples = [train._load_sample(train.sample_ids.index(k)) for k in ids]
        warmup_samples = [train._load_sample(train.sample_ids.index('S003862_P0001_T00'))]
        report['stress_samples'] = [{'sample_id': s['vid'], 'frames': s['joints'].shape[1],
                                     'file_sha256': sha256(ROOT / train.global_index[s['vid']]['skeleton'])}
                                    for s in long_samples]
        recipes = {
            'E0': [],
            'E1': ['--spatial_augment_probability', '.5', '--spatial_augment_rotation_deg', '5',
                   '--spatial_augment_scale_min', '1', '--spatial_augment_scale_max', '1',
                   '--spatial_augment_translation', '0'],
            # Use the longest permitted duration for a conservative memory check.
            'E2_max_duration': ['--temporal_augment_probability', '1', '--temporal_length_min', '1.2',
                                '--temporal_length_max', '1.2'],
            'E3': ['--aux_ctc_weight', '.1', '--aux_ctc_warmup_steps', '2'],
        }
        if resume_payload:
            recipes['E2_resume'] = recipes['E2_max_duration']
        for name, flags in recipes.items():
            args = trainer.build_arg_parser().parse_args(['--fp16', *flags])
            trainer.set_random_seed(42)
            trainer.load_model_checkpoint(model, resume_path if name == 'E2_resume' else ROOT / CHECKPOINT)
            if name == 'E2_resume':
                resume_dev = CSLTDataset(global_index_path=str(ROOT / INDEX), subset='dev', load_teacher=False)
                resume_metrics, _ = trainer.evaluate_training_dev(model,
                    DataLoader(resume_dev, batch_size=8, collate_fn=cslt_collate_fn),
                    torch.device('cuda'), vocabulary, base, resume_payload['epoch'])
                trainer.validate_initial_dev_wer(resume_metrics, resume_payload['dev_metrics']['wer'])
                report['resume_dev'] = resume_metrics
                if resume_dev.executor:
                    resume_dev.executor.shutdown(wait=True)
                del resume_dev
            else:
                assert trainer.model_state_sha256(model) == state_hash
            with torch.random.fork_rng(devices=[]):
                criterion = MultiTaskLoss(aux_ctc_weight=args.aux_ctc_weight).cuda()
            warmup = None
            if args.aux_ctc_weight:
                warmup = trainer.warmup_auxiliary_ctc(model, criterion,
                    DataLoader(warmup_samples, batch_size=1, collate_fn=cslt_collate_fn,
                               generator=torch.Generator().manual_seed(42)), torch.device('cuda'), args)
            model.train()
            transform = trainer.build_training_transform(args)
            samples = [transform(s) if transform else s for s in long_samples]
            batch = cslt_collate_fn(samples)
            joints, bones, motion, lengths, gloss, gloss_lengths, *_ = trainer.prepare_input(
                batch, torch.device('cuda'), 'hand42', load_teacher_logits=False, load_hand_teacher_logits=False)
            optimizer = trainer.build_optimizer(model, 'adamw', 1e-5, .5, 1e-4,
                                                extra_parameters=criterion.parameters())
            scaler = torch.amp.GradScaler('cuda')
            if name == 'E2_resume':
                optimizer.load_state_dict(resume_payload['optimizer_state_dict'])
                scaler.load_state_dict(resume_payload['scaler_state_dict'])
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            gradients = None
            # Include both live accumulated gradients and initialized Adam state
            # in peak memory; a single fresh backward misses these allocations.
            for update in range(2):
                optimizer.zero_grad(set_to_none=True)
                for microbatch in range(2):
                    with trainer.training_activation_context(cli.activation_offload, torch.device('cuda')):
                        with torch.amp.autocast('cuda'):
                            outputs = model(joints=joints, bones=bones, motion=motion)
                        losses = criterion(outputs['ctc_logits'].float(), None, gloss,
                            (lengths + 3)//4, None, gloss_lengths,
                            branch_features=outputs['branch_features'], input_lengths=lengths)
                    if not all(torch.isfinite(v).all() for v in losses.values()):
                        raise RuntimeError(f'Non-finite losses in {name}')
                    if args.aux_ctc_weight and update == microbatch == 0:
                        gradients = trainer.auxiliary_gradient_diagnostics(losses, outputs['branch_features'], .1)
                    scaler.scale(losses['total'] / 8).backward()
                    loss_values = {k: float(v.detach()) for k, v in losses.items()}
                    del outputs, losses
                parameters = [p for group in optimizer.param_groups for p in group['params']]
                step_report = trainer.step_optimizer_with_grad_scaler(optimizer, scaler, parameters)
                assert not step_report['skipped'], f'Unexpected overflow in normal probe: {name}'
                norm = step_report['gradient_norm']
            torch.cuda.synchronize()
            if not all(torch.isfinite(p).all() for p in parameters):
                raise RuntimeError(f'Non-finite parameters after optimizer step: {name}')
            report['probes'][name] = dict(status='passed', input_frames=lengths.tolist(),
                losses=loss_values, gradient_norm=float(norm), optimizer_updates=2,
                accumulated_microbatches_per_update=2, loss_divisor=8,
                branch_gradient_diagnostics=gradients, warmup=warmup,
                student_parameters=sum(p.numel() for p in model.parameters()),
                training_auxiliary_parameters=sum(p.numel() for p in criterion.parameters()),
                memory=trainer.training_memory_snapshot(torch.device('cuda')))
            write_json(output / 'preflight.json', report)
            print(json.dumps({'probe': name, **report['probes'][name]}), flush=True)
            optimizer.zero_grad(set_to_none=True)
            del optimizer, criterion, parameters, joints, bones, motion, samples, batch
            gc.collect()
            torch.cuda.empty_cache()
        if hashes != {p: sha256(ROOT / p) for p in sorted(sources)}:
            raise RuntimeError('Source changed during preflight')
        if checkpoint_hash != sha256(ROOT / CHECKPOINT) or input_hashes != {p: sha256(ROOT / p) for p in input_hashes}:
            raise RuntimeError('Checkpoint/index/vocabulary changed during preflight')
        if resume_payload and report['resume_checkpoint_sha256'] != sha256(resume_path):
            raise RuntimeError('Resume checkpoint changed during preflight')
        report.update(status='passed', completed_at=now())
    except (Exception, KeyboardInterrupt) as error:
        report.update(status='failed', error=repr(error), failed_at=now())
        raise
    finally:
        write_json(output / 'preflight.json', report)


if __name__ == '__main__':
    main()
