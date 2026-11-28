import pytest
from scripts.train.run_keypoint_source_comparison import build_commands
import copy
import json
import torch
from scripts.train import run_keypoint_source_comparison as runner


def test_source_is_only_arm_difference(tmp_path):
    commands=build_commands(tmp_path,tmp_path/'cache',tmp_path/'init.pt',epochs=60,smoke=False)
    a,b=[list(commands[k]) for k in ['mediapipe','hrnet']]
    for c in [a,b]:
        for flag in ['--work_dir','--skeleton_dir']:c[c.index(flag)+1]='ARM'
        assert c[c.index('--kd_weight')+1]=='0.0'
        assert c[c.index('--eval_ctc_temperature')+1]=='1.0'
        assert c[c.index('--eval_ctc_blank_bias')+1]=='0.0'
        assert c[c.index('--amp_init_scale')+1]=='1024'
        assert '--load_local_gloss_checkpoint' not in c
        assert '--sequence_kd_cache' not in c
    assert a==b


def test_smoke_and_full_recipe_share_learning_rate(tmp_path):
    for smoke in [True,False]:
        c=build_commands(tmp_path,tmp_path/'cache',tmp_path/'init.pt',epochs=60,smoke=smoke)['mediapipe']
        assert c[c.index('--lr')+1]=='0.001'
        assert c[c.index('--load_model_checkpoint')+1]==str(tmp_path/'init.pt')
        assert ('--max_train_batches' in c)==smoke
    with pytest.raises(ValueError):
        build_commands(tmp_path,tmp_path/'cache',tmp_path/'init.pt',epochs=0,smoke=False)


@pytest.mark.parametrize('epochs', [True, 0, 61, 1.5])
def test_invalid_epoch_budget(epochs, tmp_path):
    with pytest.raises(ValueError):
        build_commands(tmp_path, tmp_path/'cache', tmp_path/'init.pt', epochs=epochs)


def test_commands_parse_as_pure_gt_recipe(tmp_path):
    from src.student_model.train_cslt import build_arg_parser, validate_args
    commands = build_commands(tmp_path, tmp_path/'cache', tmp_path/'init.pt', smoke=True)
    args = build_arg_parser().parse_args(commands['mediapipe'][3:])
    validate_args(args)
    assert (args.epochs, args.max_train_batches, args.batch_size, args.accumulation_steps) == (1, 64, 2, 16)
    assert (args.lr_scheduler_patience, args.early_stopping_start_epoch, args.early_stopping_patience) == (3, 20, 10)
    assert args.expected_initial_dev_wer is None
    assert args.require_cuda and args.cuda_memory_fraction == .7
    assert (args.ctc_normalization, args.temporal_adapter, args.skeleton_layout) == ('token', 'legacy', 'hand42')
    assert not any((args.kd_weight, args.hand_kd_weight, args.ce_weight,
                    args.aux_ctc_weight, args.local_gloss_weight, args.mwer_weight,
                    args.spatial_augment_probability))


def test_stress_input_matches_trainer_hand_order_and_padding():
    from src.student_model.evaluate_cslt import prepare_evaluation_input
    clips = []
    for length in (5, 8):
        value = torch.arange(3*length*42, dtype=torch.float32).reshape(3, length, 42)
        clips.append(dict.fromkeys(('joints', 'bones', 'motion'), value) | {'input_length': length})
    streams = runner.prepare_stress_streams(clips, torch.device('cpu'))
    raw = torch.stack([torch.nn.functional.pad(c['joints'], (0, 0, 0, 8-c['input_length'])) for c in clips]).unsqueeze(-1)
    batch = {k: raw for k in ('joints', 'bones', 'motion')}
    batch.update(input_lengths=torch.tensor([5, 8]), gloss_ids=torch.tensor([[1], [2]]), gloss_lengths=torch.tensor([1, 1]))
    expected = prepare_evaluation_input(batch, torch.device('cpu'))
    for position, name in enumerate(('joints', 'bones', 'motion')):
        assert streams[name].shape == (2, 3, 8, 21, 2)
        assert torch.equal(streams[name], expected[position])
    assert torch.count_nonzero(streams['joints'][0, :, 5:]) == 0


def test_initialization_is_raw_random_state_and_rejects_pretrained(tmp_path, monkeypatch):
    def tiny_model():
        torch.manual_seed(42)
        return torch.nn.Linear(3, 2)
    monkeypatch.setattr(runner, 'fresh_model', tiny_model)
    path = tmp_path/'initialization'/'student.pt'
    proof = runner.ensure_initialization(path, create=True)
    assert proof['kind'] == 'random_cpu_initialization' and proof['seed'] == 42
    assert runner.ensure_initialization(path) == proof
    state = torch.load(path, weights_only=True)
    assert set(state) == {'weight', 'bias'}
    state['weight'].add_(1)
    torch.save(state, path)
    with pytest.raises(RuntimeError, match='pretrained'):
        runner.ensure_initialization(path)


def test_initialization_requires_existing_file_for_full_run(tmp_path):
    with pytest.raises(RuntimeError, match='existing smoke initialization'):
        runner.ensure_initialization(tmp_path/'absent'/'student.pt')


def smoke_record():
    identity = {'initialization': {'sha256': 'initial-file', 'model_state_sha256': 'initial-state'},
                'stress_samples': [{'sample_id': 'longest', 'frames': 100}, {'sample_id': 'second', 'frames': 90}]}
    stress = {'status': 'passed', 'sample_ids': ['longest', 'second'], 'original_frames': [100, 90],
              'augmented_frames': [120, 108], 'factor': 1.2, 'amp_init_scale': 1024,
              'accumulation_steps': 16, 'scaled_backward_loss': 0.0625,
              'optimizer_updates': 0, 'loss': 1.0, 'gradient_norm': 2.0, 'peak_allocated_bytes': 100,
              'initialization_sha256': 'initial-file', 'initial_model_state_sha256': 'initial-state'}
    return {'status': 'completed', 'smoke': True, 'identity': identity,
            'runs': {arm: {'status': 'completed', 'update_audit': {'verified': True, 'minimum_optimizer_steps': 4}}
                     for arm in runner.ARMS}, 'stress': {arm: copy.deepcopy(stress) for arm in runner.ARMS}}


def test_full_preflight_requires_both_four_update_longest_stresses():
    record = smoke_record()
    runner.validate_preflight(record, record['identity'])
    broken = copy.deepcopy(record)
    broken['runs']['hrnet']['update_audit']['minimum_optimizer_steps'] = 3
    with pytest.raises(RuntimeError, match='four-update'):
        runner.validate_preflight(broken, record['identity'])
    for field, value in [('sample_ids', ['other', 'second']), ('factor', 1.0),
                         ('gradient_norm', float('nan')), ('optimizer_updates', 1),
                         ('initial_model_state_sha256', 'pretrained')]:
        broken = copy.deepcopy(record)
        broken['stress']['mediapipe'][field] = value
        with pytest.raises(RuntimeError, match='stress proof'):
            runner.validate_preflight(broken, record['identity'])
    with pytest.raises(RuntimeError, match='identical'):
        runner.validate_preflight(record, record['identity'] | {'changed_source': True})


def test_longest_stress_ids_exclude_dev_and_break_ties_stably():
    inputs = {'z': {'subset': 'train', 'input_frames': 10}, 'a': {'subset': 'train', 'input_frames': 10},
              'dev': {'subset': 'dev', 'input_frames': 999}, 'short': {'subset': 'train', 'input_frames': 1}}
    assert runner.longest_train_samples(inputs) == [{'sample_id': 'a', 'frames': 10}, {'sample_id': 'z', 'frames': 10}]


def test_rejects_incomplete_cache_before_payload_access(tmp_path):
    (tmp_path/'manifest.json').write_text(json.dumps({'status': 'building'}), encoding='utf-8')
    with pytest.raises(RuntimeError, match='Completed stable'):
        runner.cache_inventory(tmp_path)


def test_original_index_hash_is_frozen_and_verified(tmp_path):
    canonical, original = tmp_path/'train_dev_index.json', tmp_path/'original.json'
    canonical.write_text('{}', encoding='utf-8')
    original.write_text('{}', encoding='utf-8')
    record = {'status': 'completed', 'artifact_eligible': True, 'source_stability_verified': True,
              'recipe': runner.RECIPE, 'canonical_index': {'path': str(canonical), 'sha256': runner.sha256(canonical)},
              'input_index': {'path': str(original), 'sha256': runner.sha256(original)},
              'source_code': [], 'original_provenance': [], 'samples': {}}
    (tmp_path/'manifest.json').write_text(json.dumps(record), encoding='utf-8')
    original.write_text('{"changed": 1}', encoding='utf-8')
    with pytest.raises(RuntimeError, match='Cache provenance changed'):
        runner.cache_inventory(tmp_path)


def test_smoke_requires_actual_four_steps_no_overflow(tmp_path):
    initial = tmp_path/'initial.pt'
    final = tmp_path/'final.pt'
    torch.save({'weight': torch.tensor([1.0])}, initial)
    checkpoint = {'model_state_dict': {'weight': torch.tensor([2.0])}, 'loss_state_dict': {},
                  'optimizer_state_dict': {'state': {0: {'step': torch.tensor(4.0), 'exp_avg': torch.tensor([.1])}}},
                  'amp_overflow_total': 0}
    torch.save(checkpoint, final)
    assert runner.validate_smoke_checkpoint(final, initial, None)['minimum_optimizer_steps'] == 4
    checkpoint['amp_overflow_total'] = 1
    torch.save(checkpoint, final)
    with pytest.raises(RuntimeError, match='AMP overflow'):
        runner.validate_smoke_checkpoint(final, initial, None)


def test_summary_accepts_actual_selection_schema_keeps_epoch0_and_best_trained(tmp_path):
    initial = tmp_path/'initial.pt'
    torch.save({'weight': torch.tensor([1.0])}, initial)
    work = tmp_path/'run'
    work.mkdir()
    config = {'protocol': 'fixture-full-dev'}
    metadata = {'evaluation_config': config, 'method': 'ctc_only', 'seed': 42,
                'deployment_student_parameters': runner.PARAMETERS, 'training_only_auxiliary_parameters': 0,
                'ctc_normalization': 'token', 'load_model_checkpoint': str(initial), 'resume_checkpoint': None,
                'kd_weight': 0.0, 'hand_kd_weight': 0.0, 'fp16': True,
                'amp_init_scale': 1024.0, 'amp_start_scale': 1024.0, 'batch_size': 2,
                'accumulation_steps': 16, 'torch_threads': 1}
    runner.write_json(work/'run_metadata.json', metadata)
    references = {f's{i}': [1]*(8 if i < 634 else 7) for i in range(1077)}
    metrics = []
    for epoch in (0, 1):
        rows = [{'sample_id': sid, 'reference_ids': labels, 'hypothesis_ids': labels if epoch == 0 else []}
                for sid, labels in references.items()]
        prediction = work/f'dev_predictions_epoch_{epoch}.json'
        runner.write_json(prediction, rows)
        totals = runner.prediction_totals(rows, references)
        report = totals | {'prediction_sha256': runner.sha256(prediction)}
        metrics.append(report)
        runner.write_json(work/f'dev_metrics_epoch_{epoch}.json',
                          {'epoch': epoch, 'ctc': report, 'evaluation_config': config})
    # Mirrors update_best_dev_checkpoint: no best_dev_wer key is stored here.
    torch.save({'epoch': 0, 'model_state_dict': {'weight': torch.tensor([1.0])},
                'dev_metrics': metrics[0], 'evaluation_config': config, 'run_metadata': metadata},
               work/'best_model_by_dev_wer.pt')
    runner.write_json(work/'best_dev_metrics.json', {'epoch': 0, **metrics[0], 'evaluation_config': config})
    torch.save({'epoch': 1, 'model_state_dict': {'weight': torch.tensor([2.0])},
                'loss_state_dict': {}, 'amp_overflow_total': 0,
                'optimizer_state_dict': {'state': {0: {'step': torch.tensor(4.0), 'exp_avg': torch.tensor([.1])}}},
                'dev_metrics': metrics[1], 'evaluation_config': config}, work/'epoch_1_loss_1.0000.pt')
    (work/'train.log').write_text('Epoch 1 completed\n', encoding='utf-8')
    summary = runner.summarize(work, 0, config, references, 60, True, initial)
    assert summary['best_epoch'] == 0 and summary['best_wer'] == 0.0
    assert summary['best_trained']['epoch'] == 1 and summary['best_trained']['wer'] == 100.0
    assert summary['update_audit']['minimum_optimizer_steps'] == 4
    assert runner.sha256(work/'best_trained_model_by_dev_wer.pt') == runner.sha256(work/'epoch_1_loss_1.0000.pt')
    # Corrupting saved predictions cannot be disguised by still-valid metrics.
    (work/'dev_predictions_epoch_0.json').write_text('[]', encoding='utf-8')
    with pytest.raises(RuntimeError, match='prediction/config identity'):
        runner.summarize(work, 0, config, references, 60, True, initial)
