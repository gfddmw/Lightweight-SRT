"""Contracts for opt-in, current-student MWER training."""
import builtins

import pytest
import torch

from src.student_model import train_cslt


def args(*extra):
    return train_cslt.build_arg_parser().parse_args(list(extra))


def test_mwer_defaults_are_opt_in():
    parsed = args()
    assert parsed.mwer_weight == 0.0
    assert parsed.mwer_beam_width == 8
    assert parsed.mwer_token_top_k == 12
    train_cslt.validate_args(parsed)
    assert train_cslt.mwer_training_config(parsed)['weight'] == 0.0


@pytest.mark.parametrize('option,value', [
    ('--mwer_weight', '-.1'), ('--mwer_weight', 'nan'), ('--mwer_weight', 'inf'),
    ('--mwer_beam_width', '0'), ('--mwer_token_top_k', '-1'),
])
def test_mwer_cli_rejects_invalid_settings(option, value):
    with pytest.raises(ValueError, match='mwer'):
        train_cslt.validate_args(args(option, value))


@pytest.mark.parametrize('field', ['mwer_beam_width', 'mwer_token_top_k'])
@pytest.mark.parametrize('value', [True, 2.5])
def test_mwer_requires_integer_decoder_bounds(field, value):
    parsed = args()
    setattr(parsed, field, value)
    with pytest.raises(ValueError, match='mwer'):
        train_cslt.validate_args(parsed)


def test_mwer_accepts_existing_sequence_kd_local_gloss_recipe():
    train_cslt.validate_args(args('--mwer_weight', '.02', '--kd_type', 'ctc_sequence',
                                 '--sequence_kd_cache', 'train.json', '--kd_weight', '.1',
                                 '--ctc_normalization', 'token', '--local_gloss_weight', '.05'))


@pytest.mark.parametrize('extra,match', [
    (['--skeleton_layout', 'holistic77'], 'hand42'),
    (['--ce_weight', '.1'], 'CE'),
])
def test_mwer_enabled_rejects_unsupported_model_or_translation(extra, match):
    with pytest.raises(ValueError, match=match):
        train_cslt.validate_args(args('--mwer_weight', '.02', *extra))


@pytest.mark.parametrize('change', [
    {'mwer_weight': 0.0}, {'mwer_weight': .03},
    {'mwer_beam_width': 4}, {'mwer_token_top_k': 6},
])
def test_resume_rejects_mwer_objective_changes(change):
    parsed = args('--mwer_weight', '.02')
    metadata = {'mwer_training_config': train_cslt.mwer_training_config(parsed)}
    for field, value in change.items():
        setattr(parsed, field, value)
    with pytest.raises(ValueError, match='MWER'):
        train_cslt.validate_resume_objective({'run_metadata': metadata}, 'legacy', None, parsed)


def test_legacy_resume_only_accepts_disabled_mwer():
    train_cslt.validate_resume_objective({}, 'legacy', None, args())
    with pytest.raises(ValueError, match='MWER'):
        train_cslt.validate_resume_objective({}, 'legacy', None, args('--mwer_weight', '.02'))
    enabled = args('--mwer_weight', '.02')
    metadata = {'mwer_training_config': train_cslt.mwer_training_config(enabled)}
    train_cslt.validate_resume_objective({'run_metadata': metadata}, 'legacy', None, enabled)


def test_disabled_mwer_never_imports_or_decodes(monkeypatch):
    original_import = builtins.__import__

    def forbid_mwer(name, *values, **kwargs):
        assert 'ctc_mwer' not in name
        return original_import(name, *values, **kwargs)

    def forbidden(*values, **kwargs):
        raise AssertionError('disabled MWER must not decode')

    monkeypatch.setattr(builtins, '__import__', forbid_mwer)
    assert train_cslt.build_mwer_criterion(args()) is None
    loss, diagnostics = train_cslt.compute_mwer_training_loss(
        None, None, None, None, weight=0.0, candidate_generator=forbidden)
    assert loss is None and diagnostics == {}


def test_helper_uses_detached_current_logits_and_valid_stride4_lengths():
    logits = torch.randn(2, 6, 4, requires_grad=True)
    ids, lengths = torch.tensor([[1], [2]]), torch.tensor([1, 1])
    calls = []
    rows = [{'hypotheses': [[1], [2]]}, {'hypotheses': [[2], []]}]

    def candidates(value, output_lengths, **kwargs):
        assert not value.requires_grad
        assert value.data_ptr() == logits.data_ptr()
        assert output_lengths.tolist() == [4, 3]
        calls.append(kwargs)
        return rows

    class Objective:
        last_diagnostics = {'total_samples': 2, 'finite_samples': 2}

        def __call__(self, value, output_lengths, candidate_rows, gloss_ids, gloss_lengths):
            assert value is logits and value.requires_grad
            assert output_lengths.tolist() == [4, 3]
            assert candidate_rows is rows and gloss_ids is ids and gloss_lengths is lengths
            return value[0, :4, 1].mean() - value[1, :3, 2].mean()

    loss, diagnostics = train_cslt.compute_mwer_training_loss(
        logits, torch.tensor([13, 9]), ids, lengths, weight=.02,
        criterion=Objective(), candidate_generator=candidates,
        beam_width=3, token_top_k=4, blank=3)
    assert calls == [{'blank': 3, 'beam_width': 3, 'token_top_k': 4}]
    assert diagnostics == {'total_samples': 2, 'finite_samples': 2}
    (.02 * loss).backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    assert logits.grad[0, 4:].count_nonzero() == 0
    assert logits.grad[1, 3:].count_nonzero() == 0


@pytest.mark.parametrize('value', [float('nan'), float('inf')])
def test_mwer_helper_rejects_nonfinite_objective(value):
    class Objective:
        last_diagnostics = {}

        def __call__(self, *values):
            return torch.tensor(value)

    with pytest.raises(RuntimeError, match='MWER'):
        train_cslt.compute_mwer_training_loss(
            torch.randn(1, 2, 4), torch.tensor([8]), torch.tensor([[1]]),
            torch.tensor([1]), weight=.02, criterion=Objective(),
            candidate_generator=lambda *values, **kwargs: [{'hypotheses': [[1]]}])


@pytest.mark.parametrize('mwer_weight', [0.0, .02])
def test_training_loop_adds_mwer_before_backward_and_persists_metrics(tmp_path, monkeypatch, mwer_weight):
    import json
    import numpy as np

    class TinyStudent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(1, 2)
            self.head = torch.nn.Linear(2, 2005)

        def forward(self, joints, bones, motion):
            time = (joints.size(2) - 1) // 4 + 1
            return {'ctc_logits': self.head(self.encoder(joints.new_ones(joints.size(0), time, 1)))}

    index = {}
    for vid, frames, token in [('a', 13, 1), ('b', 9, 2)]:
        skeleton = tmp_path / f'{vid}.npy'
        np.save(skeleton, np.zeros((frames, 42, 9), dtype=np.float32))
        index[vid] = dict(subset='train', skeleton=str(skeleton), gloss_ids=[token],
                          sentence_ids_word=[1], sentence_ids_char=[1])
    index_path = tmp_path / 'index.json'
    index_path.write_text(json.dumps(index))
    vocab = tmp_path / 'vocab.json'
    vocab.write_text(json.dumps({'vocab': {'a': 1, 'b': 2}}))
    calls = []

    class Objective(torch.nn.Module):
        last_diagnostics = {'total_samples': 2, 'finite_samples': 2}

    def helper(logits, raw_lengths, ids, gt_lengths, **kwargs):
        assert logits.requires_grad and logits.dtype == torch.float32
        assert sorted(raw_lengths.tolist()) == [9, 13]
        assert kwargs['weight'] == .02 and kwargs['beam_width'] == 3 and kwargs['token_top_k'] == 4
        logits.retain_grad()
        calls.append(logits)
        # Nonzero gradient independent of the CTC objective.
        return logits[:, :, 1].mean() + 10, {'total_samples': 2, 'finite_samples': 2}

    monkeypatch.setattr(train_cslt, 'build_model', lambda parsed: TinyStudent())
    monkeypatch.setattr(train_cslt, 'build_mwer_criterion', lambda parsed: Objective() if parsed.mwer_weight else None)
    monkeypatch.setattr(train_cslt, 'compute_mwer_training_loss', helper)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    run = tmp_path / 'run'
    train_cslt.main(['--global_index_path', str(index_path), '--student_gloss_vocab_path', str(vocab),
                     '--work_dir', str(run), '--batch_size', '2', '--num_workers', '0',
                     '--accumulation_steps', '1', '--torch_threads', '1', '--epochs', '1',
                     '--eval_interval', '0', '--mwer_weight', str(mwer_weight),
                     '--mwer_beam_width', '3', '--mwer_token_top_k', '4'])
    saved = torch.load(next(run.glob('epoch_1_*.pt')), weights_only=True)
    if mwer_weight == 0:
        assert not calls
        assert saved['loss'] == saved['ctc_loss']
        assert saved['mwer_loss'] == 0 and saved['mwer_diagnostics'] == {}
        assert not (run / 'mwer_batches.jsonl').exists()
        assert not (run / 'mwer_metrics_epoch_1.json').exists()
        return
    assert len(calls) == 1 and calls[0].grad is not None
    assert saved['mwer_loss'] > 0
    assert saved['loss'] == pytest.approx(saved['ctc_loss'] + .02 * saved['mwer_loss'])
    assert saved['mwer_diagnostics'] == {'total_samples': 2, 'finite_samples': 2}
    assert saved['mwer_training_config']['weight'] == .02
    assert saved['run_metadata']['mwer_training_config'] == saved['mwer_training_config']
    batches = [json.loads(line) for line in (run / 'mwer_batches.jsonl').read_text().splitlines()]
    assert batches[0]['batch'] == 1 and batches[0]['mwer_loss'] == saved['mwer_loss']
    epoch = json.loads((run / 'mwer_metrics_epoch_1.json').read_text())
    assert epoch['mwer_loss'] == saved['mwer_loss']
    assert epoch['mwer_diagnostics'] == saved['mwer_diagnostics']


def test_helper_real_candidate_search_and_objective_have_finite_padding_free_gradients():
    from src.student_model.architecture.ctc_mwer import CTCMWERLoss

    torch.manual_seed(6)
    logits = torch.randn(2, 5, 4, requires_grad=True)
    loss, diagnostics = train_cslt.compute_mwer_training_loss(
        logits, torch.tensor([13, 9]), torch.tensor([[1], [2]]), torch.tensor([1, 1]),
        weight=.02, criterion=CTCMWERLoss(blank=3, num_classes=4),
        beam_width=4, token_top_k=3, blank=3)
    assert diagnostics['total_samples'] == 2
    assert diagnostics['risk_varied_samples'] > 0
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    assert logits.grad[0, 4:].count_nonzero() == 0
    assert logits.grad[1, 3:].count_nonzero() == 0
