"""Training-only MWER checked against exhaustive, full-vocabulary CTC paths."""

import importlib
import itertools

import pytest
import torch


MODULE = 'src.student_model.architecture.ctc_mwer'


def module():
    assert importlib.util.find_spec(MODULE) is not None, 'CTC MWER implementation missing'
    return importlib.import_module(MODULE)


def objective():
    return module().CTCMWERLoss(blank=2, num_classes=3)


def rows(hypotheses=None):
    return [{'hypotheses': [[0], [1]] if hypotheses is None else hypotheses}]


def exact_probability(logits, hypothesis, blank=2):
    probs = logits.double().softmax(-1)
    total = probs.new_zeros(())
    for path in itertools.product(range(probs.shape[-1]), repeat=probs.shape[0]):
        collapsed = [token for t, token in enumerate(path)
                     if token != blank and (t == 0 or token != path[t - 1])]
        if collapsed == hypothesis:
            total = total + torch.stack([probs[t, token] for t, token in enumerate(path)]).prod()
    return total


def test_exact_full_vocabulary_ctc_posterior_matches_exhaustive_paths_and_gradients():
    logits = torch.tensor([[[0.2, -0.1, 0.4], [0.5, 0.3, -0.2], [-0.7, 0.2, 0.8]]],
                          requires_grad=True)
    hypotheses = [[], [0], [0, 0], [0, 1], [1]]
    risks = torch.tensor([2., 1., 0., 1., 2.], dtype=torch.float64)
    probabilities = torch.stack([exact_probability(logits[0], h) for h in hypotheses])
    q = probabilities / probabilities.sum()
    expected = (q * (risks - risks.mean())).sum() / 2
    criterion = objective()
    actual = criterion(logits, torch.tensor([3]), rows(hypotheses),
                       torch.tensor([[0, 0]]), torch.tensor([2]))
    assert actual.item() == pytest.approx(expected.item(), abs=1e-6)
    expected_gradient, = torch.autograd.grad(expected, logits, retain_graph=True)
    actual.backward()
    torch.testing.assert_close(logits.grad, expected_gradient, atol=1e-6, rtol=1e-5)
    diagnostics = criterion.last_diagnostics
    assert diagnostics['expected_errors'] == pytest.approx((q * risks).sum().item(), abs=1e-6)
    assert diagnostics['entropy_sum'] == pytest.approx(-(q * q.log()).sum().item(), abs=1e-6)
    assert diagnostics['risk_varied_samples'] == 1
    assert diagnostics['gt_tokens'] == 2


def test_gradient_descent_lowers_bad_candidate_relative_probability():
    logits = torch.tensor([[[0.2, 0.4, -0.1], [0.1, 0.3, 0.5]]], requires_grad=True)
    value = objective()(logits, torch.tensor([2]), rows(), torch.tensor([[0]]), torch.tensor([1]))
    value.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    updated = logits.detach() - 0.1 * logits.grad
    def bad_ratio(value):
        return exact_probability(value[0], [1]) / exact_probability(value[0], [0])
    assert bad_ratio(updated) < bad_ratio(logits.detach())


def test_equal_risk_has_exact_zero_loss_and_gradient():
    logits = torch.randn(1, 3, 3, requires_grad=True)
    criterion = objective()
    value = criterion(logits, torch.tensor([3]), rows([[1], []]),
                      torch.tensor([[0]]), torch.tensor([1]))
    assert value.item() == 0.0
    value.backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))
    assert criterion.last_diagnostics['risk_varied_samples'] == 0


def test_negative_centered_loss_is_valid_and_finite():
    logits = torch.tensor([[[5., -5., -2.]]], requires_grad=True)
    value = objective()(logits, torch.tensor([1]), rows(), torch.tensor([[0]]), torch.tensor([1]))
    assert torch.isfinite(value) and value.item() < 0
    value.backward()
    assert torch.isfinite(logits.grad).all()


def test_repeated_infeasible_candidates_are_filtered_and_posterior_renormalized():
    logits = torch.tensor([[[0.4, 0.1, -0.3], [0.2, 0.3, 0.5]]], requires_grad=True)
    criterion = objective()
    actual = criterion(logits, torch.tensor([2]), rows([[0], [0, 0], [1], [0, 1, 0]]),
                       torch.tensor([[0]]), torch.tensor([1]))
    expected = objective()(logits, torch.tensor([2]), rows(), torch.tensor([[0]]), torch.tensor([1]))
    torch.testing.assert_close(actual, expected)
    assert criterion.last_diagnostics['total_candidates'] == 4
    assert criterion.last_diagnostics['accepted_candidates'] == 2
    assert criterion.last_diagnostics['filtered_candidates'] == 2


def test_padded_logits_and_gt_tokens_do_not_change_loss_or_gradients():
    logits = torch.tensor([[[0.4, 0.1, -0.3], [0.2, 0.3, 0.5], [100., -100., 30.]]],
                          requires_grad=True)
    args = (torch.tensor([2]), rows(), torch.tensor([[0, -100, 999]]), torch.tensor([1]))
    actual = objective()(logits, *args)
    expected = objective()(logits[:, :2], *args)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.equal(logits.grad[:, 2:], torch.zeros_like(logits.grad[:, 2:]))


def test_batch_normalization_uses_total_gt_tokens_and_allows_empty_gt_sample():
    logits = torch.tensor([[[0.3, -0.2, 0.1], [0.6, 0.2, -0.4]],
                           [[-0.3, 0.5, 0.4], [0.2, 0.7, -0.3]]])
    criterion = objective()
    actual = criterion(logits, torch.tensor([2, 2]), rows([[], [0]]) + rows(),
                       torch.tensor([[999, 999], [0, 0]]), torch.tensor([0, 2]))
    expected = 0.
    for b, (hypotheses, risks) in enumerate([([[], [0]], [0., 1.]), ([[0], [1]], [1., 2.])]):
        p = torch.stack([exact_probability(logits[b], h) for h in hypotheses])
        q = p / p.sum()
        r = torch.tensor(risks)
        expected += (q * (r - r.mean())).sum().item()
    assert actual.item() == pytest.approx(expected / 2, abs=1e-6)
    assert criterion.last_diagnostics['total_samples'] == 2
    assert criterion.last_diagnostics['gt_tokens'] == 2


def test_loss_runs_in_fp32_inside_autocast_and_has_no_parameters_or_buffers():
    criterion = objective()
    logits = torch.zeros(1, 3, 3, dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        value = criterion(logits, torch.tensor([3]), rows(), torch.tensor([[0]]), torch.tensor([1]))
    assert value.dtype == torch.float32
    value.backward()
    assert torch.isfinite(logits.grad).all()
    assert list(criterion.parameters()) == [] and list(criterion.buffers()) == []


@pytest.mark.parametrize('hypotheses,match', [
    ([[0, 0]], 'feasible'), ([], 'candidate'), ([[0], [0]], 'duplicate'),
    ([[2]], 'non-blank'), ([[-1]], 'non-blank'), ([[3]], 'non-blank'),
    ([[0.0]], 'integer'), ([[True]], 'integer'), ([(0,)], 'list'),
])
def test_invalid_candidates_are_rejected(hypotheses, match):
    with pytest.raises(ValueError, match=match):
        objective()(torch.zeros(1, 2, 3), torch.tensor([2]), rows(hypotheses),
                    torch.tensor([[0]]), torch.tensor([1]))


@pytest.mark.parametrize('logits,match', [
    (torch.zeros(1, 3), r'\[B,T,C\]'), (torch.zeros(0, 3, 3), 'non.empty'),
    (torch.zeros(1, 0, 3), 'non.empty'), (torch.zeros(1, 3, 4), 'num_classes'),
    (torch.zeros(1, 3, 3, dtype=torch.long), 'floating'),
    (torch.full((1, 3, 3), float('nan')), 'finite'),
    (torch.full((1, 3, 3), float('inf')), 'finite'),
])
def test_invalid_logits_are_rejected(logits, match):
    with pytest.raises(ValueError, match=match):
        objective()(logits, torch.tensor([3]), rows(), torch.tensor([[0]]), torch.tensor([1]))


@pytest.mark.parametrize('lengths,gt,gt_lengths,match', [
    (torch.tensor([0]), torch.tensor([[0]]), torch.tensor([1]), 'lengths'),
    (torch.tensor([4]), torch.tensor([[0]]), torch.tensor([1]), 'lengths'),
    (torch.tensor([2.]), torch.tensor([[0]]), torch.tensor([1]), 'integer'),
    (torch.tensor([[2]]), torch.tensor([[0]]), torch.tensor([1]), r'\[B\]'),
    (torch.tensor([2]), torch.tensor([[0]]), torch.tensor([-1]), 'gloss_lengths'),
    (torch.tensor([2]), torch.tensor([[0]]), torch.tensor([2]), 'gloss_lengths'),
    (torch.tensor([2]), torch.tensor([[0]]), torch.tensor([0]), 'positive'),
    (torch.tensor([2]), torch.tensor([[0]]), torch.tensor([1.]), 'integer'),
    (torch.tensor([2]), torch.tensor([0]), torch.tensor([1]), r'\[B,U\]'),
    (torch.tensor([2]), torch.tensor([[0.]]), torch.tensor([1]), 'integer'),
    (torch.tensor([2]), torch.tensor([[2]]), torch.tensor([1]), 'non-blank'),
    (torch.tensor([2]), torch.tensor([[-1]]), torch.tensor([1]), 'non-blank'),
    (torch.tensor([2]), torch.tensor([[3]]), torch.tensor([1]), 'non-blank'),
])
def test_invalid_lengths_and_gt_are_rejected(lengths, gt, gt_lengths, match):
    with pytest.raises(ValueError, match=match):
        objective()(torch.zeros(1, 3, 3), lengths, rows(), gt, gt_lengths)


@pytest.mark.parametrize('candidate_rows', [[], {}, [{}], [None]])
def test_invalid_candidate_rows_are_rejected(candidate_rows):
    with pytest.raises(ValueError, match='candidate_rows|hypotheses'):
        objective()(torch.zeros(1, 3, 3), torch.tensor([3]), candidate_rows,
                    torch.tensor([[0]]), torch.tensor([1]))


@pytest.mark.parametrize('blank,num_classes', [(-1, 3), (3, 3), (0, 1), (1.2, 3), (True, 3), (2, 3.)])
def test_constructor_rejects_invalid_vocabulary(blank, num_classes):
    with pytest.raises(ValueError):
        module().CTCMWERLoss(blank=blank, num_classes=num_classes)


def test_candidate_generation_uses_detached_raw_fp32_valid_logits(monkeypatch):
    implementation = module()
    from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_nbest_decode
    logits = torch.tensor([[[0.4, 0.1, -0.3], [0.2, 0.3, 0.5], [-100., 100., -100.]]],
                          dtype=torch.float64, requires_grad=True)
    calls = []
    def spy(value, **kwargs):
        calls.append((value, kwargs))
        return ctc_prefix_beam_nbest_decode(value, **kwargs)
    monkeypatch.setattr(implementation, 'ctc_prefix_beam_nbest_decode', spy)
    result = implementation.generate_student_candidates(logits, torch.tensor([2]), blank=2,
                                                        beam_width=6, token_top_k=3)
    direct = ctc_prefix_beam_nbest_decode(logits[0, :2].detach().float(), blank_id=2,
                                         beam_width=6, nbest_size=6, token_top_k=3)
    assert result == [{'hypotheses': [item['tokens'] for item in direct]}]
    value, kwargs = calls[0]
    assert value.dtype == torch.float32 and not value.requires_grad
    torch.testing.assert_close(value, logits[0, :2].detach().float())
    assert kwargs == {'blank_id': 2, 'beam_width': 6, 'nbest_size': 6, 'token_top_k': 3}


@pytest.mark.parametrize('kwargs', [{'blank': -1}, {'blank': 3}, {'blank': True},
                                   {'beam_width': 0}, {'beam_width': 2.5},
                                   {'token_top_k': 0}, {'token_top_k': True}])
def test_candidate_generation_rejects_invalid_options(kwargs):
    options = {'blank': 2, **kwargs}
    with pytest.raises(ValueError):
        module().generate_student_candidates(torch.zeros(1, 2, 3), torch.tensor([2]), **options)


@pytest.mark.parametrize('logits', [
    torch.tensor([[[1e100, 0., 0.]]], dtype=torch.float64),
    torch.tensor([[[3e38, -3e38, 0.]]], dtype=torch.float32),
])
def test_candidate_generation_rejects_nonfinite_fp32_conversion_or_log_probabilities(logits):
    with pytest.raises(ValueError, match='finite'):
        module().generate_student_candidates(logits, torch.tensor([1]), blank=2)


@pytest.mark.parametrize('logits', [
    torch.tensor([[[1e100, 0., 0.]]], dtype=torch.float64),
    torch.tensor([[[3e38, -3e38, 0.]]], dtype=torch.float32),
])
def test_loss_rejects_nonfinite_fp32_log_probabilities(logits):
    with pytest.raises(ValueError, match='finite'):
        objective()(logits, torch.tensor([1]), rows(), torch.tensor([[0]]), torch.tensor([1]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_cuda_empty_candidate_backward_is_finite():
    logits = torch.zeros(1, 3, 3, device='cuda', requires_grad=True)
    value = objective()(logits, torch.tensor([3]), rows([[], [0]]),
                        torch.tensor([[0]]), torch.tensor([1]))
    value.backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_cuda_strict_determinism_has_actionable_error():
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        logits = torch.zeros(1, 3, 3, device='cuda', requires_grad=True)
        with pytest.raises(RuntimeError, match='CUDA CTC backward.*CPU'):
            objective()(logits, torch.tensor([3]), rows(), torch.tensor([[0]]), torch.tensor([1]))
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)

