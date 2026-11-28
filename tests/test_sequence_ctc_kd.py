"""Exact N-best sequence KD, checked against exhaustive tiny CTC paths."""

import importlib
import itertools
import math

import pytest
import torch


MODULE = "src.student_model.architecture.sequence_ctc_kd"


def objective(blank=2, num_classes=3):
    assert importlib.util.find_spec(MODULE) is not None, "N-best CTC KD implementation missing"
    return importlib.import_module(MODULE).NBestCTCKDLoss(blank=blank, num_classes=num_classes)


def collapse(path, blank):
    return [token for i, token in enumerate(path)
            if token != blank and (i == 0 or token != path[i - 1])]


def exact_nll(logits, hypothesis, blank=2):
    """Independent exhaustive sum over paths, without the CTC implementation."""
    probs = logits.double().softmax(-1)
    total = probs.new_zeros(())
    for path in itertools.product(range(probs.shape[-1]), repeat=probs.shape[0]):
        if collapse(path, blank) == hypothesis:
            total = total + torch.stack([probs[t, token] for t, token in enumerate(path)]).prod()
    return -total.log()


def rows(hypotheses=None, scores=None):
    return [{"hypotheses": [[0], [1]] if hypotheses is None else hypotheses,
             "teacher_log_probs": [-0.2, -1.7] if scores is None else scores}]


@pytest.mark.parametrize("hypothesis", [[0], [0, 1], [0, 0], []])
def test_ctc_sequence_probability_matches_all_paths_including_blank_and_repeat(hypothesis):
    logits = torch.tensor([[[0.2, -0.1, 0.4], [0.5, 0.3, -0.2], [-0.7, 0.2, 0.8]]])
    actual = objective()(logits, torch.tensor([3]), rows([hypothesis], [-0.3]), torch.tensor([2]))
    assert actual.item() == pytest.approx(exact_nll(logits[0], hypothesis).item() / 2, abs=1e-6)


def test_teacher_weighted_exact_nll_uses_total_gt_tokens():
    logits = torch.tensor([[[0.3, -0.2, 0.1], [0.6, 0.2, -0.4], [0.1, 0.8, 0.3]],
                           [[-0.3, 0.5, 0.4], [0.2, 0.7, -0.3], [0.6, 0.1, 0.2]]])
    candidate_rows = rows() + rows([[1], [0, 1]], [-1.2, -0.4])
    expected = 0.0
    for batch, row in enumerate(candidate_rows):
        q = torch.tensor(row['teacher_log_probs']).softmax(0)
        expected += sum(float(q[k]) * exact_nll(logits[batch], hypothesis).item()
                        for k, hypothesis in enumerate(row['hypotheses']))
    kd = objective()
    actual = kd(logits, torch.tensor([3, 3]), candidate_rows, torch.tensor([1, 2]))
    assert actual.item() == pytest.approx(expected / 3, abs=1e-6)
    assert kd.last_diagnostics['total_samples'] == 2
    assert kd.last_diagnostics['accepted_candidates'] == 4
    assert kd.last_diagnostics['filtered_candidates'] == 0
    assert kd.last_diagnostics['gt_tokens'] == 3
    assert 0 < kd.last_diagnostics['candidate_entropy'] < math.log(2)


def test_preferred_transcript_lowers_loss_and_supplies_finite_nonzero_gradient():
    kd = objective()
    candidates = rows([[0], [1]], [-0.01, -8.0])
    good = torch.tensor([[[5., -4., 0.], [0., -4., 5.]]])
    wrong = torch.tensor([[[-4., 5., 0.], [-4., 0., 5.]]], requires_grad=True)
    args = (torch.tensor([2]), candidates, torch.tensor([1]))
    assert kd(good, *args).item() < kd(wrong, *args).item()
    kd(wrong, *args).backward()
    assert torch.isfinite(wrong.grad).all()
    assert wrong.grad.abs().sum() > 0


def test_padded_tail_does_not_enter_ctc_probability_or_gradients():
    logits = torch.tensor([[[0.5, 0.1, -0.3], [0.2, 0.3, 0.8], [100., -100., 30.]]], requires_grad=True)
    kd = objective()
    args = (torch.tensor([2]), rows(), torch.tensor([1]))
    actual = kd(logits, *args)
    assert actual.item() == pytest.approx(kd(logits[:, :2], *args).item(), abs=1e-6)
    actual.backward()
    assert torch.equal(logits.grad[:, 2:], torch.zeros_like(logits.grad[:, 2:]))


def test_sequence_targets_need_no_teacher_student_frame_correspondence():
    teacher_logits = torch.tensor([[0.1, 0.5, 0.2], [0.5, -0.2, 0.4], [0.1, 0.4, -0.1],
                                  [0.7, 0.2, -0.3], [-0.4, 0.1, 0.8]])
    candidates = [[0], [0, 1]]
    scores = [-exact_nll(teacher_logits, h).item() for h in candidates]
    student = torch.tensor([[[0.2, 0.4, -0.1], [-0.3, 0.2, 0.5]]])
    expected = sum(q * exact_nll(student[0], h).item()
                   for q, h in zip(torch.tensor(scores).softmax(0).tolist(), candidates))
    actual = objective()(student, torch.tensor([2]), rows(candidates, scores), torch.tensor([1]))
    assert actual.item() == pytest.approx(expected, abs=1e-6)


def test_impossible_candidates_including_adjacent_repeats_are_filtered_then_renormalized():
    logits = torch.tensor([[[0.4, 0.1, -0.3], [0.2, 0.3, 0.5]]])
    kd = objective()
    actual = kd(logits, torch.tensor([2]),
                rows([[0, 0], [0, 1, 0], [1]], [-0.01, -0.03, -8.0]), torch.tensor([1]))
    assert actual.item() == pytest.approx(exact_nll(logits[0], [1]).item(), abs=1e-6)
    assert kd.last_diagnostics['filtered_candidates'] == 2
    assert kd.last_diagnostics['accepted_candidates'] == 1
    assert kd.last_diagnostics['candidate_entropy'] == pytest.approx(0.0)


def test_teacher_tensor_targets_are_detached():
    logits = torch.zeros(1, 3, 3, requires_grad=True)
    scores = torch.tensor([-0.1, -2.0], requires_grad=True)
    value = objective()(logits, torch.tensor([3]), rows(scores=scores), torch.tensor([1]))
    value.backward()
    assert scores.grad is None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_scalar_teacher_tensor_list_is_detached_before_posterior_normalization():
    logits = torch.zeros(1, 3, 3, requires_grad=True)
    first = torch.tensor(-0.1, requires_grad=True)
    second = torch.tensor(-2.0, requires_grad=True)
    value = objective()(logits, torch.tensor([3]), rows(scores=[first, second]), torch.tensor([1]))
    value.backward()
    assert first.grad is None and second.grad is None
    assert torch.isfinite(logits.grad).all()


def test_multiple_feasible_candidates_renormalize_after_filtering():
    logits = torch.tensor([[[0.4, 0.1, -0.3], [0.2, 0.3, 0.5]]])
    hypotheses = [[0], [0, 0], [1]]
    scores = [-2.0, -0.01, -4.0]
    actual = objective()(logits, torch.tensor([2]), rows(hypotheses, scores), torch.tensor([1]))
    q = torch.tensor([scores[0], scores[2]]).softmax(0)
    expected = sum(float(q[i]) * exact_nll(logits[0], h).item() for i, h in enumerate([[0], [1]]))
    assert actual.item() == pytest.approx(expected, abs=1e-6)


def test_probability_normalization_accepts_tiny_finite_teacher_likelihoods():
    logits = torch.tensor([[[0.4, 0.1, -0.3], [0.2, 0.3, 0.5]]])
    actual = objective()(logits, torch.tensor([2]), rows(scores=[-10000., -10001.]), torch.tensor([1]))
    q = torch.tensor([0., -1.]).softmax(0)
    expected = sum(float(q[i]) * exact_nll(logits[0], h).item() for i, h in enumerate([[0], [1]]))
    assert actual.item() == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize('hypotheses,scores,match', [
    ([[0, 0]], [-0.1], 'feasible'),
    ([], [], 'candidate'),
    ([[0], [0]], [-0.1, -0.2], 'duplicate'),
    ([[2]], [-0.1], 'non-blank'),
    ([[-1]], [-0.1], 'non-blank'),
    ([[3]], [-0.1], 'non-blank'),
    ([[0.0]], [-0.1], 'integer'),
    ([[True]], [-0.1], 'integer'),
    ([[0]], [float('nan')], 'finite'),
    ([[0]], [float('inf')], 'finite'),
    ([[0]], [float('-inf')], 'finite'),
    ([[0]], [0.1], 'log.probabilit'),
    ([[0]], [], 'same'),
])
def test_invalid_candidate_data_is_rejected(hypotheses, scores, match):
    with pytest.raises(ValueError, match=match):
        objective()(torch.zeros(1, 2, 3), torch.tensor([2]), rows(hypotheses, scores), torch.tensor([1]))


@pytest.mark.parametrize('student_lengths,gloss_lengths,match', [
    (torch.tensor([0]), torch.tensor([1]), 'student_lengths'),
    (torch.tensor([4]), torch.tensor([1]), 'student_lengths'),
    (torch.tensor([2.]), torch.tensor([1]), 'integer'),
    (torch.tensor([2]), torch.tensor([-1]), 'gloss_lengths'),
    (torch.tensor([2]), torch.tensor([0]), 'positive'),
    (torch.tensor([2]), torch.tensor([1.]), 'integer'),
    (torch.tensor([[2]]), torch.tensor([1]), r'\[B\]'),
    (torch.tensor([2]), torch.tensor([[1]]), r'\[B\]'),
])
def test_invalid_lengths_are_rejected(student_lengths, gloss_lengths, match):
    with pytest.raises(ValueError, match=match):
        objective()(torch.zeros(1, 3, 3), student_lengths, rows(), gloss_lengths)


@pytest.mark.parametrize('logits,match', [
    (torch.zeros(1, 3), r'\[B,T,C\]'),
    (torch.zeros(0, 3, 3), 'non.empty'),
    (torch.zeros(1, 0, 3), 'non.empty'),
    (torch.zeros(1, 3, 4), 'num_classes'),
    (torch.zeros(1, 3, 3, dtype=torch.int64), 'floating'),
    (torch.full((1, 3, 3), float('nan')), 'finite'),
    (torch.full((1, 3, 3), float('inf')), 'finite'),
])
def test_invalid_logits_are_rejected(logits, match):
    with pytest.raises(ValueError, match=match):
        objective()(logits, torch.tensor([3]), rows(), torch.tensor([1]))


def test_candidate_rows_must_match_batch_and_contain_required_fields():
    kd = objective()
    for malformed in ([], {}, [{'hypotheses': [[0]]}], [None]):
        with pytest.raises(ValueError, match='candidate_rows|hypotheses|teacher_log_probs'):
            kd(torch.zeros(1, 3, 3), torch.tensor([3]), malformed, torch.tensor([1]))


@pytest.mark.parametrize('blank,num_classes', [(-1, 3), (3, 3), (0, 1), (1.2, 3)])
def test_constructor_rejects_invalid_vocabulary(blank, num_classes):
    with pytest.raises(ValueError):
        objective(blank, num_classes)


def test_empty_gt_sample_is_allowed_when_batch_has_positive_total_tokens():
    logits = torch.zeros(2, 2, 3)
    kd = objective()
    actual = kd(logits, torch.tensor([2, 2]), rows([[]], [-0.4]) + rows([[0]], [-0.1]), torch.tensor([0, 1]))
    expected = exact_nll(logits[0], []).item() + exact_nll(logits[1], [0]).item()
    assert actual.item() == pytest.approx(expected, abs=1e-6)


def test_loss_is_fp32_inside_cpu_autocast_with_bfloat16_logits():
    logits = torch.zeros(1, 3, 3, dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        value = objective()(logits, torch.tensor([3]), rows(), torch.tensor([1]))
    assert value.dtype == torch.float32
    value.backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_cuda_backward_keeps_student_gradient_and_fp32():
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        logits = torch.zeros(1, 3, 3, device='cuda', dtype=torch.float16, requires_grad=True)
        kd = objective()
        with torch.autocast('cuda', dtype=torch.float16):
            value = kd(logits, torch.tensor([3]), rows(), torch.tensor([1]))
        assert value.device.type == 'cuda'
        assert value.dtype == torch.float32
        value.backward()
        assert torch.isfinite(logits.grad).all()
        assert logits.grad.abs().sum() > 0
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_cuda_strict_determinism_provides_actionable_error():
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        logits = torch.zeros(1, 3, 3, device='cuda', requires_grad=True)
        with pytest.raises(RuntimeError, match='CUDA CTC backward.*CPU'):
            objective()(logits, torch.tensor([3]), rows(), torch.tensor([1]))
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_empty_hypothesis_has_finite_native_cuda_backward():
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        logits = torch.zeros(1, 3, 3, device='cuda', requires_grad=True)
        actual = objective()(logits, torch.tensor([3]), rows([[]], [-0.1]), torch.tensor([1]))
        assert actual.item() == pytest.approx(3 * math.log(3), abs=1e-6)
        actual.backward()
        assert torch.isfinite(logits.grad).all()
        assert logits.grad.abs().sum() > 0
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)
