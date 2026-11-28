import itertools

import pytest
import torch

from src.student_model.architecture import logit_loss as losses


def objective(**kwargs):
    return losses.CTCGlossKDLoss(torch.arange(4), student_num_classes=4,
                                 teacher_blank=3, temperature=1.0, **kwargs)


def peaks(tokens):
    x = torch.full((1, len(tokens), 4), -8.0)
    for t, token in enumerate(tokens):
        x[0, t, token] = 8.0
    return x


def test_alignment_keeps_repeated_words_as_distinct_positions():
    lp = peaks([3, 1, 3, 1, 3])[0].log_softmax(-1)
    path = losses.ctc_viterbi_states(lp, torch.tensor([1, 1]), 3)
    assert path.tolist() == [0, 1, 2, 3, 4]


def test_alignment_matches_exhaustive_legal_paths():
    torch.manual_seed(11)
    lp = torch.randn(5, 4).log_softmax(-1)
    targets = torch.tensor([1, 2])
    symbols = [3, 1, 3, 2, 3]
    scores = []
    for path in itertools.product(range(5), repeat=5):
        if path[0] not in (0, 1) or path[-1] not in (3, 4):
            continue
        valid = all(b == a or b == a + 1 or
                    (b == a + 2 and b % 2 == 1 and symbols[b] != symbols[a])
                    for a, b in zip(path, path[1:]))
        if valid:
            scores.append(sum(lp[t, symbols[s]].item() for t, s in enumerate(path)))
    actual = losses.ctc_viterbi_states(lp, targets, 3)
    score = sum(lp[t, symbols[s]].item() for t, s in enumerate(actual.tolist()))
    assert score == pytest.approx(max(scores), abs=1e-6)


def test_impossible_repeat_alignment_is_skipped():
    assert losses.ctc_viterbi_states(torch.zeros(2, 4), torch.tensor([1, 1]), 3) is None


def test_gloss_kd_tolerates_different_lengths_and_emission_times():
    teacher = peaks([3, 1, 3, 2, 3]).requires_grad_()
    student = peaks([3, 3, 1, 1, 3, 3, 2, 3]).requires_grad_()
    loss = objective()(student, teacher, torch.tensor([8]), torch.tensor([5]),
                       torch.tensor([[1, 2]]), torch.tensor([2]))
    assert loss.item() == pytest.approx(0.0, abs=1e-5)
    loss.backward()
    assert torch.isfinite(student.grad).all()
    assert teacher.grad is None


def test_reversed_word_order_cannot_be_matched_away():
    kd = objective(min_confidence=0.0)
    teacher = peaks([3, 1, 3, 2, 3])
    good = peaks([3, 1, 3, 2, 3])
    reversed_student = peaks([3, 2, 3, 1, 3]).requires_grad_()
    args = (torch.tensor([5]), torch.tensor([5]), torch.tensor([[1, 2]]), torch.tensor([2]))
    # Forced alignment may use a blank-dominant frame (uniform non-blank
    # posterior), but it cannot obtain the zero loss of out-of-order matching.
    assert kd(reversed_student, teacher, *args).item() > kd(good, teacher, *args).item() + 0.1


def test_low_confidence_teacher_has_zero_kd_with_valid_gradient():
    student = peaks([3, 1, 3]).requires_grad_()
    teacher = peaks([3, 3, 3])
    kd = objective(min_confidence=0.1)
    loss = kd(student, teacher, torch.tensor([3]), torch.tensor([3]),
              torch.tensor([[1]]), torch.tensor([1]))
    assert loss.item() == 0.0
    assert kd.last_diagnostics['accepted_tokens'] == 0
    assert kd.last_diagnostics['low_confidence_tokens'] == 1
    loss.backward()
    assert torch.equal(student.grad, torch.zeros_like(student))


def test_padding_never_affects_alignment_or_loss():
    student = peaks([3, 1, 3, 2, 3]).requires_grad_()
    teacher = peaks([3, 1, 3])
    kd = objective()
    args = (torch.tensor([3]), torch.tensor([3]), torch.tensor([[1, 999]]), torch.tensor([1]))
    value = kd(student, torch.cat([teacher, peaks([2, 2])], dim=1), *args)
    assert value.item() == pytest.approx(0.0, abs=1e-6)
    value.backward()
    assert torch.equal(student.grad[:, 3:], torch.zeros_like(student.grad[:, 3:]))


def test_non_identity_class_map_and_blank_are_respected():
    teacher = peaks([3, 1, 3, 2, 3])
    mapping = torch.tensor([2, 0, 3, 1])
    student = torch.empty_like(teacher)
    student[..., mapping] = teacher
    kd = losses.CTCGlossKDLoss(mapping, student_num_classes=4, teacher_blank=3)
    value = kd(student, teacher, torch.tensor([5]), torch.tensor([5]),
               torch.tensor([[0, 3]]), torch.tensor([2]))
    assert value.item() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize('value', [-0.1, 1.1, float('nan')])
def test_confidence_threshold_is_validated(value):
    with pytest.raises(ValueError, match='min_confidence'):
        objective(min_confidence=value)


def test_multitask_gloss_kd_retains_ground_truth_ctc_and_teacher_detach():
    student = peaks([3, 1, 3, 2, 3]).requires_grad_()
    teacher = (peaks([3, 1, 3, 2, 3]) * 0.5).requires_grad_()
    kd = losses.MultiTaskLoss(kd_type='ctc_gloss', kd_weight=0.1,
        teacher_to_student_map=torch.arange(4), student_num_classes=4,
        ctc_blank=3, teacher_blank=3)
    result = kd(student, teacher, torch.tensor([[1, 2]]), torch.tensor([5]),
                torch.tensor([5]), torch.tensor([2]))
    assert torch.allclose(result['total'], result['ctc'] + 0.1 * result['kd'])
    result['total'].backward()
    assert torch.isfinite(student.grad).all()
    assert teacher.grad is None
