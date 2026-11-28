import importlib

import pytest
import torch

from src.student_model.architecture.logit_loss import MultiTaskLoss


def api():
    name = 'src.student_model.architecture.selective_gloss_kd'
    assert importlib.util.find_spec(name) is not None, 'selective KD implementation is missing'
    return importlib.import_module(name)


def peaks(tokens, strength=8.0):
    x = torch.full((1, len(tokens), 4), -strength, dtype=torch.float32)
    for i, token in enumerate(tokens):
        x[0, i, token] = strength
    return x


def objective(**kwargs):
    return api().SelectiveGlossKDLoss(torch.arange(4), student_num_classes=4,
        teacher_blank=3, temperature=1.0, **kwargs)


@pytest.mark.parametrize('hyp,expected', [
    ([1, 1], [True, True]), ([1], [False, True]),
    ([1, 0, 1], [True, True]), ([2, 2], [False, False]),
    ([], [False, False]),
])
def test_correctness_is_occurrence_edit_alignment(hyp, expected):
    assert api().correct_occurrences([1, 1], hyp) == expected


def test_decode_collapses_before_removing_blank():
    assert api().greedy_tokens(peaks([1, 1, 3, 1, 2, 2])[0], 3) == [1, 1, 2]


def inputs():
    # First word: new teacher correct; second: reference correct;
    # third: both wrong, although force alignment is possible.
    return (peaks([3, 0, 3, 0, 3, 0, 3], 2).requires_grad_(),
            peaks([3, 1, 3, 2, 3, 0, 3]).requires_grad_(),
            peaks([3, 0, 3, 2, 3, 0, 3]).requires_grad_())


def run(kd, student, teacher, reference, **kwargs):
    return kd(student, teacher, torch.tensor([7]), torch.tensor([7]),
        torch.tensor([[1, 2, 1]]), torch.tensor([3]),
        reference_logits=reference, reference_lengths=torch.tensor([7]), **kwargs)


def test_selects_teacher_gain_protects_reference_correct_and_detaches_both():
    kd = objective()
    s, t, r = inputs()
    values = run(kd, s, t, r)
    assert values['kd'] > 0 and values['preserve_kd'] > 0
    d = kd.last_diagnostics
    assert (d['teacher_gain_tokens'], d['preserved_tokens'], d['uncovered_tokens']) == (1, 1, 1)
    assert d['total_tokens'] == 3
    (values['kd'] + values['preserve_kd']).backward()
    assert torch.isfinite(s.grad).all() and s.grad.abs().sum() > 0
    assert t.grad is None and r.grad is None


def test_gating_does_not_follow_evolving_student():
    kd = objective()
    s, t, r = inputs()
    run(kd, s, t, r)
    old = dict(kd.last_diagnostics)
    run(kd, peaks([3, 1, 3, 2, 3, 1, 3]), t, r)
    assert kd.last_diagnostics == old


def test_no_correct_source_has_zero_grad_even_with_forced_alignment():
    kd = objective()
    s, _, r = inputs()
    r = peaks([3, 0, 3, 0, 3, 0, 3])
    values = run(kd, s, r, r)
    sum(values.values()).backward()
    assert all(v.item() == 0 for v in values.values())
    assert torch.equal(s.grad, torch.zeros_like(s))


def test_padding_cannot_change_gate_or_gradient():
    kd = objective()
    s, t, r = inputs()
    expected = run(kd, s, t, r)
    padded = torch.cat([s.detach(), peaks([2, 2])], 1).requires_grad_()
    actual = run(kd, padded, torch.cat([t, peaks([1])], 1), torch.cat([r, peaks([1])], 1))
    for key in actual:
        assert torch.allclose(actual[key], expected[key])
    sum(actual.values()).backward()
    assert torch.count_nonzero(padded.grad[:, 7:]) == 0


def test_low_confidence_rejects_correct_teacher_without_amplification():
    kd = objective(min_confidence=0.99)
    s, t, r = inputs()
    values = run(kd, s, t * 0.01, r)
    assert values['kd'].item() == 0
    assert kd.last_diagnostics['low_confidence_tokens'] == 1
    assert kd.last_diagnostics['preserved_tokens'] == 1


def test_impossible_student_alignment_is_diagnosed():
    kd = objective()
    s, t, r = inputs()
    result = kd(s[:, :1], t, torch.tensor([1]), torch.tensor([7]),
        torch.tensor([[1, 2, 1]]), torch.tensor([3]), r, torch.tensor([7]))
    assert sum(result.values()).item() == 0
    assert kd.last_diagnostics['invalid_student_alignment_samples'] == 1


def test_multitask_keeps_ctc_and_separate_weights():
    api()
    s, t, r = inputs()
    loss = MultiTaskLoss(kd_type='ctc_selective', kd_weight=0.1, kd_preserve_weight=0.2,
        teacher_to_student_map=torch.arange(4), student_num_classes=4,
        ctc_blank=3, teacher_blank=3)
    values = loss(s, t, torch.tensor([[1, 2, 1]]), torch.tensor([7]),
        torch.tensor([7]), torch.tensor([3]), reference_logits=r,
        reference_lengths=torch.tensor([7]))
    assert torch.allclose(values['total'], values['ctc'] + .1*values['kd'] + .2*values['preserve_kd'])
    values['total'].backward()
    assert torch.isfinite(s.grad).all()


def test_nonidentity_teacher_map_and_different_timelines():
    mapping = torch.tensor([2, 0, 3, 1])
    s, t, r = inputs()
    student = torch.empty_like(s)
    reference = torch.empty_like(r)
    student[..., mapping] = s.detach()
    reference[..., mapping] = r.detach()
    kd = api().SelectiveGlossKDLoss(mapping, student_num_classes=4,
        teacher_blank=3, temperature=1.0)
    got = kd(student, t.repeat_interleave(2, 1), torch.tensor([7]), torch.tensor([14]),
        mapping[torch.tensor([[1, 2, 1]])], torch.tensor([3]), reference, torch.tensor([7]))
    expected = run(objective(), s, t, r)
    for key in got:
        assert torch.allclose(got[key], expected[key], atol=1e-5)


@pytest.mark.parametrize('change', ['length', 'blank', 'nan'])
def test_bad_inputs_are_rejected(change):
    kd = objective()
    s, t, r = inputs()
    lengths, target = torch.tensor([7]), torch.tensor([[1, 2, 1]])
    if change == 'length':
        lengths = torch.tensor([8])
    elif change == 'blank':
        target[0, 0] = 3
    else:
        t = t.detach().clone(); t[0, 0, 0] = float('nan')
    with pytest.raises(ValueError):
        kd(s, t, lengths, torch.tensor([7]), target, torch.tensor([3]), r, torch.tensor([7]))


def test_empty_targets_and_zero_lengths_have_differentiable_zero():
    s = torch.empty(1, 0, 4, requires_grad=True)
    kd = objective()
    result = kd(s, s, torch.tensor([0]), torch.tensor([0]), torch.empty(1, 0, dtype=torch.long),
        torch.tensor([0]), s, torch.tensor([0]))
    sum(result.values()).backward()
    assert s.grad is not None and sum(result.values()).item() == 0


def test_loss_normalizes_by_all_words_not_selected_words():
    s, t, r = inputs()
    base = run(objective(), s, t, r)
    # Add a second sample with no correct source; selected losses must halve.
    bad = peaks([3, 0, 3, 0, 3, 0, 3])
    kd = objective()
    result = kd(torch.cat([s, s]), torch.cat([t, bad]), torch.tensor([7, 7]),
        torch.tensor([7, 7]), torch.tensor([[1, 2, 1], [1, 2, 1]]), torch.tensor([3, 3]),
        torch.cat([r, bad]), torch.tensor([7, 7]))
    for key in result:
        assert torch.allclose(result[key], base[key] / 2)


def test_preservation_ignores_wrong_teacher_and_is_zero_at_reference():
    r = peaks([3, 1, 3, 2, 3, 1, 3])
    bad_teacher = peaks([3, 0, 3, 0, 3, 0, 3])
    kd = objective()
    values = run(kd, r.clone().requires_grad_(), bad_teacher, r)
    assert values['kd'].item() == 0
    assert values['preserve_kd'].item() == pytest.approx(0, abs=1e-6)
    assert kd.last_diagnostics['preserved_tokens'] == 3


def test_teacher_gradient_pushes_wrong_student_towards_target():
    kd = objective()
    s = peaks([0], 1).requires_grad_()
    t, r = peaks([1]), peaks([0])
    result = kd(s, t, torch.tensor([1]), torch.tensor([1]), torch.tensor([[1]]),
        torch.tensor([1]), r, torch.tensor([1]))
    result['kd'].backward()
    assert s.grad[0, 0, 1] < 0 and s.grad[0, 0, 0] > 0
