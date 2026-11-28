"""Training-only local CE uses GT-constrained CTC pseudo-segments."""

import importlib
import math

import pytest
import torch
from torch.nn import functional as F


MODULE = "src.student_model.architecture.local_gloss_classification"


def objective(**kwargs):
    assert importlib.util.find_spec(MODULE) is not None, "local gloss classification implementation missing"
    return importlib.import_module(MODULE).LocalGlossClassification(
        in_channels=3, num_classes=3, blank=2, **kwargs,
    )


def fixed_head(loss):
    with torch.no_grad():
        loss.classifier[0].weight.copy_(torch.tensor([1.2, 0.7, 1.1]))
        loss.classifier[0].bias.copy_(torch.tensor([0.1, -0.1, 0.2]))
        loss.classifier[1].weight.copy_(torch.tensor([[0.5, -0.4, 0.2], [-0.3, 0.7, 0.1], [0.2, 0.1, -0.6]]))
        loss.classifier[1].bias.copy_(torch.tensor([0.2, -0.2, 0.1]))
    return loss


def head_ce(loss, pooled, targets):
    # Independent expression also checks LayerNorm-before-Linear ordering.
    norm, linear = loss.classifier
    normalized = F.layer_norm(pooled, (3,), norm.weight, norm.bias, norm.eps)
    return F.cross_entropy(F.linear(normalized, linear.weight, linear.bias), targets, reduction="sum")


def inputs():
    return [torch.tensor([[[1., 2., 4.], [2., -1., 0.], [9., 9., -8.], [-2., 1., 3.]]]),
            torch.tensor([[[.8, .1, .1], [.6, .1, .3], [.05, .05, .9], [.1, .2, .7]]]).log(),
            torch.tensor([13]), torch.tensor([[0, 1]]), torch.tensor([2])]


def test_known_pooled_word_ce_uses_all_gt_tokens_as_denominator():
    loss = fixed_head(objective(min_confidence=.5))
    values = inputs()
    actual = loss(*values)
    expected = head_ce(loss, values[0][0, :2].mean(0)[None], torch.tensor([0])) / 2
    torch.testing.assert_close(actual, expected)
    assert loss.last_diagnostics == dict(total_tokens=2, accepted_tokens=1,
        low_confidence_tokens=1, short_segments=0, invalid_alignment_samples=0,
        confidence_sum=pytest.approx(.7), segment_frames=2)


def test_repeated_glosses_are_distinct_occurrences_separated_by_blank():
    loss = fixed_head(objective(min_confidence=.5))
    features = torch.tensor([[[1., 3., -1.], [100., -100., 3.], [-2., 1., 2.]]])
    logits = torch.tensor([[[9., -9., -9.], [-9., -9., 9.], [9., -9., -9.]]])
    actual = loss(features, logits, torch.tensor([12]), torch.tensor([[0, 0]]), torch.tensor([2]))
    expected = head_ce(loss, features[0, [0, 2]], torch.tensor([0, 0])) / 2
    torch.testing.assert_close(actual, expected)
    assert loss.last_diagnostics["accepted_tokens"] == 2
    assert loss.last_diagnostics["segment_frames"] == 2


def test_minimum_frames_filters_single_frame_occurrence_only():
    loss = fixed_head(objective(min_confidence=0., min_frames=2))
    values = inputs()
    actual = loss(*values)
    expected = head_ce(loss, values[0][0, :2].mean(0)[None], torch.tensor([0])) / 2
    torch.testing.assert_close(actual, expected)
    assert loss.last_diagnostics["short_segments"] == 1
    assert loss.last_diagnostics["accepted_tokens"] == 1


def test_impossible_path_skips_only_auxiliary_and_keeps_tokens_in_denominator(caplog):
    loss = fixed_head(objective(min_confidence=0.))
    features = torch.tensor([[[1., 2., 3.], [3., -1., 2.]], [[3., 1., -1.], [2., 1., 0.]]])
    logits = torch.tensor([[[8., -8., -8.], [8., -8., -8.]], [[-8., 8., -8.], [-8., -8., 8.]]])
    targets = torch.tensor([[0, 0], [1, -99]])
    actual = loss(features, logits, torch.tensor([8, 8]), targets, torch.tensor([2, 1]))
    expected = head_ce(loss, features[1, :1], torch.tensor([1])) / 3
    torch.testing.assert_close(actual, expected)
    assert loss.last_diagnostics["invalid_alignment_samples"] == 1
    assert loss.last_diagnostics["total_tokens"] == 3
    assert "CTC" in caplog.text and "auxiliary" in caplog.text


def test_padding_and_extra_time_are_ignored_in_values_and_gradients():
    loss = fixed_head(objective(min_confidence=0.))
    values = inputs()
    expected = loss(*values).detach()
    features = torch.cat([values[0], torch.full((1, 2, 3), float("nan"))], 1).requires_grad_()
    logits = torch.cat([values[1], torch.full((1, 1, 3), float("nan"))], 1).requires_grad_()
    targets = torch.tensor([[0, 1, -999]])
    actual = loss(features, logits, values[2], targets, values[4])
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.isfinite(features.grad).all()
    assert features.grad[:, 4:].count_nonzero() == 0
    assert logits.grad is None


def test_gradients_reach_encoder_and_head_but_not_alignment_logits():
    loss = fixed_head(objective(min_confidence=0.))
    values = inputs()
    values[0].requires_grad_()
    values[1].requires_grad_()
    loss(*values).backward()
    assert torch.isfinite(values[0].grad).all() and values[0].grad.abs().sum() > 0
    assert values[1].grad is None
    for parameter in loss.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


@pytest.mark.parametrize("case", ["filtered", "empty", "impossible"])
def test_skipped_all_words_returns_finite_differentiable_zero(case):
    loss = objective(min_confidence=1.)
    features = torch.tensor([[[1., 2., 4.], [float("nan")] * 3]], requires_grad=True)
    logits = torch.zeros(1, 2, 3, requires_grad=True)
    targets = torch.tensor([[0, 0]])
    lengths = torch.tensor([0 if case == "empty" else 2 if case == "impossible" else 1])
    actual = loss(features, logits, torch.tensor([1]), targets, lengths)
    assert actual.item() == 0 and actual.requires_grad
    actual.backward()
    assert torch.isfinite(features.grad).all() and features.grad.count_nonzero() == 0
    assert logits.grad is None
    for parameter in loss.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.count_nonzero() == 0


@pytest.mark.parametrize("kwargs", [dict(min_confidence=-.1), dict(min_confidence=1.1),
    dict(min_confidence=float("nan")), dict(min_confidence=float("inf")),
    dict(min_frames=0), dict(min_frames=1.5), dict(min_frames=True)])
def test_invalid_gates_are_rejected(kwargs):
    with pytest.raises(ValueError):
        objective(**kwargs)


@pytest.mark.parametrize("index,replacement", [
    (0, torch.zeros(1, 4, 2)), (0, torch.zeros(1, 4)),
    (1, torch.zeros(1, 4, 4)), (1, torch.zeros(2, 4, 3)),
    (2, torch.tensor([0])), (2, torch.tensor([-1])), (2, torch.tensor([17])),
    (2, torch.tensor([13.])), (2, torch.tensor([[13]])),
    (3, torch.tensor([[0., 1.]])), (3, torch.tensor([[0, 2]])),
    (3, torch.tensor([[0, 3]])), (3, torch.tensor([[-1, 1]])),
    (4, torch.tensor([3])), (4, torch.tensor([-1])), (4, torch.tensor([2.])),
])
def test_invalid_shapes_lengths_and_target_ids_are_rejected(index, replacement):
    values = inputs()
    values[index] = replacement
    with pytest.raises(ValueError):
        objective()(*values)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_valid_features_or_alignment_logits_are_rejected(index, bad):
    values = inputs()
    values[index][0, 0, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        objective()(*values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_autocast_extreme_logits_and_half_features_have_finite_gradients():
    loss = fixed_head(objective(min_confidence=0.)).cuda()
    features = torch.tensor([[[60000., -60000., 1000.], [-60000., 60000., -1000.],
                               [1000., -60000., 60000.]]], device="cuda", dtype=torch.float16,
                            requires_grad=True)
    logits = torch.tensor([[[60000., -60000., -60000.], [-60000., -60000., 60000.],
                            [60000., -60000., -60000.]]], device="cuda", dtype=torch.float16,
                          requires_grad=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        actual = loss(features, logits, torch.tensor([12]), torch.tensor([[0, 0]]), torch.tensor([2]))
    assert actual.dtype == torch.float32 and math.isfinite(actual.item())
    actual.backward()
    assert torch.isfinite(features.grad).all() and features.grad.abs().sum() > 0
    assert logits.grad is None
    assert all(torch.isfinite(p.grad).all() for p in loss.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_mismatched_feature_alignment_or_head_device_is_rejected():
    values = inputs()
    values[0] = values[0].cuda()
    with pytest.raises(ValueError, match="device"):
        objective()(*values)
    values[1] = values[1].cuda()
    with pytest.raises(ValueError, match="device"):
        objective()(*values)
