import torch

from src.student_model.architecture.corrnet_multilevel_kd import (
    CorrNetMultiLevelKDLoss,
)


def _mapped_student_logits(teacher_logits, class_map, student_classes):
    student = torch.full(
        (*teacher_logits.shape[:-1], student_classes),
        -50.0,
        dtype=teacher_logits.dtype,
    )
    student.index_copy_(-1, class_map, teacher_logits.detach())
    return student


def test_identical_mapped_posteriors_make_every_component_near_zero():
    teacher_logits = torch.tensor(
        [[
            [3.0, 0.0, -1.0],
            [0.0, 4.0, -1.0],
            [2.0, 0.0, 3.0],
            [4.0, -1.0, 0.0],
        ]],
        requires_grad=True,
    )
    class_map = torch.tensor([4, 1, 2])
    student_logits = _mapped_student_logits(
        teacher_logits,
        class_map,
        student_classes=5,
    ).requires_grad_()
    objective = CorrNetMultiLevelKDLoss(
        teacher_to_student_map=class_map,
        teacher_blank_id=0,
        student_blank_id=4,
        temperature=1.0,
        frame_weight=0.25,
        path_weight=1.0,
        blank_weight=0.25,
        peak_weight=0.2,
        boundary_weight=0.1,
    )

    losses = objective(
        student_logits,
        teacher_logits,
        torch.tensor([[1, 2]]),
        torch.tensor([4]),
        torch.tensor([4]),
        torch.tensor([2]),
    )

    assert set(losses) == {
        "total",
        "frame",
        "path",
        "blank",
        "peak",
        "boundary",
    }
    for name, loss in losses.items():
        assert torch.isfinite(loss), name
        assert loss.item() < 1e-5, (name, loss.item())
    losses["total"].backward()
    assert student_logits.grad is not None
    assert torch.isfinite(student_logits.grad).all()
    assert teacher_logits.grad is None


def test_uses_true_lengths_aligns_timelines_and_ignores_teacher_padding():
    torch.manual_seed(31)
    class_map = torch.tensor([4, 1, 2])
    student_logits = torch.randn(2, 5, 5, requires_grad=True)
    teacher_logits = torch.randn(2, 7, 3)
    changed_padding = teacher_logits.clone()
    changed_padding[1, 3:] = 1000.0
    objective = CorrNetMultiLevelKDLoss(
        teacher_to_student_map=class_map,
        teacher_blank_id=0,
        student_blank_id=4,
        temperature=2.0,
    )
    arguments = (
        torch.tensor([[1, 2], [1, 2]]),
        torch.tensor([5, 4]),
        torch.tensor([7, 3]),
        torch.tensor([2, 2]),
    )

    original = objective(student_logits, teacher_logits, *arguments)
    changed = objective(student_logits, changed_padding, *arguments)

    for name in original:
        torch.testing.assert_close(original[name], changed[name])
    original["total"].backward()
    assert torch.isfinite(student_logits.grad).all()


def test_blank_peak_and_boundary_components_respond_to_timing_errors():
    class_map = torch.tensor([4, 1, 2])
    teacher_logits = torch.tensor(
        [[
            [6.0, -4.0, -4.0],
            [-4.0, 6.0, -4.0],
            [-4.0, 6.0, -4.0],
            [-4.0, -4.0, 6.0],
            [6.0, -4.0, -4.0],
        ]]
    )
    student_teacher_order = torch.tensor(
        [[
            [-4.0, 6.0, -4.0],
            [-4.0, 6.0, -4.0],
            [6.0, -4.0, -4.0],
            [6.0, -4.0, -4.0],
            [-4.0, -4.0, 6.0],
        ]]
    )
    student_logits = _mapped_student_logits(
        student_teacher_order,
        class_map,
        student_classes=5,
    ).requires_grad_()
    objective = CorrNetMultiLevelKDLoss(
        teacher_to_student_map=class_map,
        teacher_blank_id=0,
        student_blank_id=4,
        temperature=1.0,
    )

    losses = objective(
        student_logits,
        teacher_logits,
        torch.tensor([[1, 2]]),
        torch.tensor([5]),
        torch.tensor([5]),
        torch.tensor([2]),
    )

    assert losses["blank"].item() > 0.1
    assert losses["peak"].item() > 0.1
    assert losses["boundary"].item() > 0.01
    assert losses["frame"].item() > 0.1
    assert losses["path"].item() > 0.01


def test_total_is_the_configured_weighted_sum():
    torch.manual_seed(37)
    class_map = torch.tensor([4, 1, 2])
    objective = CorrNetMultiLevelKDLoss(
        teacher_to_student_map=class_map,
        teacher_blank_id=0,
        student_blank_id=4,
        frame_weight=0.3,
        path_weight=0.7,
        blank_weight=0.2,
        peak_weight=0.4,
        boundary_weight=0.6,
    )
    losses = objective(
        torch.randn(1, 5, 5),
        torch.randn(1, 6, 3),
        torch.tensor([[1, 2]]),
        torch.tensor([5]),
        torch.tensor([6]),
        torch.tensor([2]),
    )

    expected = (
        0.3 * losses["frame"]
        + 0.7 * losses["path"]
        + 0.2 * losses["blank"]
        + 0.4 * losses["peak"]
        + 0.6 * losses["boundary"]
    )
    torch.testing.assert_close(losses["total"], expected)


def test_rejects_low_confidence_teacher_with_differentiable_zero():
    class_map = torch.tensor([4, 1, 2])
    student_logits = torch.randn(1, 4, 5, requires_grad=True)
    objective = CorrNetMultiLevelKDLoss(
        teacher_to_student_map=class_map,
        teacher_blank_id=0,
        student_blank_id=4,
        temperature=1.0,
        min_teacher_confidence=0.8,
    )

    losses = objective(
        student_logits,
        torch.zeros(1, 4, 3),
        torch.tensor([[1]]),
        torch.tensor([4]),
        torch.tensor([4]),
        torch.tensor([1]),
    )

    for loss in losses.values():
        torch.testing.assert_close(loss, torch.zeros_like(loss))
    assert objective.last_diagnostics["accepted_samples"] == 0
    assert objective.last_diagnostics["rejected_low_confidence"] == 1
    losses["total"].backward()
    torch.testing.assert_close(
        student_logits.grad,
        torch.zeros_like(student_logits.grad),
    )


def test_rejects_confident_teacher_sequence_that_disagrees_with_target():
    class_map = torch.tensor([4, 1, 2])
    teacher_logits = torch.tensor(
        [[
            [8.0, -8.0, -8.0],
            [-8.0, 8.0, -8.0],
            [-8.0, 8.0, -8.0],
            [8.0, -8.0, -8.0],
        ]]
    )
    objective = CorrNetMultiLevelKDLoss(
        teacher_to_student_map=class_map,
        teacher_blank_id=0,
        student_blank_id=4,
        temperature=1.0,
        min_teacher_confidence=0.8,
        min_target_similarity=1.0,
    )

    losses = objective(
        torch.randn(1, 4, 5, requires_grad=True),
        teacher_logits,
        torch.tensor([[2]]),
        torch.tensor([4]),
        torch.tensor([4]),
        torch.tensor([1]),
    )

    assert losses["total"].item() == 0.0
    assert objective.last_diagnostics["accepted_samples"] == 0
    assert objective.last_diagnostics["rejected_target_similarity"] == 1


def test_gate_keeps_only_reliable_samples_for_all_components():
    class_map = torch.tensor([4, 1, 2])
    teacher_logits = torch.tensor(
        [
            [
                [8.0, -8.0, -8.0],
                [-8.0, 8.0, -8.0],
                [-8.0, -8.0, 8.0],
                [8.0, -8.0, -8.0],
            ],
            [[0.0, 0.0, 0.0]] * 4,
        ]
    )
    objective = CorrNetMultiLevelKDLoss(
        teacher_to_student_map=class_map,
        teacher_blank_id=0,
        student_blank_id=4,
        temperature=1.0,
        min_teacher_confidence=0.8,
        min_target_similarity=1.0,
        confidence_weighted=True,
    )

    losses = objective(
        torch.randn(2, 4, 5, requires_grad=True),
        teacher_logits,
        torch.tensor([[1, 2], [1, 2]]),
        torch.tensor([4, 4]),
        torch.tensor([4, 4]),
        torch.tensor([2, 2]),
    )

    assert losses["total"].item() > 0.0
    assert objective.last_diagnostics["accepted_samples"] == 1
    assert objective.last_diagnostics["rejected_samples"] == 1
    assert objective.last_diagnostics["path"]["valid_samples"] == 1
