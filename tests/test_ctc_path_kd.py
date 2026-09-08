import itertools

import torch
import torch.nn.functional as F

import src.student_model.architecture.ctc_path_kd as ctc_path_kd_module
from src.student_model.architecture.ctc_path_kd import (
    CTCPathPosteriorKDLoss,
    ctc_forward_backward,
)


def test_forward_backward_matches_torch_ctc_and_normalizes_posterior():
    logits = torch.tensor(
        [
            [2.0, 0.3, -0.7],
            [0.1, 1.8, 0.2],
            [1.0, 0.4, 1.4],
            [1.7, -0.2, 0.8],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    log_probs = F.log_softmax(logits, dim=-1)
    targets = torch.tensor([1, 2], dtype=torch.long)

    result = ctc_forward_backward(log_probs, targets, blank_id=0)
    torch_ctc = torch.nn.CTCLoss(blank=0, reduction="sum")(
        log_probs.unsqueeze(1),
        targets.unsqueeze(0),
        torch.tensor([logits.size(0)]),
        torch.tensor([targets.numel()]),
    )

    torch.testing.assert_close(-result.log_likelihood, torch_ctc)
    torch.testing.assert_close(
        result.state_posterior.sum(dim=-1),
        torch.ones(logits.size(0), dtype=logits.dtype),
        rtol=1e-6,
        atol=1e-7,
    )


def test_forward_backward_handles_repeated_targets():
    logits = torch.randn(5, 3, dtype=torch.float64)
    log_probs = F.log_softmax(logits, dim=-1)
    targets = torch.tensor([1, 1], dtype=torch.long)

    result = ctc_forward_backward(log_probs, targets, blank_id=0)
    torch_ctc = torch.nn.CTCLoss(blank=0, reduction="sum")(
        log_probs.unsqueeze(1),
        targets.unsqueeze(0),
        torch.tensor([5]),
        torch.tensor([2]),
    )

    assert torch.isfinite(result.log_likelihood)
    torch.testing.assert_close(-result.log_likelihood, torch_ctc)
    # A repeated label may not use the direct state-1 -> state-3 skip.
    assert result.expanded_targets.tolist() == [0, 1, 0, 1, 0]


def test_forward_backward_does_not_use_scalar_state_reduction(monkeypatch):
    def reject_scalar_reduction(*_args, **_kwargs):
        raise AssertionError("scalar state reduction was called")

    monkeypatch.setattr(
        ctc_path_kd_module,
        "_stack_logsumexp",
        reject_scalar_reduction,
    )
    logits = torch.randn(7, 5, dtype=torch.float64)
    result = ctc_forward_backward(
        F.log_softmax(logits, dim=-1),
        torch.tensor([1, 1, 3], dtype=torch.long),
        blank_id=0,
    )

    assert torch.isfinite(result.log_likelihood)
    torch.testing.assert_close(
        result.state_posterior.sum(dim=-1),
        torch.ones(logits.size(0), dtype=logits.dtype),
    )


def test_path_posterior_kd_is_zero_for_identical_mapped_distributions():
    teacher_logits = torch.tensor(
        [
            [
                [2.0, 0.4, -0.3],
                [0.1, 1.7, 0.2],
                [1.2, 0.3, 1.4],
                [1.8, -0.4, 0.5],
            ]
        ],
        requires_grad=True,
    )
    student_logits = torch.full((1, 4, 5), -30.0)
    student_logits[..., 4] = teacher_logits.detach()[..., 0]
    student_logits[..., 1] = teacher_logits.detach()[..., 1]
    student_logits[..., 2] = teacher_logits.detach()[..., 2]
    student_logits.requires_grad_()
    loss_fn = CTCPathPosteriorKDLoss(
        teacher_to_student_map=torch.tensor([4, 1, 2]),
        teacher_blank_id=0,
        student_blank_id=4,
    )

    loss = loss_fn(
        student_logits,
        teacher_logits,
        torch.tensor([[1, 2]]),
        torch.tensor([4]),
        torch.tensor([4]),
        torch.tensor([2]),
    )

    assert loss.item() < 1e-6
    loss.backward()
    assert student_logits.grad is not None
    assert teacher_logits.grad is None


def test_path_posterior_kd_aligns_different_timelines_and_backpropagates():
    torch.manual_seed(7)
    teacher_logits = torch.randn(2, 6, 3, requires_grad=True)
    student_logits = torch.randn(2, 4, 5, requires_grad=True)
    loss_fn = CTCPathPosteriorKDLoss(
        teacher_to_student_map=torch.tensor([4, 1, 2]),
        teacher_blank_id=0,
        student_blank_id=4,
    )

    loss = loss_fn(
        student_logits,
        teacher_logits,
        torch.tensor([[1, 2], [1, 1]]),
        torch.tensor([4, 3]),
        torch.tensor([6, 5]),
        torch.tensor([2, 2]),
    )

    assert torch.isfinite(loss)
    assert loss.item() >= 0
    loss.backward()
    assert torch.isfinite(student_logits.grad).all()
    assert teacher_logits.grad is None


def test_path_posterior_kd_skips_only_samples_without_a_valid_ctc_path():
    torch.manual_seed(17)
    teacher_logits = torch.randn(2, 4, 3)
    student_logits = torch.randn(2, 4, 5, requires_grad=True)
    loss_fn = CTCPathPosteriorKDLoss(
        teacher_to_student_map=torch.tensor([4, 1, 2]),
        teacher_blank_id=0,
        student_blank_id=4,
    )

    batch_loss = loss_fn(
        student_logits,
        teacher_logits,
        torch.tensor([[1, 2], [1, 2]]),
        torch.tensor([4, 4]),
        torch.tensor([4, 1]),
        torch.tensor([2, 2]),
    )
    diagnostics = dict(loss_fn.last_diagnostics)
    valid_only_loss = loss_fn(
        student_logits[:1],
        teacher_logits[:1],
        torch.tensor([[1, 2]]),
        torch.tensor([4]),
        torch.tensor([4]),
        torch.tensor([2]),
    )

    torch.testing.assert_close(batch_loss, valid_only_loss)
    assert diagnostics["valid_samples"] == 1
    assert diagnostics["skipped_samples"] == 1
    assert diagnostics["skipped_teacher_alignment"] == 1
    assert diagnostics["skipped_student_alignment"] == 0
    batch_loss.backward()
    assert torch.count_nonzero(student_logits.grad[1]).item() == 0


def test_path_posterior_kd_returns_differentiable_zero_when_all_paths_are_invalid():
    student_logits = torch.randn(1, 2, 5, requires_grad=True)
    loss_fn = CTCPathPosteriorKDLoss(
        teacher_to_student_map=torch.tensor([4, 1, 2]),
        teacher_blank_id=0,
        student_blank_id=4,
    )

    loss = loss_fn(
        student_logits,
        torch.randn(1, 1, 3),
        torch.tensor([[1, 2]]),
        torch.tensor([2]),
        torch.tensor([1]),
        torch.tensor([2]),
    )

    assert loss.item() == 0
    assert loss_fn.last_diagnostics["valid_samples"] == 0
    assert loss_fn.last_diagnostics["skipped_samples"] == 1
    loss.backward()
    assert torch.count_nonzero(student_logits.grad).item() == 0


def test_path_posterior_kd_rejects_targets_missing_from_teacher_mapping():
    loss_fn = CTCPathPosteriorKDLoss(
        teacher_to_student_map=torch.tensor([4, 1, 2]),
        teacher_blank_id=0,
        student_blank_id=4,
    )

    try:
        loss_fn(
            torch.randn(1, 3, 5),
            torch.randn(1, 3, 3),
            torch.tensor([[3]]),
            torch.tensor([3]),
            torch.tensor([3]),
            torch.tensor([1]),
        )
    except ValueError as exc:
        assert "teacher vocabulary" in str(exc)
    else:
        raise AssertionError("an unmapped student target must be rejected")
