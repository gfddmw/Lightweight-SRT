import pytest
import torch

from src.student_model.architecture.logit_loss import MultiTaskLoss, SequenceKDLoss


def test_native_frame_kd_is_zero_for_identical_logits():
    logits = torch.randn(2, 5, 7)
    lengths = torch.tensor([5, 3])
    objective = SequenceKDLoss(
        torch.arange(7),
        temperature=2.0,
        student_num_classes=7,
        teacher_blank=6,
    )
    loss = objective(logits, logits.clone(), lengths, lengths)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_native_frame_kd_interpolates_teacher_timeline():
    student = torch.randn(1, 4, 5)
    teacher = torch.randn(1, 8, 5)
    objective = SequenceKDLoss(
        torch.arange(5),
        student_num_classes=5,
        teacher_blank=4,
    )
    loss = objective(student, teacher, torch.tensor([4]), torch.tensor([8]))
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_multitask_loss_combines_ctc_and_native_frame_kd():
    student = torch.randn(1, 6, 8, requires_grad=True)
    teacher = torch.randn(1, 6, 8)
    objective = MultiTaskLoss(
        kd_weight=0.5,
        kd_temperature=2.0,
        ctc_blank=7,
        teacher_to_student_map=torch.arange(8),
        student_num_classes=8,
        teacher_blank=7,
    )
    losses = objective(
        student_logits=student,
        teacher_logits=teacher,
        gloss_ids=torch.tensor([[1, 2]]),
        student_lengths=torch.tensor([6]),
        teacher_lengths=torch.tensor([6]),
        gloss_lengths=torch.tensor([2]),
    )
    assert set(losses) == {"ctc", "kd", "total"}
    assert torch.allclose(losses["total"], losses["ctc"] + 0.5 * losses["kd"])
    losses["total"].backward()
    assert student.grad is not None


def test_ctc_only_does_not_require_teacher_logits():
    objective = MultiTaskLoss(
        kd_weight=0.0,
        ctc_blank=7,
        student_num_classes=8,
    )
    losses = objective(
        student_logits=torch.randn(1, 6, 8),
        teacher_logits=None,
        gloss_ids=torch.tensor([[1, 2]]),
        student_lengths=torch.tensor([6]),
        teacher_lengths=torch.tensor([0]),
        gloss_lengths=torch.tensor([2]),
    )
    assert set(losses) == {"ctc", "total"}


def test_failed_kd_types_are_rejected():
    with pytest.raises(ValueError, match="Only native_frame"):
        MultiTaskLoss(kd_type="unsupported")
