import pytest
import torch

from src.student_model.architecture.logit_loss import (
    CTCWindowKDLoss,
    MultiTaskLoss,
    SequenceKDLoss,
)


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


def test_ctc_window_kd_tolerates_a_one_step_emission_shift():
    teacher = torch.tensor(
        [[[-8.0, -8.0, 8.0], [-8.0, 8.0, -8.0],
          [-8.0, -8.0, 8.0], [-8.0, -8.0, 8.0]]]
    )
    student = torch.tensor(
        [[[-8.0, -8.0, 8.0], [-8.0, -8.0, 8.0],
          [-8.0, 8.0, -8.0], [-8.0, -8.0, 8.0]]],
        requires_grad=True,
    )
    lengths = torch.tensor([4])
    exact = SequenceKDLoss(
        torch.arange(3),
        temperature=1.0,
        student_num_classes=3,
        teacher_blank=2,
    )
    tolerant = CTCWindowKDLoss(
        torch.arange(3),
        temperature=1.0,
        student_num_classes=3,
        teacher_blank=2,
        window_radius=1,
        blank_frame_weight=1.0,
    )

    exact_loss = exact(student, teacher, lengths, lengths)
    tolerant_loss = tolerant(student, teacher, lengths, lengths)

    assert exact_loss.item() > 1.0
    assert tolerant_loss.item() == pytest.approx(0.0, abs=1e-5)
    tolerant_loss.backward()
    assert student.grad is not None


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"window_radius": -1}, "window_radius"),
        ({"blank_frame_weight": -0.1}, "blank_frame_weight"),
        ({"blank_frame_weight": 1.1}, "blank_frame_weight"),
    ],
)
def test_ctc_window_kd_rejects_invalid_alignment_controls(kwargs, message):
    with pytest.raises(ValueError, match=message):
        CTCWindowKDLoss(
            torch.arange(3),
            student_num_classes=3,
            teacher_blank=2,
            **kwargs,
        )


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


def test_multitask_loss_combines_fused_and_hand_native_frame_kd():
    student = torch.randn(1, 6, 8, requires_grad=True)
    fused_teacher = torch.randn(1, 6, 8)
    hand_teacher = torch.randn(1, 5, 8)
    objective = MultiTaskLoss(
        kd_weight=0.4,
        hand_kd_weight=0.2,
        kd_temperature=2.0,
        ctc_blank=7,
        teacher_to_student_map=torch.arange(8),
        student_num_classes=8,
        teacher_blank=7,
    )
    losses = objective(
        student_logits=student,
        teacher_logits=fused_teacher,
        hand_teacher_logits=hand_teacher,
        gloss_ids=torch.tensor([[1, 2]]),
        student_lengths=torch.tensor([6]),
        teacher_lengths=torch.tensor([6]),
        hand_teacher_lengths=torch.tensor([5]),
        gloss_lengths=torch.tensor([2]),
    )
    assert set(losses) == {"ctc", "kd", "hand_kd", "total"}
    expected = losses["ctc"] + 0.4 * losses["kd"] + 0.2 * losses["hand_kd"]
    assert torch.allclose(losses["total"], expected)
    losses["total"].backward()
    assert student.grad is not None


def test_multitask_loss_supports_ctc_window_kd():
    student = torch.randn(1, 6, 8, requires_grad=True)
    teacher = torch.randn(1, 6, 8)
    objective = MultiTaskLoss(
        kd_weight=0.3,
        kd_type="ctc_window",
        kd_window_radius=2,
        kd_blank_frame_weight=0.1,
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
    assert torch.isfinite(losses["kd"])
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
    with pytest.raises(ValueError, match="kd_type"):
        MultiTaskLoss(kd_type="unsupported")


def test_vac_dual_ctc_and_va_stop_gradient():
    torch.manual_seed(42)
    seq_logits = torch.randn(2, 6, 8, requires_grad=True)
    conv_logits = torch.randn(2, 6, 8, requires_grad=True)
    lengths = torch.tensor([6, 4])
    gloss_ids = torch.tensor([[1, 2], [3, 0]])
    gloss_lengths = torch.tensor([2, 1])

    # Zero VAC weights degenerate cleanly with no extra keys.
    base_obj = MultiTaskLoss(ctc_blank=7, student_num_classes=8)
    base_losses = base_obj(
        student_logits=seq_logits,
        teacher_logits=None,
        gloss_ids=gloss_ids,
        student_lengths=lengths,
        teacher_lengths=torch.zeros(2, dtype=torch.long),
        gloss_lengths=gloss_lengths,
        conv_logits=conv_logits,
    )
    assert set(base_losses) == {"ctc", "total"}

    # Active VAC loss returns conv_ctc and va and combines them properly.
    vac_obj = MultiTaskLoss(
        ctc_blank=7,
        student_num_classes=8,
        ctc_normalization="token",
        conv_ctc_weight=1.0,
        va_weight=0.5,
        va_temperature=8.0,
    )
    losses = vac_obj(
        student_logits=seq_logits,
        teacher_logits=None,
        gloss_ids=gloss_ids,
        student_lengths=lengths,
        teacher_lengths=torch.zeros(2, dtype=torch.long),
        gloss_lengths=gloss_lengths,
        conv_logits=conv_logits,
    )
    assert set(losses) == {"ctc", "conv_ctc", "va", "total"}
    expected = losses["ctc"] + 1.0 * losses["conv_ctc"] + 0.5 * losses["va"]
    torch.testing.assert_close(losses["total"], expected)

    # VA term must strictly stop gradient on seq_logits and flow into conv_logits.
    seq_only = seq_logits.detach().clone().requires_grad_(True)
    conv_only = conv_logits.detach().clone().requires_grad_(True)
    va_losses = vac_obj(
        student_logits=seq_only,
        teacher_logits=None,
        gloss_ids=gloss_ids,
        student_lengths=lengths,
        teacher_lengths=torch.zeros(2, dtype=torch.long),
        gloss_lengths=gloss_lengths,
        conv_logits=conv_only,
    )
    va_losses["va"].backward()
    assert seq_only.grad is None
    assert conv_only.grad is not None and conv_only.grad.abs().sum().item() > 0

    # Padding beyond student_lengths must not contribute to VA loss or gradient.
    assert torch.count_nonzero(conv_only.grad[1, 4:]) == 0

    # VA is zero when conv_logits == seq_logits on valid frames.
    identical = seq_logits.detach().clone()
    ident_losses = vac_obj(
        student_logits=identical,
        teacher_logits=None,
        gloss_ids=gloss_ids,
        student_lengths=lengths,
        teacher_lengths=torch.zeros(2, dtype=torch.long),
        gloss_lengths=gloss_lengths,
        conv_logits=identical.clone(),
    )
    assert ident_losses["va"].item() == pytest.approx(0.0, abs=1e-5)
