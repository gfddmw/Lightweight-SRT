import torch

from src.student_model.architecture.logit_loss import (
    IntermediateCTCSelfDistillationLoss,
    MultiTaskLoss,
)


def _batch():
    return {
        "gloss_ids": torch.tensor([[1, 2], [1, 0]]),
        "student_lengths": torch.tensor([5, 3]),
        "gloss_lengths": torch.tensor([2, 1]),
    }


def test_intermediate_self_kd_detaches_final_teacher_and_trains_auxiliary_logits():
    torch.manual_seed(21)
    final_logits = torch.randn(2, 5, 5, requires_grad=True)
    auxiliary_logits = torch.randn(2, 4, 5, requires_grad=True)
    batch = _batch()
    loss_fn = IntermediateCTCSelfDistillationLoss(
        num_classes=5,
        blank_id=4,
        temperature=1.0,
    )

    loss = loss_fn(
        auxiliary_logits,
        final_logits,
        batch["gloss_ids"],
        torch.tensor([4, 3]),
        batch["student_lengths"],
        batch["gloss_lengths"],
    )

    assert torch.isfinite(loss)
    loss.backward()
    assert auxiliary_logits.grad is not None
    assert torch.count_nonzero(auxiliary_logits.grad).item() > 0
    assert final_logits.grad is None


def test_intermediate_self_kd_ignores_padded_frames():
    torch.manual_seed(22)
    final_logits = torch.randn(2, 5, 5)
    auxiliary_logits = torch.randn(2, 5, 5)
    changed_final = final_logits.clone()
    changed_auxiliary = auxiliary_logits.clone()
    changed_final[1, 3:] = 1000.0
    changed_auxiliary[1, 3:] = -1000.0
    batch = _batch()
    loss_fn = IntermediateCTCSelfDistillationLoss(
        num_classes=5,
        blank_id=4,
    )

    original = loss_fn(
        auxiliary_logits,
        final_logits,
        batch["gloss_ids"],
        batch["student_lengths"],
        batch["student_lengths"],
        batch["gloss_lengths"],
    )
    changed = loss_fn(
        changed_auxiliary,
        changed_final,
        batch["gloss_ids"],
        batch["student_lengths"],
        batch["student_lengths"],
        batch["gloss_lengths"],
    )

    torch.testing.assert_close(original, changed)


def test_multitask_loss_adds_weighted_encoder_self_kd():
    torch.manual_seed(23)
    objective = MultiTaskLoss(
        ctc_weight=1.0,
        kd_weight=0.0,
        feature_kd_weight=0.0,
        self_kd_weight=0.01,
        self_kd_temperature=1.0,
        ctc_blank=4,
        student_num_classes=5,
    )
    student_logits = torch.randn(2, 5, 5, requires_grad=True)
    encoder_logits = torch.randn(2, 5, 5, requires_grad=True)
    batch = _batch()

    losses = objective(
        student_logits=student_logits,
        auxiliary_logits={"encoder": encoder_logits},
        teacher_logits=None,
        teacher_lengths=torch.tensor([0, 0]),
        **batch,
    )

    assert "self_kd" in losses
    torch.testing.assert_close(
        losses["total"],
        losses["ctc"] + 0.01 * losses["self_kd"],
    )


def test_disabled_self_kd_does_not_require_auxiliary_logits():
    objective = MultiTaskLoss(
        kd_weight=0.0,
        feature_kd_weight=0.0,
        self_kd_weight=0.0,
        ctc_blank=4,
        student_num_classes=5,
    )

    losses = objective(
        student_logits=torch.randn(1, 3, 5, requires_grad=True),
        auxiliary_logits=None,
        teacher_logits=None,
        gloss_ids=torch.tensor([[1]]),
        student_lengths=torch.tensor([3]),
        teacher_lengths=torch.tensor([0]),
        gloss_lengths=torch.tensor([1]),
    )

    assert "self_kd" not in losses
    torch.testing.assert_close(losses["total"], losses["ctc"])
