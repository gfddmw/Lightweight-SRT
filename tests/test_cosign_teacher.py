from pathlib import Path

import pytest
import torch

from src.teacher_model.cosign_teacher import (
    CSLDailyCoSignTeacher,
    build_cosign_checkpoint,
    cosign_ctc_loss,
    load_cosign_checkpoint,
)


def _tiny_teacher(num_classes=10):
    return CSLDailyCoSignTeacher(
        num_classes=num_classes,
        hidden_size=8,
        stage_specs=((4, 1),),
        temporal_kernel=3,
        conv_type="K3-P2",
        boundary_padding=2,
    )


def test_teacher_exposes_native_logits_features_and_reduced_lengths():
    model = _tiny_teacher().eval()
    joints = torch.randn(2, 3, 8, 77, 1)

    with torch.inference_mode():
        output = model(joints, torch.tensor([8, 5]))

    assert output["lengths"].tolist() == [6, 5]
    assert output["logits"].shape == (2, 6, 10)
    assert output["features"].shape == (2, 6, 8)
    assert output["conv_logits"].shape == (2, 6, 10)
    assert torch.isfinite(output["logits"]).all()


def test_teacher_ctc_loss_uses_native_blank_and_backpropagates():
    model = _tiny_teacher()
    output = model(torch.randn(2, 3, 8, 77, 1), torch.tensor([8, 5]))
    targets = torch.tensor([[1, 2], [3, 0]])

    loss, components = cosign_ctc_loss(
        output,
        targets,
        torch.tensor([2, 1]),
        blank_id=9,
        auxiliary_weight=0.25,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert set(components) == {"sequence_ctc", "convolutional_ctc"}
    assert model.classifier.weight.grad is not None


def test_teacher_rejects_blank_inside_valid_targets():
    model = _tiny_teacher()
    output = model(torch.randn(1, 3, 6, 77, 1), torch.tensor([6]))

    with pytest.raises(ValueError, match="blank"):
        cosign_ctc_loss(
            output,
            torch.tensor([[1, 9]]),
            torch.tensor([2]),
            blank_id=9,
        )


def test_cosign_checkpoint_round_trip_is_strict(tmp_path: Path):
    source = _tiny_teacher()
    optimizer = torch.optim.AdamW(source.parameters(), lr=1e-4)
    checkpoint = tmp_path / "teacher.pt"
    torch.save(
        build_cosign_checkpoint(
            source,
            optimizer=optimizer,
            epoch=3,
            dev_wer=37.5,
            config={"hidden_size": 8},
        ),
        checkpoint,
    )
    target = _tiny_teacher()

    metadata = load_cosign_checkpoint(target, checkpoint)

    assert metadata["epoch"] == 3
    assert metadata["dev_wer"] == 37.5
    for source_value, target_value in zip(
        source.state_dict().values(), target.state_dict().values()
    ):
        torch.testing.assert_close(source_value, target_value)
