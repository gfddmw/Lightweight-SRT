import numpy as np
import torch

from src.common.transforms.skeleton_transforms import TemporalCropOrPad
from src.student_model.tools.evaluate_wlasl_tta import (
    aggregate_view_logits,
)


def test_temporal_crop_ratio_selects_left_center_and_right_views():
    sequence = np.arange(10, dtype=np.float32).reshape(10, 1, 1)

    left = TemporalCropOrPad(
        target_len=4,
        random=False,
        crop_ratio=0.0,
    )(sequence)
    center = TemporalCropOrPad(
        target_len=4,
        random=False,
        crop_ratio=0.5,
    )(sequence)
    right = TemporalCropOrPad(
        target_len=4,
        random=False,
        crop_ratio=1.0,
    )(sequence)

    assert left[:, 0, 0].tolist() == [0, 1, 2, 3]
    assert center[:, 0, 0].tolist() == [3, 4, 5, 6]
    assert right[:, 0, 0].tolist() == [6, 7, 8, 9]


def test_tta_can_average_logits_or_probabilities():
    views = torch.tensor(
        [
            [[3.0, 0.0], [1.0, 2.0]],
            [[1.0, 2.0], [3.0, 0.0]],
        ]
    )

    mean_logits = aggregate_view_logits(views, method="logits")
    mean_probabilities = aggregate_view_logits(
        views,
        method="probabilities",
    )

    assert torch.equal(mean_logits, torch.tensor([[2.0, 1.0], [2.0, 1.0]]))
    assert torch.allclose(
        mean_probabilities.sum(dim=1),
        torch.ones(2),
    )
