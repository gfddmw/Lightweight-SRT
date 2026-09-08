import torch

from src.student_model.tools.calibrate_wlasl_fusion import (
    fuse_branch_logits,
    optimize_fusion_logits,
)


def test_fusion_calibration_upweights_the_informative_branch():
    labels = torch.tensor([0, 1, 0, 1])
    informative = torch.tensor(
        [[5.0, 0.0], [0.0, 5.0], [4.0, 0.0], [0.0, 4.0]]
    )
    misleading = torch.tensor(
        [[0.0, 4.0], [4.0, 0.0], [0.0, 3.0], [3.0, 0.0]]
    )
    neutral = torch.zeros_like(informative)
    branches = torch.stack([informative, misleading, neutral], dim=1)
    initial = torch.zeros(3)

    optimized, history = optimize_fusion_logits(
        branches,
        labels,
        initial,
        max_iter=80,
    )
    weights = torch.softmax(optimized, dim=0)
    predictions = fuse_branch_logits(branches, optimized).argmax(dim=1)

    assert weights[0] > 0.9
    assert torch.equal(predictions, labels)
    assert history["final_loss"] < history["initial_loss"]


def test_fuse_branch_logits_uses_softmax_normalized_weights():
    branches = torch.tensor([[[1.0], [3.0], [9.0]]])
    raw_weights = torch.tensor([0.0, 0.0, float("-inf")])

    fused = fuse_branch_logits(branches, raw_weights)

    assert torch.equal(fused, torch.tensor([[2.0]]))
