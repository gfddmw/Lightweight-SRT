import random

import numpy as np
import torch

from src.teacher_model.cosign_teacher import CSLDailyCoSignTeacher
from src.teacher_model.train_cosign_csldaily import (
    build_parser,
    greedy_decode_batch,
    set_random_seed,
    train_one_batch,
)


def _tiny_teacher():
    return CSLDailyCoSignTeacher(
        num_classes=10,
        hidden_size=8,
        stage_specs=((4, 1),),
        temporal_kernel=3,
        conv_type="K3-P2",
        boundary_padding=2,
    )


def test_random_seed_repeats_python_numpy_and_torch():
    set_random_seed(17)
    first = (random.random(), np.random.rand(), torch.rand(2))
    set_random_seed(17)
    second = (random.random(), np.random.rand(), torch.rand(2))

    assert first[0] == second[0]
    assert first[1] == second[1]
    torch.testing.assert_close(first[2], second[2])


def test_greedy_decode_uses_native_blank_and_valid_lengths():
    logits = torch.full((2, 5, 6), -10.0)
    logits[0, torch.arange(5), torch.tensor([1, 1, 5, 2, 3])] = 10.0
    logits[1, torch.arange(5), torch.tensor([4, 5, 4, 3, 2])] = 10.0

    decoded = greedy_decode_batch(logits, torch.tensor([4, 3]), blank_id=5)

    assert decoded == [[1, 2], [4, 4]]


def test_one_cpu_batch_updates_teacher_and_reports_losses():
    model = _tiny_teacher()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.classifier.weight.detach().clone()
    batch = {
        "joints": torch.randn(2, 3, 8, 77, 1),
        "input_lengths": torch.tensor([8, 7]),
        "gloss_ids": torch.tensor([[1, 2], [3, 0]]),
        "gloss_lengths": torch.tensor([2, 1]),
    }

    metrics = train_one_batch(
        model,
        batch,
        optimizer,
        device=torch.device("cpu"),
        blank_id=9,
        auxiliary_weight=0.25,
        use_amp=False,
    )

    assert set(metrics) == {"loss", "sequence_ctc", "convolutional_ctc"}
    assert all(np.isfinite(value) for value in metrics.values())
    assert not torch.equal(before, model.classifier.weight.detach())


def test_parser_defaults_to_native_csldaily_contract():
    args = build_parser().parse_args([])

    assert args.num_classes == 2005
    assert args.blank_id == 2004
    assert args.skeleton_dir.endswith("skeletons77")
    assert args.hand42_skeleton_dir.endswith("skeletons")
