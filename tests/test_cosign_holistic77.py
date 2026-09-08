import pytest
import torch

from src.common.cosign_holistic77 import (
    COSIGN77_MODES,
    COSIGN77_PART_SIZES,
    COSIGN77_SPLITS,
    build_cosign77_adjacencies,
    pack_cosign_holistic77,
    pad_cosign_sequences,
)


def test_pack_reorders_holistic77_and_builds_bidirectional_motion():
    joints = torch.zeros(1, 3, 3, 77, 1)
    joints[0, 0, :, :, 0] = torch.arange(77).view(1, 77)
    joints[0, 1, :, :, 0] = torch.arange(3).view(3, 1)

    packed = pack_cosign_holistic77(joints, normalize=False)

    assert packed.shape == (1, 3, 77, 6)
    assert COSIGN77_SPLITS == (9, 30, 51, 71, 77)
    assert COSIGN77_MODES == ("body9", "hand21", "face20", "mouth6")
    assert COSIGN77_PART_SIZES == (9, 21, 21, 20, 6)
    torch.testing.assert_close(packed[0, :, :51, 0], joints[0, 0, :, :51, 0])
    torch.testing.assert_close(packed[0, 0, :, 2:4], torch.zeros(77, 2))
    torch.testing.assert_close(packed[0, 1:, :, 3], torch.ones(2, 77))
    torch.testing.assert_close(packed[0, -1, :, 4:6], torch.zeros(77, 2))
    torch.testing.assert_close(packed[0, :-1, :, 5], -torch.ones(2, 77))


def test_pack_normalizes_each_semantic_part_around_its_root():
    joints = torch.ones(1, 3, 2, 77, 1)
    packed = pack_cosign_holistic77(joints, normalize=True)

    torch.testing.assert_close(packed[..., :2], torch.zeros_like(packed[..., :2]))


def test_pack_masks_collate_padding_before_building_motion():
    joints = torch.zeros(1, 3, 4, 77, 1)
    joints[:, :2, 0, :, 0] = 1.0
    joints[:, :2, 1, :, 0] = 2.0

    packed = pack_cosign_holistic77(
        joints,
        lengths=torch.tensor([2]),
        normalize=False,
    )

    torch.testing.assert_close(packed[0, 1, :, 4:6], torch.zeros(77, 2))
    torch.testing.assert_close(packed[0, 2:], torch.zeros(2, 77, 6))


@pytest.mark.parametrize(
    "shape",
    [
        (1, 3, 4, 76, 1),
        (1, 1, 4, 77, 1),
        (1, 3, 4, 77, 2),
        (1, 3, 4, 77),
    ],
)
def test_pack_rejects_incompatible_student_tensors(shape):
    with pytest.raises(ValueError, match="holistic77"):
        pack_cosign_holistic77(torch.zeros(*shape))


def test_padding_replicates_boundaries_and_tracks_per_sample_lengths():
    packed = torch.arange(2 * 5 * 77 * 6, dtype=torch.float32).reshape(2, 5, 77, 6)
    padded, padded_lengths = pad_cosign_sequences(
        packed,
        torch.tensor([3, 5]),
        boundary=2,
        length_multiple=4,
    )

    assert padded_lengths.tolist() == [8, 12]
    assert padded.shape == (2, 12, 77, 6)
    torch.testing.assert_close(padded[0, 0], packed[0, 0])
    torch.testing.assert_close(padded[0, 2:5], packed[0, :3])
    torch.testing.assert_close(padded[0, 5:], packed[0, 2].expand(7, -1, -1))


def test_cosign77_group_adjacencies_match_part_sizes():
    adjacencies = build_cosign77_adjacencies()

    assert set(adjacencies) == {"body9", "hand21", "face20", "mouth6"}
    for mode, size in zip(COSIGN77_MODES, (9, 21, 20, 6)):
        adjacency = adjacencies[mode]
        assert adjacency.shape == (2, size, size)
        assert torch.isfinite(adjacency).all()
        assert torch.count_nonzero(adjacency[0].diag()) == size
