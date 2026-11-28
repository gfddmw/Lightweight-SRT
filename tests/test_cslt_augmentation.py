import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import pytest

from src.common.datasets.cslt_dataset import CSLTDataset
from src.common.transforms.cslt_augment import SkeletonSpatialAugment
from src.common.transforms import cslt_augment
from src.common.datasets.cslt_dataset import cslt_collate_fn
from src.common.skeleton_layouts import compute_bones


def temporal_sample(length=12, points=42, gloss=(4, 5)):
    joints = torch.arange(3 * length * points, dtype=torch.float32).reshape(3, length, points) + 1
    return {"joints": joints, "bones": torch.full_like(joints, -1),
            "motion": torch.full_like(joints, -2), "gloss_ids": torch.tensor(gloss)}


def temporal(**kwargs):
    return cslt_augment.SkeletonTemporalAugment(**kwargs)


def test_temporal_identity_keeps_joints_bitwise_and_recomputes_vectors():
    sample = temporal_sample()
    result = temporal(length_min=1, length_max=1)(sample)
    assert torch.equal(result["joints"], sample["joints"])
    assert result["joints"].data_ptr() != sample["joints"].data_ptr()
    assert torch.equal(result["gloss_ids"], sample["gloss_ids"])
    assert result["input_length"] == 12
    assert torch.count_nonzero(result["motion"][:, 0]) == 0
    assert torch.equal(result["motion"][:, 1:], result["joints"][:, 1:] - result["joints"][:, :-1])
    assert torch.equal(sample["bones"], torch.full_like(sample["bones"], -1))


@pytest.mark.parametrize("layout,points", [("hand42", 42), ("holistic77", 77)])
def test_temporal_resamples_whole_sequence_and_uses_real_bone_parents(layout, points):
    sample = temporal_sample(points=points)
    result = temporal(length_min=1.5, length_max=1.5, layout=layout)(sample)
    expected = torch.nn.functional.interpolate(sample["joints"].permute(0, 2, 1), size=18, mode="linear", align_corners=True).permute(0, 2, 1)
    assert torch.equal(result["joints"], expected)
    assert torch.equal(result["joints"][:, (0, -1)], sample["joints"][:, (0, -1)])
    expected_bones = compute_bones(expected.permute(1, 2, 0).numpy(), layout)
    assert torch.equal(result["bones"], torch.from_numpy(expected_bones).permute(2, 0, 1))
    assert result["input_length"] == 18
    assert torch.equal(result["motion"][:, 1:], expected[:, 1:] - expected[:, :-1])


def test_temporal_shortening_respects_adjacent_repeated_ctc_labels():
    sample = temporal_sample(length=20, gloss=(4, 4, 5, 5))
    # Four labels plus two blanks require six outputs; original has only five.
    with pytest.raises(ValueError, match="CTC"):
        temporal(length_min=.8, length_max=.8)(sample)
    sample = temporal_sample(length=24, gloss=(4, 4, 5, 5))
    result = temporal(length_min=.5, length_max=.5)(sample)
    assert result["input_length"] == 21
    assert (result["input_length"] + 3) // 4 >= 6
    assert torch.equal(result["gloss_ids"], sample["gloss_ids"])


def test_temporal_preserve_policy_marks_infeasible_original_without_resampling():
    sample = temporal_sample(length=10, gloss=(1, 2, 3, 4))
    transform = temporal(length_min=2, length_max=2, infeasible_policy="preserve")
    result = transform(sample)
    assert result["input_length"] == 10
    assert result["temporal_ctc_infeasible"] is True
    for key in ("joints", "bones", "motion"):
        assert torch.equal(result[key], sample[key])
        assert result[key].data_ptr() != sample[key].data_ptr()
    assert torch.equal(result["gloss_ids"], sample["gloss_ids"])
    assert "temporal_ctc_infeasible" not in sample
    feasible = transform(temporal_sample())
    assert feasible["input_length"] == 24
    assert not feasible.get("temporal_ctc_infeasible", False)


def test_temporal_rejects_unknown_infeasible_policy():
    with pytest.raises(ValueError, match="infeasible_policy"):
        temporal(infeasible_policy="pad")


def test_temporal_does_not_interpolate_across_missing_keypoints():
    sample = temporal_sample(length=3, gloss=())
    sample["joints"][:, 1, 0] = 0
    result = temporal(length_min=5 / 3, length_max=5 / 3)(sample)
    assert torch.count_nonzero(result["joints"][:, 1:4, 0]) == 0
    assert torch.equal(result["joints"][:, (0, -1)], sample["joints"][:, (0, -1)])


def test_temporal_exact_integer_source_ignores_missing_next_neighbor():
    sample = temporal_sample(length=31)
    sample["joints"][:, 16, 0] = 0
    result = temporal(length_min=27 / 31, length_max=27 / 31)(sample)
    # Output 13 maps exactly to source 15, so source 16 is not a neighbor.
    assert result["input_length"] == 27
    assert torch.equal(result["joints"][:, 13, 0], sample["joints"][:, 15, 0])


def test_disabled_temporal_keeps_cached_teacher_and_original_streams():
    sample = temporal_sample()
    sample["teacher_feat"] = torch.ones(3, 8)
    transform = temporal(probability=0)
    assert not transform.changes_time
    result = transform(sample)
    for key in ("joints", "bones", "motion", "teacher_feat"):
        assert torch.equal(result[key], sample[key])
    assert result["input_length"] == 12


def test_temporal_accepts_two_coordinate_channels_and_single_frame():
    sample = temporal_sample(length=1, gloss=(4,))
    for key in ("joints", "bones", "motion"):
        sample[key] = sample[key][:2]
    result = temporal(length_min=2, length_max=2)(sample)
    assert result["joints"].shape == (2, 2, 42)
    assert torch.equal(result["joints"][:, 0], result["joints"][:, 1])
    assert torch.count_nonzero(result["motion"]) == 0


@pytest.mark.parametrize("shape", [(3, 0, 42), (3, 12, 77), (1, 12, 42), (3, 12)])
def test_temporal_rejects_malformed_stream_shapes(shape):
    sample = temporal_sample()
    for key in ("joints", "bones", "motion"):
        sample[key] = torch.ones(shape)
    with pytest.raises(ValueError):
        temporal()(sample)


def test_composition_applies_spatial_before_temporal_and_propagates_timing():
    sample = temporal_sample()
    spatial = SkeletonSpatialAugment(probability=1, rotation_degrees=0,
                                     scale_min=2, scale_max=2, translation=0)
    temporal_transform = temporal(length_min=1.5, length_max=1.5)
    composed = cslt_augment.ComposeSkeletonTransforms([spatial, temporal_transform])
    expected = temporal_transform(spatial(sample))
    result = composed(sample)
    for key in ("joints", "bones", "motion"):
        assert torch.equal(result[key], expected[key])
    assert not cslt_augment.ComposeSkeletonTransforms([spatial, temporal(probability=0)]).changes_time


@pytest.mark.parametrize("key", ["teacher_feat", "teacher_logits", "hand_teacher_logits"])
def test_temporal_rejects_loaded_teacher_caches_even_if_probability_skips(key):
    sample = temporal_sample()
    sample[key] = torch.zeros(3, 8)
    with pytest.raises(ValueError, match="teacher"):
        temporal(probability=.01)(sample)


@pytest.mark.parametrize("kwargs", [{"length_min": 0}, {"length_min": 2, "length_max": 1},
                                      {"length_max": float("nan")}, {"length_min": float("inf")},
                                      {"probability": float("nan")}, {"layout": "wrong"}])
def test_temporal_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        temporal(**kwargs)


@pytest.mark.parametrize("key", ["rotation_degrees", "scale_min", "scale_max", "translation"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_spatial_rejects_nonfinite_configuration(key, value):
    with pytest.raises(ValueError):
        SkeletonSpatialAugment(**{key: value})


def create_dataset(tmp_path, subset="train", **kwargs):
    path = tmp_path / "skeleton.npy"
    np.save(path, np.ones((12, 42, 9), dtype=np.float32))
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"sample": {"subset": subset, "skeleton": str(path),
                     "gloss_ids": [4, 5], "sentence_ids_word": [1], "sentence_ids_char": [1]}}), encoding="utf-8")
    return CSLTDataset(global_index_path=str(index), subset=subset, load_teacher=False, **kwargs)


@pytest.mark.parametrize("subset", ["dev", "test"])
def test_dataset_rejects_transforms_on_evaluation_subsets(tmp_path, subset):
    with pytest.raises(ValueError, match="train"):
        create_dataset(tmp_path, subset, transform=SkeletonSpatialAugment())


@pytest.mark.parametrize("load_flag", ["load_teacher_features", "load_teacher_logits", "load_hand_teacher_logits"])
def test_dataset_rejects_temporal_teacher_cache_configuration(tmp_path, load_flag):
    composed = cslt_augment.ComposeSkeletonTransforms([SkeletonSpatialAugment(), temporal()])
    assert composed.changes_time
    with pytest.raises(ValueError, match="teacher"):
        create_dataset(tmp_path, transform=composed, **{load_flag: True})


def test_dataset_temporal_precedes_padding_and_leaves_cache_intact(tmp_path):
    dataset = create_dataset(tmp_path, transform=temporal(length_min=1.5, length_max=1.5))
    try:
        first = dataset[0]
        first["gloss_ids"].fill_(9)
        first["joints"].fill_(8)
        second = dataset[0]
        assert second["input_length"] == 18
        assert second["joints"].shape == (3, 18, 42)
        assert torch.equal(second["gloss_ids"], torch.tensor([4, 5]))
        assert dataset.cache["sample"]["joints"].shape == (3, 12, 42)
        assert torch.equal(dataset.cache["sample"]["joints"], torch.ones(3, 12, 42))
        batch = cslt_collate_fn([second])
        assert batch["input_lengths"].tolist() == [18]
        assert batch["joints"].shape == (1, 3, 18, 42, 1)
    finally:
        dataset.executor.shutdown(wait=True)


class SkeletonSpatialAugmentTest(unittest.TestCase):
    def test_scale_is_consistent_and_missing_joints_stay_zero(self):
        joints = torch.tensor(
            [
                [[1.0, 0.0], [3.0, 0.0]],
                [[2.0, 0.0], [4.0, 0.0]],
                [[0.0, 0.0], [0.0, 0.0]],
            ]
        )
        bones = torch.ones_like(joints)
        motion = torch.full_like(joints, 2.0)
        sample = {"joints": joints, "bones": bones, "motion": motion, "vid": "sample"}
        transform = SkeletonSpatialAugment(
            probability=1.0,
            rotation_degrees=0.0,
            scale_min=2.0,
            scale_max=2.0,
            translation=0.0,
        )

        augmented = transform(sample)

        self.assertTrue(
            torch.equal(
                augmented["joints"],
                torch.tensor(
                    [
                        [[0.0, 0.0], [4.0, 0.0]],
                        [[1.0, 0.0], [5.0, 0.0]],
                        [[0.0, 0.0], [0.0, 0.0]],
                    ]
                ),
            )
        )
        self.assertTrue(torch.equal(augmented["bones"], bones * 2.0))
        self.assertTrue(torch.equal(augmented["motion"], motion * 2.0))
        self.assertTrue(torch.equal(sample["joints"], joints))
        self.assertIsNot(augmented, sample)

    def test_invalid_ranges_are_rejected(self):
        with self.assertRaises(ValueError):
            SkeletonSpatialAugment(probability=1.1)
        with self.assertRaises(ValueError):
            SkeletonSpatialAugment(scale_min=1.1, scale_max=0.9)
        with self.assertRaises(ValueError):
            SkeletonSpatialAugment(translation=-0.1)


class DatasetTransformTest(unittest.TestCase):
    def test_transform_runs_after_cache_lookup_without_mutating_cached_sample(self):
        class CountingTransform:
            def __init__(self):
                self.calls = 0

            def __call__(self, sample):
                self.calls += 1
                transformed = dict(sample)
                transformed["joints"] = sample["joints"].clone() + self.calls
                return transformed

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skeleton = root / "skeleton.npy"
            np.save(skeleton, np.ones((4, 42, 9), dtype=np.float32))
            index_path = root / "index.json"
            index_path.write_text(
                json.dumps(
                    {
                        "sample": {
                            "subset": "train",
                            "skeleton": str(skeleton),
                            "gloss_ids": [4],
                            "sentence_ids_word": [1],
                            "sentence_ids_char": [1],
                        }
                    }
                ),
                encoding="utf-8",
            )
            transform = CountingTransform()
            dataset = CSLTDataset(
                global_index_path=str(index_path),
                subset="train",
                load_teacher=False,
                cache_limit=1,
                transform=transform,
            )

            first = dataset[0]
            second = dataset[0]
            dataset.executor.shutdown(wait=True)

            self.assertEqual(transform.calls, 2)
            self.assertEqual(first["joints"][0, 0, 0].item(), 2.0)
            self.assertEqual(second["joints"][0, 0, 0].item(), 3.0)
            self.assertEqual(dataset.cache["sample"]["joints"][0, 0, 0].item(), 1.0)


@pytest.mark.parametrize("layout,points", [("hand42", 42), ("holistic77", 77)])
def test_time_mask_preserves_length_and_rebuilds_bones_and_motion(layout, points):
    torch.manual_seed(123)
    sample = temporal_sample(length=40, points=points)
    transform = cslt_augment.SkeletonTimeMask(
        probability=1.0, max_masks=2, max_mask_ratio=0.1, layout=layout
    )
    assert transform.changes_time is False
    result = transform(sample)
    assert result["input_length"] == 40
    assert result["joints"].shape == (3, 40, points)
    # At least 1 frame masked and at most 2 * 4 = 8 frames masked.
    zero_frames = (result["joints"].abs().sum(dim=(0, 2)) == 0).sum().item()
    assert 1 <= zero_frames <= 8
    expected_bones = compute_bones(result["joints"].permute(1, 2, 0).numpy(), layout)
    assert torch.equal(result["bones"], torch.from_numpy(expected_bones).permute(2, 0, 1))
    assert torch.count_nonzero(result["motion"][:, 0]) == 0
    assert torch.equal(result["motion"][:, 1:], result["joints"][:, 1:] - result["joints"][:, :-1])
    # Original sample untouched.
    assert torch.equal(sample["bones"], torch.full_like(sample["bones"], -1))


@pytest.mark.parametrize("layout,points", [("hand42", 42), ("holistic77", 77)])
def test_joint_drop_rebuilds_streams_and_covers_both_modes(layout, points):
    torch.manual_seed(42)
    sample = temporal_sample(length=40, points=points)
    transform = cslt_augment.SkeletonJointDrop(
        probability=1.0, min_fingers=1, max_fingers=3, hand_frame_drop_ratio=0.05, layout=layout
    )
    assert transform.changes_time is False
    saw_finger_drop = False
    saw_hand_burst = False
    for _ in range(30):
        result = transform(sample)
        assert result["input_length"] == 40
        expected_bones = compute_bones(result["joints"].permute(1, 2, 0).numpy(), layout)
        assert torch.equal(result["bones"], torch.from_numpy(expected_bones).permute(2, 0, 1))
        assert torch.equal(result["motion"][:, 1:], result["joints"][:, 1:] - result["joints"][:, :-1])
        zero_joints_all_frames = (result["joints"].abs().sum(dim=(0, 1)) == 0).sum().item()
        if zero_joints_all_frames in (4, 8, 12):
            saw_finger_drop = True
        else:
            # Hand burst mode zeroes 21 joints for ~2 frames.
            zero_mask = result["joints"].abs().sum(dim=0) == 0
            assert zero_mask.sum().item() == 21 * 2
            saw_hand_burst = True
    assert saw_finger_drop and saw_hand_burst


def test_compose_spatial_temporal_time_mask_joint_drop():
    torch.manual_seed(9)
    sample = temporal_sample(length=32, points=42, gloss=(4, 5, 6))
    composed = cslt_augment.ComposeSkeletonTransforms([
        SkeletonSpatialAugment(probability=1.0, rotation_degrees=10.0, scale_min=0.9, scale_max=1.1, translation=0.02),
        cslt_augment.SkeletonTemporalAugment(probability=1.0, length_min=0.7, length_max=1.3, layout="hand42"),
        cslt_augment.SkeletonTimeMask(probability=1.0, max_masks=2, max_mask_ratio=0.1, layout="hand42"),
        cslt_augment.SkeletonJointDrop(probability=1.0, min_fingers=1, max_fingers=3, layout="hand42"),
    ])
    assert composed.changes_time is True
    result = composed(sample)
    T = result["input_length"]
    assert (T - 1) // 4 + 1 >= 3
    expected_bones = compute_bones(result["joints"].permute(1, 2, 0).numpy(), "hand42")
    assert torch.allclose(result["bones"], torch.from_numpy(expected_bones).permute(2, 0, 1), atol=1e-5)
    assert torch.allclose(result["motion"][:, 1:], result["joints"][:, 1:] - result["joints"][:, :-1], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
