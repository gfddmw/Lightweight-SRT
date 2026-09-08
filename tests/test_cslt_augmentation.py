import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.common.datasets.cslt_dataset import CSLTDataset
from src.common.transforms.cslt_augment import SkeletonSpatialAugment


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


if __name__ == "__main__":
    unittest.main()
