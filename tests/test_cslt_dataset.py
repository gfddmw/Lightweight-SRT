import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn


class CSLTDatasetCacheOverrideTest(unittest.TestCase):
    def test_fused_and_hand_teacher_logits_are_loaded_and_padded_separately(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skeleton = root / "skeleton.npy"
            fused_dir = root / "fused" / "logits"
            hand_dir = root / "hand" / "logits"
            fused_dir.mkdir(parents=True)
            hand_dir.mkdir(parents=True)
            np.save(skeleton, np.zeros((12, 42, 9), dtype=np.float32))
            np.save(fused_dir / "sample.npy", np.full((3, 2005), 7.0, dtype=np.float32))
            np.save(hand_dir / "sample.npy", np.full((3, 2005), 9.0, dtype=np.float32))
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

            dataset = CSLTDataset(
                global_index_path=str(index_path),
                subset="train",
                load_teacher=False,
                teacher_logits_dir=str(fused_dir),
                load_teacher_logits=True,
                hand_teacher_logits_dir=str(hand_dir),
                load_hand_teacher_logits=True,
                teacher_num_classes=2005,
            )
            sample = dataset._load_sample(0)
            batch = cslt_collate_fn([sample])

            self.assertEqual(tuple(batch["teacher_logits"].shape), (1, 3, 2005))
            self.assertEqual(tuple(batch["hand_teacher_logits"].shape), (1, 3, 2005))
            self.assertEqual(batch["teacher_lengths"].tolist(), [3])
            self.assertEqual(batch["hand_teacher_lengths"].tolist(), [3])
            self.assertEqual(batch["teacher_logits"][0, 0, 0].item(), 7.0)
            self.assertEqual(batch["hand_teacher_logits"][0, 0, 0].item(), 9.0)

    def test_teacher_cache_directories_override_index_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skeleton = root / "skeleton.npy"
            old_feature = root / "old_feature.npy"
            old_logits = root / "old_logits.npy"
            feature_dir = root / "fresh" / "features"
            logits_dir = root / "fresh" / "logits"
            feature_dir.mkdir(parents=True)
            logits_dir.mkdir(parents=True)
            np.save(skeleton, np.zeros((4, 42, 9), dtype=np.float32))
            np.save(old_feature, np.zeros((2, 1024), dtype=np.float32))
            np.save(old_logits, np.zeros((2, 2001), dtype=np.float32))
            np.save(feature_dir / "sample.npy", np.full((3, 1024), 7.0, dtype=np.float32))
            np.save(logits_dir / "sample.npy", np.full((3, 2001), 9.0, dtype=np.float32))
            index_path = root / "index.json"
            index_path.write_text(
                json.dumps(
                    {
                        "sample": {
                            "subset": "train",
                            "skeleton": str(skeleton),
                            "teacher_feat": str(old_feature),
                            "teacher_logits": str(old_logits),
                            "gloss_ids": [4],
                            "sentence_ids_word": [1],
                            "sentence_ids_char": [1],
                        }
                    }
                ),
                encoding="utf-8",
            )
            dataset = CSLTDataset(
                global_index_path=str(index_path),
                subset="train",
                teacher_features_dir=str(feature_dir),
                teacher_logits_dir=str(logits_dir),
            )
            sample = dataset._load_sample(0)
            self.assertEqual(tuple(sample["teacher_feat"].shape), (3, 1024))
            self.assertEqual(tuple(sample["teacher_logits"].shape), (3, 2001))
            self.assertEqual(sample["teacher_feat"][0, 0].item(), 7.0)
            self.assertEqual(sample["teacher_logits"][0, 0].item(), 9.0)

    def test_evaluation_mode_does_not_read_teacher_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skeleton = root / "skeleton.npy"
            np.save(skeleton, np.zeros((4, 42, 9), dtype=np.float32))
            index_path = root / "index.json"
            index_path.write_text(
                json.dumps(
                    {
                        "sample": {
                            "subset": "dev",
                            "skeleton": str(skeleton),
                            "teacher_feat": str(root / "missing_feature.npy"),
                            "teacher_logits": str(root / "missing_logits.npy"),
                            "gloss_ids": [4],
                            "sentence_ids_word": [1],
                            "sentence_ids_char": [1],
                        }
                    }
                ),
                encoding="utf-8",
            )
            dataset = CSLTDataset(
                global_index_path=str(index_path),
                subset="dev",
                load_teacher=False,
            )
            sample = dataset._load_sample(0)
            batch = cslt_collate_fn([sample])

            self.assertEqual(tuple(batch["teacher_feats"].shape), (1, 0, 1024))
            self.assertEqual(tuple(batch["teacher_logits"].shape), (1, 0, 2001))
            self.assertEqual(batch["teacher_lengths"].tolist(), [0])

    def test_logits_only_mode_does_not_read_teacher_features(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skeleton = root / "skeleton.npy"
            logits = root / "logits.npy"
            np.save(skeleton, np.zeros((4, 42, 9), dtype=np.float32))
            np.save(logits, np.ones((3, 2001), dtype=np.float32))
            index_path = root / "index.json"
            index_path.write_text(
                json.dumps(
                    {
                        "sample": {
                            "subset": "train",
                            "skeleton": str(skeleton),
                            "teacher_feat": str(root / "missing_feature.npy"),
                            "teacher_logits": str(logits),
                            "gloss_ids": [4],
                            "sentence_ids_word": [1],
                            "sentence_ids_char": [1],
                        }
                    }
                ),
                encoding="utf-8",
            )

            dataset = CSLTDataset(
                global_index_path=str(index_path),
                subset="train",
                load_teacher=False,
                load_teacher_features=False,
                load_teacher_logits=True,
            )
            sample = dataset._load_sample(0)
            batch = cslt_collate_fn([sample])

            self.assertEqual(tuple(batch["teacher_feats"].shape), (1, 0, 1024))
            self.assertEqual(tuple(batch["teacher_logits"].shape), (1, 3, 2001))
            self.assertEqual(batch["teacher_lengths"].tolist(), [3])

    def test_student_native_teacher_logits_keep_2005_classes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skeleton = root / "skeleton.npy"
            logits = root / "logits.npy"
            np.save(skeleton, np.zeros((4, 42, 9), dtype=np.float32))
            np.save(logits, np.ones((3, 2005), dtype=np.float16))
            index_path = root / "index.json"
            index_path.write_text(
                json.dumps(
                    {
                        "sample": {
                            "subset": "train",
                            "skeleton": str(skeleton),
                            "teacher_feat": str(root / "missing_feature.npy"),
                            "teacher_logits": str(logits),
                            "gloss_ids": [4],
                            "sentence_ids_word": [1],
                            "sentence_ids_char": [1],
                        }
                    }
                ),
                encoding="utf-8",
            )

            dataset = CSLTDataset(
                global_index_path=str(index_path),
                subset="train",
                load_teacher=False,
                load_teacher_features=False,
                load_teacher_logits=True,
                teacher_num_classes=2005,
            )
            sample = dataset._load_sample(0)
            batch = cslt_collate_fn([sample])

            self.assertEqual(tuple(sample["teacher_logits"].shape), (3, 2005))
            self.assertEqual(tuple(batch["teacher_logits"].shape), (1, 3, 2005))

    def test_features_only_mode_does_not_read_teacher_logits(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skeleton = root / "skeleton.npy"
            features = root / "features.npy"
            np.save(skeleton, np.zeros((4, 42, 9), dtype=np.float32))
            np.save(features, np.ones((2, 1024), dtype=np.float32))
            index_path = root / "index.json"
            index_path.write_text(
                json.dumps(
                    {
                        "sample": {
                            "subset": "train",
                            "skeleton": str(skeleton),
                            "teacher_feat": str(features),
                            "teacher_logits": str(root / "missing_logits.npy"),
                            "gloss_ids": [4],
                            "sentence_ids_word": [1],
                            "sentence_ids_char": [1],
                        }
                    }
                ),
                encoding="utf-8",
            )

            dataset = CSLTDataset(
                global_index_path=str(index_path),
                subset="train",
                load_teacher=False,
                load_teacher_features=True,
                load_teacher_logits=False,
            )
            sample = dataset._load_sample(0)
            batch = cslt_collate_fn([sample])

            self.assertEqual(tuple(batch["teacher_feats"].shape), (1, 2, 1024))
            self.assertEqual(tuple(batch["teacher_logits"].shape), (1, 0, 2001))
            self.assertEqual(batch["teacher_lengths"].tolist(), [2])

    def test_holistic77_skeleton_directory_overrides_index_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            old_skeleton = root / "old_skeleton.npy"
            skeleton_dir = root / "holistic77"
            skeleton_dir.mkdir()
            np.save(old_skeleton, np.zeros((4, 42, 9), dtype=np.float32))
            np.save(
                skeleton_dir / "sample.npy",
                np.full((5, 77, 9), 3.0, dtype=np.float32),
            )
            index_path = root / "index.json"
            index_path.write_text(
                json.dumps(
                    {
                        "sample": {
                            "subset": "train",
                            "skeleton": str(old_skeleton),
                            "teacher_feat": str(root / "unused_feature.npy"),
                            "teacher_logits": str(root / "unused_logits.npy"),
                            "gloss_ids": [4],
                            "sentence_ids_word": [1],
                            "sentence_ids_char": [1],
                        }
                    }
                ),
                encoding="utf-8",
            )

            dataset = CSLTDataset(
                global_index_path=str(index_path),
                subset="train",
                skeleton_dir=str(skeleton_dir),
                expected_num_points=77,
                load_teacher=False,
            )
            sample = dataset._load_sample(0)

            self.assertEqual(tuple(sample["joints"].shape), (3, 5, 77))
            self.assertTrue(
                torch.equal(sample["joints"], torch.full((3, 5, 77), 3.0))
            )

    def test_hand42_directory_overlays_all_hand_modalities_in_holistic77(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            holistic_dir = root / "holistic77"
            hand_dir = root / "hand42"
            holistic_dir.mkdir()
            hand_dir.mkdir()
            holistic = np.full((5, 77, 9), -3.0, dtype=np.float32)
            hand42 = np.arange(5 * 42 * 9, dtype=np.float32).reshape(5, 42, 9)
            np.save(holistic_dir / "sample.npy", holistic)
            np.save(hand_dir / "sample.npy", hand42)
            index_path = root / "index.json"
            index_path.write_text(
                json.dumps(
                    {
                        "sample": {
                            "subset": "train",
                            "skeleton": str(root / "unused.npy"),
                            "teacher_feat": str(root / "unused_feature.npy"),
                            "teacher_logits": str(root / "unused_logits.npy"),
                            "gloss_ids": [4],
                            "sentence_ids_word": [1],
                            "sentence_ids_char": [1],
                        }
                    }
                ),
                encoding="utf-8",
            )

            dataset = CSLTDataset(
                global_index_path=str(index_path),
                subset="train",
                skeleton_dir=str(holistic_dir),
                hand42_skeleton_dir=str(hand_dir),
                expected_num_points=77,
                load_teacher=False,
            )
            sample = dataset._load_sample(0)

            reconstructed = torch.cat(
                [sample["joints"], sample["bones"], sample["motion"]],
                dim=0,
            ).permute(1, 2, 0)
            torch.testing.assert_close(
                reconstructed[:, 9:51, :],
                torch.from_numpy(hand42),
            )
            torch.testing.assert_close(
                reconstructed[:, :9, :],
                torch.full((5, 9, 9), -3.0),
            )
            torch.testing.assert_close(
                reconstructed[:, 51:, :],
                torch.full((5, 26, 9), -3.0),
            )

    def test_expected_point_count_rejects_incompatible_skeleton(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skeleton = root / "skeleton.npy"
            np.save(skeleton, np.zeros((4, 42, 9), dtype=np.float32))
            index_path = root / "index.json"
            index_path.write_text(
                json.dumps(
                    {
                        "sample": {
                            "subset": "dev",
                            "skeleton": str(skeleton),
                            "teacher_feat": str(root / "unused_feature.npy"),
                            "teacher_logits": str(root / "unused_logits.npy"),
                            "gloss_ids": [4],
                            "sentence_ids_word": [1],
                            "sentence_ids_char": [1],
                        }
                    }
                ),
                encoding="utf-8",
            )
            dataset = CSLTDataset(
                global_index_path=str(index_path),
                subset="dev",
                expected_num_points=77,
                load_teacher=False,
            )

            with self.assertRaisesRegex(ValueError, "expected 77"):
                dataset._load_sample(0)

    def test_cache_limit_zero_and_eviction_on_sync_miss(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            index = {}
            for i in range(3):
                p = root / f"s{i}.npy"
                np.save(p, np.full((4, 42, 9), float(i), dtype=np.float32))
                index[f"s{i}"] = {
                    "subset": "train",
                    "skeleton": str(p),
                    "gloss_ids": [4],
                    "sentence_ids_word": [1],
                    "sentence_ids_char": [1],
                }
            index_path = root / "index.json"
            index_path.write_text(json.dumps(index), encoding="utf-8")

            ds0 = CSLTDataset(
                global_index_path=str(index_path),
                subset="train",
                load_teacher=False,
                cache_limit=0,
            )
            for i in range(3):
                item = ds0[i]
                self.assertEqual(item["joints"][0, 0, 0].item(), float(i))
            self.assertEqual(len(ds0.cache), 0)
            self.assertIsNone(ds0.executor)

            ds1 = CSLTDataset(
                global_index_path=str(index_path),
                subset="train",
                load_teacher=False,
                cache_limit=1,
            )
            try:
                for i in range(3):
                    _ = ds1[i]
                    self.assertLessEqual(len(ds1.cache), 1)
            finally:
                if ds1.executor is not None:
                    ds1.executor.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
