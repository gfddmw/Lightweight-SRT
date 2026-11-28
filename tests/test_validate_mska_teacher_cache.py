import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

from scripts.evaluation import validate_mska_teacher_cache as validation
from src.common.teacher_cache import atomic_write_json, sha256_file


class MSKACacheValidationTest(unittest.TestCase):
    def _make_cache(self, root: Path, *, subset="dev", output_steps=2):
        (root / "features").mkdir(parents=True)
        (root / "logits").mkdir()
        skeleton_root = root / "skeletons"
        skeleton_root.mkdir()
        checkpoint = root / "best.pth"
        config = root / "config.yaml"
        teacher_gloss = root / "gloss2ids.pkl"
        student_gloss = root / "gloss_vocab.json"
        annotation = root / "CSL-Daily.dev"
        for path in (checkpoint, config, teacher_gloss, student_gloss, annotation):
            path.write_bytes(path.name.encode("utf-8"))
        sample_id = "sample"
        np.save(skeleton_root / f"{sample_id}.npy", np.zeros((5, 42, 9), np.float32))
        features = np.zeros((output_steps, 512), np.float16)
        logits = np.full((output_steps, 2005), -10.0, np.float16)
        logits[0, 4] = 10.0
        if output_steps > 1:
            logits[1, 2004] = 10.0
        np.save(root / "features" / f"{sample_id}.npy", features)
        np.save(root / "logits" / f"{sample_id}.npy", logits)
        preprocessing = {
            "input": "official-mska-csl-daily-hrnet-keypoints",
            "keypoint_layout": ["T", 133, 3],
            "image_size": [512, 512],
            "normalization": "x/512; (512-y)/512; xy=(xy-0.5)/0.5; confidence unchanged",
            "temporal_stride": 4,
            "max_chunk_frames": 400,
            "chunking": "contiguous <=400-frame chunks; last-frame replication per chunk",
            "temporal_alignment": "exact-ceil(T/4)",
        }
        global_index_path = root / "global_index.json"
        global_index = {sample_id: {"subset": "dev", "gloss_ids": [4]}}
        atomic_write_json(global_index_path, global_index)
        manifest = {
            "status": "complete",
            "subset": subset,
            "limited": False,
            "sample_ids": [sample_id],
            "checkpoint": {"path": str(checkpoint), "sha256": sha256_file(checkpoint)},
            "teacher": {
                "family": "mska-slr",
                "config": {"path": str(config), "sha256": sha256_file(config)},
                "gloss_dict": {
                    "path": str(teacher_gloss),
                    "sha256": sha256_file(teacher_gloss),
                },
                "gloss_vocab": {
                    "path": str(student_gloss),
                    "sha256": sha256_file(student_gloss),
                },
                "annotations": [
                    {"path": str(annotation), "sha256": sha256_file(annotation)}
                ],
            },
            "preprocessing": preprocessing,
            "output_branch": "official-fused-head-logits",
            "output": {"feature_dim": 512, "num_classes": 2005, "blank_id": 2004},
            "dataset": {
                "name": "CSL-Daily",
                "global_index": {
                    "path": str(global_index_path),
                    "sha256": sha256_file(global_index_path),
                },
                "student_skeleton_root": str(skeleton_root),
                "split_counts": {"train": 0, "dev": 1, "test": 0},
                "total_count": 1,
            },
            "temporal_lengths": {
                sample_id: {
                    "raw_frames": 5,
                    "student_output_steps": 2,
                    "teacher_output_steps": 2,
                }
            },
            "tensor_records": {
                sample_id: {
                    "features": {
                        "shape": [output_steps, 512],
                        "dtype": "float16",
                        "sha256": sha256_file(root / "features" / f"{sample_id}.npy"),
                    },
                    "logits": {
                        "shape": [output_steps, 2005],
                        "dtype": "float16",
                        "sha256": sha256_file(root / "logits" / f"{sample_id}.npy"),
                    },
                }
            },
        }
        atomic_write_json(root / "manifest.json", manifest)
        return skeleton_root, global_index, global_index_path

    def test_evaluate_dev_cache_computes_wer_and_exact_time_alignment(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "cache"
            skeleton_root, index, _ = self._make_cache(root)

            with mock.patch.dict(
                "src.common.teacher_cache.MSKA_CSL_DAILY_SPLIT_COUNTS",
                {"train": 0, "dev": 1, "test": 0},
                clear=True,
            ):
                metrics = validation.evaluate_dev_cache(
                    root,
                    index,
                    skeleton_root=skeleton_root,
                    beam_width=3,
                    token_top_k=5,
                )

            self.assertEqual(metrics["greedy_wer"], 0.0)
            self.assertEqual(metrics["beam_wer"], 0.0)
            self.assertTrue(metrics["exact_time_alignment"])
            self.assertEqual(metrics["time_alignment_mismatches"], 0)

    def test_evaluate_dev_cache_rejects_teacher_time_mismatch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "cache"
            skeleton_root, index, _ = self._make_cache(root, output_steps=1)
            with mock.patch.dict(
                "src.common.teacher_cache.MSKA_CSL_DAILY_SPLIT_COUNTS",
                {"train": 0, "dev": 1, "test": 0},
                clear=True,
            ):
                with self.assertRaisesRegex(ValueError, "time length"):
                    validation.evaluate_dev_cache(root, index, skeleton_root=skeleton_root)

    def test_quality_gate_requires_wer_time_and_all_split_for_training(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "cache"
            skeleton_root, index, _ = self._make_cache(root, subset="all")
            with mock.patch.dict(
                "src.common.teacher_cache.MSKA_CSL_DAILY_SPLIT_COUNTS",
                {"train": 0, "dev": 1, "test": 0},
                clear=True,
            ):
                metrics = validation.evaluate_dev_cache(root, index, skeleton_root=skeleton_root)

            gate = validation.make_quality_gate(
                root / "manifest.json",
                metrics,
                max_greedy_wer=35.0,
                max_beam_wer=30.0,
            )

            self.assertTrue(gate["passed"])
            self.assertTrue(gate["training_eligible"])
            self.assertTrue(gate["checks"]["exact_time_alignment"])

            metrics["exact_time_alignment"] = False
            metrics["time_alignment_mismatches"] = 1
            failed = validation.make_quality_gate(
                root / "manifest.json",
                metrics,
                max_greedy_wer=35.0,
                max_beam_wer=30.0,
            )
            self.assertFalse(failed["passed"])
            self.assertFalse(failed["training_eligible"])

    def test_rejects_truncated_or_different_global_index(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "cache"
            skeleton_root, index, global_index_path = self._make_cache(root)
            global_index_path.write_text(
                json.dumps({"other": {"subset": "dev", "gloss_ids": [4]}}),
                encoding="utf-8",
            )
            with mock.patch.dict(
                "src.common.teacher_cache.MSKA_CSL_DAILY_SPLIT_COUNTS",
                {"train": 0, "dev": 1, "test": 0},
                clear=True,
            ):
                with self.assertRaisesRegex(RuntimeError, "global index SHA256"):
                    validation.evaluate_dev_cache(root, index, skeleton_root=skeleton_root)

    def test_rejects_tampered_cached_logits(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "cache"
            skeleton_root, index, _ = self._make_cache(root)
            logits_path = root / "logits" / "sample.npy"
            np.save(logits_path, np.zeros((2, 2005), np.float16))
            with mock.patch.dict(
                "src.common.teacher_cache.MSKA_CSL_DAILY_SPLIT_COUNTS",
                {"train": 0, "dev": 1, "test": 0},
                clear=True,
            ):
                with self.assertRaisesRegex(RuntimeError, "tensor SHA256"):
                    validation.evaluate_dev_cache(root, index, skeleton_root=skeleton_root)


if __name__ == "__main__":
    unittest.main()
