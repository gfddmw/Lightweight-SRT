import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.evaluation.validate_slowfastsign_teacher_cache import (
    evaluate_dev_cache,
    make_quality_gate,
)
from src.common.teacher_cache import atomic_write_json, manifest_sha256, sha256_file


class SlowFastSignQualityGateTest(unittest.TestCase):
    def _make_cache(
        self,
        root: Path,
        *,
        subset: str = "all",
        input_source: str = "official-csl-daily-frames-256x256",
    ):
        (root / "features").mkdir()
        (root / "logits").mkdir()
        checkpoint = root / "teacher.pt"
        teacher_gloss = root / "teacher.npy"
        student_gloss = root / "student.json"
        checkpoint.write_bytes(b"checkpoint")
        np.save(teacher_gloss, {"甲": [1], "乙": [2]}, allow_pickle=True)
        student_gloss.write_text('{"vocab":{"甲":4,"乙":5}}', encoding="utf-8")
        manifest = {
            "schema_version": 2,
            "status": "complete",
            "subset": subset,
            "sample_ids": ["dev-a", "dev-b"],
            "checkpoint": {"path": str(checkpoint), "sha256": sha256_file(checkpoint)},
            "teacher": {
                "family": "slowfastsign",
                "gloss_dict": {"path": str(teacher_gloss), "sha256": sha256_file(teacher_gloss)},
                "gloss_vocab": {"path": str(student_gloss), "sha256": sha256_file(student_gloss)},
            },
            "output": {"blank_id": 2004, "feature_dim": 1024, "num_classes": 2005},
            "preprocessing": {
                "input": input_source,
                "frame_size": [256, 256],
                "top_crop_rows": 40,
                "post_crop_resize": [256, 256],
                "center_crop": [224, 224],
                "normalization": "(x/255-0.45)/0.225",
            },
        }
        if input_source == "mp4-derived-csl-daily-video":
            manifest["preprocessing"].update(
                {
                    "decoder": "OpenCV VideoCapture BGR->RGB",
                    "decoded_frame_resize": [256, 256],
                    "decoded_frame_resize_interpolation": "INTER_LANCZOS4",
                    "video_extension": ".mp4",
                }
            )
        atomic_write_json(root / "manifest.json", manifest)
        index = {
            "dev-a": {"subset": "dev", "gloss_ids": [4]},
            "dev-b": {"subset": "dev", "gloss_ids": [5]},
        }
        for sample_id, token in [("dev-a", 4), ("dev-b", 5)]:
            features = np.zeros((3, 1024), dtype=np.float16)
            logits = np.full((3, 2005), -8.0, dtype=np.float16)
            logits[0, token] = 8.0
            logits[1:, 2004] = 8.0
            np.save(root / "features" / f"{sample_id}.npy", features)
            np.save(root / "logits" / f"{sample_id}.npy", logits)
        return index

    def test_full_dev_evaluation_checks_contract_and_computes_zero_wer(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            index = self._make_cache(root)

            metrics = evaluate_dev_cache(
                root,
                index,
                beam_width=3,
                token_top_k=4,
            )

            self.assertEqual(metrics["sample_count"], 2)
            self.assertEqual(metrics["reference_token_count"], 2)
            self.assertEqual(metrics["greedy_wer"], 0.0)
            self.assertEqual(metrics["beam_wer"], 0.0)

    def test_quality_gate_is_bound_to_manifest_and_thresholds(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._make_cache(root)
            metrics = {"greedy_wer": 12.0, "beam_wer": 11.0, "sample_count": 2}

            gate = make_quality_gate(
                root / "manifest.json",
                metrics,
                max_greedy_wer=30.0,
                max_beam_wer=27.0,
            )

            self.assertTrue(gate["passed"])
            self.assertEqual(gate["gate_type"], "full-dev-quality")
            self.assertEqual(gate["manifest_sha256"], manifest_sha256(root / "manifest.json"))
            self.assertTrue(gate["training_eligible"])

    def test_complete_dev_cache_can_run_quality_gate_but_is_not_training_eligible(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            index = self._make_cache(root, subset="dev")

            metrics = evaluate_dev_cache(root, index, beam_width=3, token_top_k=4)
            gate = make_quality_gate(
                root / "manifest.json",
                metrics,
                max_greedy_wer=30.0,
                max_beam_wer=27.0,
            )

            self.assertEqual(metrics["cache_subset"], "dev")
            self.assertTrue(gate["passed"])
            self.assertFalse(gate["training_eligible"])

    def test_mp4_derived_cache_can_run_quality_gate(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            index = self._make_cache(
                root,
                subset="dev",
                input_source="mp4-derived-csl-daily-video",
            )

            metrics = evaluate_dev_cache(root, index, beam_width=3, token_top_k=4)
            gate = make_quality_gate(
                root / "manifest.json",
                metrics,
                max_greedy_wer=30.0,
                max_beam_wer=27.0,
            )

            self.assertEqual(metrics["input_source"], "mp4-derived-csl-daily-video")
            self.assertTrue(gate["passed"])
            self.assertEqual(gate["input_source"], "mp4-derived-csl-daily-video")

    def test_legacy_mp4_preprocessing_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            index = self._make_cache(root)
            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["preprocessing"]["input"] = "MP4 decoded with OpenCV BGR->RGB"
            atomic_write_json(manifest_path, manifest)

            with self.assertRaisesRegex(RuntimeError, "official CSL-Daily preprocessing"):
                evaluate_dev_cache(root, index, beam_width=2, token_top_k=3)

    def test_nonofficial_center_crop_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            index = self._make_cache(root)
            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["preprocessing"]["post_crop_resize"] = [256, 256]
            manifest["preprocessing"]["center_crop"] = [192, 192]
            atomic_write_json(manifest_path, manifest)

            with self.assertRaisesRegex(RuntimeError, "official CSL-Daily preprocessing"):
                evaluate_dev_cache(root, index, beam_width=2, token_top_k=3)

    def test_missing_dev_cache_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            index = self._make_cache(root)
            (root / "logits" / "dev-b.npy").unlink()
            with self.assertRaises(FileNotFoundError):
                evaluate_dev_cache(root, index, beam_width=2, token_top_k=3)


if __name__ == "__main__":
    unittest.main()
