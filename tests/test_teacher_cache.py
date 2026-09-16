import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.common import teacher_cache


class TeacherCacheSafetyTest(unittest.TestCase):
    def test_fresh_cache_rejects_every_existing_root(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "cache"
            root.mkdir()
            with self.assertRaises(FileExistsError):
                teacher_cache.create_fresh_cache(root)

    def test_strict_checkpoint_loading_rejects_missing_weights(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "broken.pt"
            torch.save({"weight": torch.ones(2, 2)}, checkpoint)
            model = torch.nn.Linear(2, 2)
            with self.assertRaises(RuntimeError):
                teacher_cache.strict_load_checkpoint(model, checkpoint)

    def test_manifest_records_required_provenance(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            checkpoint = root / "teacher.pt"
            checkpoint.write_bytes(b"teacher checkpoint")
            manifest = teacher_cache.build_manifest(
                checkpoint_path=checkpoint,
                code_commit="abc123",
                code_branch="codex/cache-v2",
                preprocessing={"resize": [224, 224], "normalization": "x/127.5-1"},
                output_branch="sequence_logits",
                subset="dev",
                sample_ids=["sample-1"],
                command=["python", "extract.py"],
            )

            self.assertEqual(manifest["checkpoint"]["sha256"], teacher_cache.sha256_file(checkpoint))
            self.assertEqual(manifest["code"]["commit"], "abc123")
            self.assertEqual(manifest["code"]["branch"], "codex/cache-v2")
            self.assertEqual(manifest["preprocessing"]["resize"], [224, 224])
            self.assertEqual(manifest["output_branch"], "sequence_logits")

    def test_compare_logits_fails_outside_tolerance(self):
        online = np.array([[1.0, 2.0]], dtype=np.float32)
        cached = np.array([[1.0, 2.01]], dtype=np.float32)
        result = teacher_cache.compare_logits(online, cached, atol=1e-6, rtol=1e-6)
        self.assertFalse(result["passed"])
        self.assertGreater(result["max_abs_diff"], 0.009)

    def test_prefix_beam_decode_collapses_ctc_paths(self):
        logits = np.array(
            [
                [0.0, 5.0, 0.0],
                [5.0, 0.0, 0.0],
                [0.0, 0.0, 5.0],
            ],
            dtype=np.float32,
        )
        self.assertEqual(teacher_cache.ctc_prefix_beam_decode(logits, blank=0, beam_width=3), [1, 2])

    def test_training_cache_requires_matching_passed_full_dev_gate(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "features").mkdir()
            (root / "logits").mkdir()
            checkpoint = root / "teacher.pt"
            checkpoint.write_bytes(b"checkpoint")
            manifest = {
                "status": "complete",
                "subset": "all",
                "sample_ids": ["train-1"],
                "checkpoint": {"path": str(checkpoint), "sha256": teacher_cache.sha256_file(checkpoint)},
            }
            teacher_cache.atomic_write_json(root / "manifest.json", manifest)
            gate = {
                "passed": True,
                "gate_type": "full-dev-quality",
                "manifest_sha256": teacher_cache.manifest_sha256(root / "manifest.json"),
            }
            teacher_cache.atomic_write_json(root / "quality_gate.json", gate)
            np.save(root / "features" / "train-1.npy", np.zeros((1, 1024), np.float32))
            np.save(root / "logits" / "train-1.npy", np.zeros((1, 2001), np.float32))

            validated = teacher_cache.validate_cache_for_training(root, ["train-1"])
            self.assertEqual(validated["manifest"]["subset"], "all")

            gate["manifest_sha256"] = "stale"
            teacher_cache.atomic_write_json(root / "quality_gate.json", gate)
            with self.assertRaises(RuntimeError):
                teacher_cache.validate_cache_for_training(root, ["train-1"])

    def test_training_cache_rejects_tampered_teacher_gloss_dictionary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "features").mkdir()
            (root / "logits").mkdir()
            checkpoint = root / "teacher.pt"
            checkpoint.write_bytes(b"checkpoint")
            gloss_dict = root / "gloss_dict.npy"
            gloss_dict.write_bytes(b"original glossary")
            manifest = {
                "status": "complete",
                "subset": "all",
                "sample_ids": ["train-1"],
                "checkpoint": {
                    "path": str(checkpoint),
                    "sha256": teacher_cache.sha256_file(checkpoint),
                },
                "teacher": {
                    "family": "legacy_video_teacher",
                    "gloss_dict": {
                        "path": str(gloss_dict),
                        "sha256": teacher_cache.sha256_file(gloss_dict),
                    },
                },
            }
            teacher_cache.atomic_write_json(root / "manifest.json", manifest)
            gate = {
                "passed": True,
                "gate_type": "full-dev-quality",
                "manifest_sha256": teacher_cache.manifest_sha256(root / "manifest.json"),
            }
            teacher_cache.atomic_write_json(root / "quality_gate.json", gate)
            np.save(root / "features" / "train-1.npy", np.zeros((1, 1024), np.float32))
            np.save(root / "logits" / "train-1.npy", np.zeros((1, 2001), np.float32))
            gloss_dict.write_bytes(b"tampered glossary")

            with self.assertRaisesRegex(RuntimeError, "gloss dictionary SHA256"):
                teacher_cache.validate_cache_for_training(root, ["train-1"])

    def test_training_cache_rejects_tampered_gloss_vocabulary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "features").mkdir()
            (root / "logits").mkdir()
            checkpoint = root / "teacher.pt"
            checkpoint.write_bytes(b"checkpoint")
            gloss_vocab = root / "gloss_vocab.json"
            gloss_vocab.write_text('{"vocab": {}}', encoding="utf-8")
            manifest = {
                "status": "complete",
                "subset": "all",
                "sample_ids": ["train-1"],
                "checkpoint": {
                    "path": str(checkpoint),
                    "sha256": teacher_cache.sha256_file(checkpoint),
                },
                "teacher": {
                    "family": "native_frame_teacher",
                    "gloss_vocab": {
                        "path": str(gloss_vocab),
                        "sha256": teacher_cache.sha256_file(gloss_vocab),
                    },
                },
            }
            teacher_cache.atomic_write_json(root / "manifest.json", manifest)
            gate = {
                "passed": True,
                "gate_type": "full-dev-quality",
                "manifest_sha256": teacher_cache.manifest_sha256(root / "manifest.json"),
            }
            teacher_cache.atomic_write_json(root / "quality_gate.json", gate)
            np.save(root / "features" / "train-1.npy", np.zeros((1, 1024), np.float32))
            np.save(root / "logits" / "train-1.npy", np.zeros((1, 2005), np.float32))
            gloss_vocab.write_text('{"vocab": {"tampered": 4}}', encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "gloss vocabulary SHA256"):
                teacher_cache.validate_cache_for_training(root, ["train-1"])


if __name__ == "__main__":
    unittest.main()
