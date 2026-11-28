import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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

    def test_training_rejects_slowfastsign_cache_without_official_preprocessing(self):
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
                "checkpoint": {
                    "path": str(checkpoint),
                    "sha256": teacher_cache.sha256_file(checkpoint),
                },
                "teacher": {"family": "slowfastsign"},
                "preprocessing": {
                    "input": "MP4 decoded with OpenCV BGR->RGB",
                    "normalization": "x/127.5-1",
                },
            }
            teacher_cache.atomic_write_json(root / "manifest.json", manifest)
            gate = {
                "passed": True,
                "gate_type": "full-dev-quality",
                "training_eligible": True,
                "manifest_sha256": teacher_cache.manifest_sha256(root / "manifest.json"),
            }
            teacher_cache.atomic_write_json(root / "quality_gate.json", gate)
            np.save(root / "features" / "train-1.npy", np.zeros((1, 1024), np.float32))
            np.save(root / "logits" / "train-1.npy", np.zeros((1, 2005), np.float32))

            with self.assertRaisesRegex(RuntimeError, "official CSL-Daily preprocessing"):
                teacher_cache.validate_cache_for_training(root, ["train-1"])

    def test_training_accepts_quality_gated_mp4_derived_slowfastsign_cache(self):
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
                "checkpoint": {
                    "path": str(checkpoint),
                    "sha256": teacher_cache.sha256_file(checkpoint),
                },
                "teacher": {"family": "slowfastsign"},
                "preprocessing": {
                    "input": "mp4-derived-csl-daily-video",
                    "decoder": "OpenCV VideoCapture BGR->RGB",
                    "decoded_frame_resize": [256, 256],
                    "decoded_frame_resize_interpolation": "INTER_LANCZOS4",
                    "video_extension": ".mp4",
                    "frame_size": [256, 256],
                    "top_crop_rows": 40,
                    "post_crop_resize": [256, 256],
                    "center_crop": [224, 224],
                    "normalization": "(x/255-0.45)/0.225",
                },
            }
            teacher_cache.atomic_write_json(root / "manifest.json", manifest)
            gate = {
                "passed": True,
                "gate_type": "full-dev-quality",
                "training_eligible": True,
                "manifest_sha256": teacher_cache.manifest_sha256(root / "manifest.json"),
            }
            teacher_cache.atomic_write_json(root / "quality_gate.json", gate)
            np.save(root / "features" / "train-1.npy", np.zeros((1, 1024), np.float32))
            np.save(root / "logits" / "train-1.npy", np.zeros((1, 2005), np.float32))

            validated = teacher_cache.validate_cache_for_training(root, ["train-1"])

            self.assertEqual(
                validated["manifest"]["preprocessing"]["input"],
                "mp4-derived-csl-daily-video",
            )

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

    def _make_mska_training_cache(self, root):
        (root / "features").mkdir()
        (root / "logits").mkdir()
        checkpoint = root / "best.pth"
        config = root / "config.yaml"
        gloss_dict = root / "gloss2ids.pkl"
        gloss_vocab = root / "gloss_vocab.json"
        annotation = root / "CSL-Daily.train"
        for path in (checkpoint, config, gloss_dict, gloss_vocab, annotation):
            path.write_bytes(path.name.encode("utf-8"))
        skeleton_root = root / "skeletons"
        skeleton_root.mkdir()
        np.save(skeleton_root / "train-1.npy", np.zeros((5, 42, 9), np.float32))
        global_index_path = root / "global_index.json"
        teacher_cache.atomic_write_json(
            global_index_path,
            {"train-1": {"subset": "train", "gloss_ids": [4]}},
        )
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
        manifest = {
            "status": "complete",
            "subset": "all",
            "sample_ids": ["train-1"],
            "checkpoint": {
                "path": str(checkpoint),
                "sha256": teacher_cache.sha256_file(checkpoint),
            },
            "teacher": {
                "family": "mska-slr",
                "config": {
                    "path": str(config),
                    "sha256": teacher_cache.sha256_file(config),
                },
                "gloss_dict": {
                    "path": str(gloss_dict),
                    "sha256": teacher_cache.sha256_file(gloss_dict),
                },
                "gloss_vocab": {
                    "path": str(gloss_vocab),
                    "sha256": teacher_cache.sha256_file(gloss_vocab),
                },
                "annotations": [
                    {
                        "path": str(annotation),
                        "sha256": teacher_cache.sha256_file(annotation),
                    }
                ],
            },
            "preprocessing": preprocessing,
            "output_branch": "official-fused-head-logits",
            "dataset": {
                "name": "CSL-Daily",
                "global_index": {
                    "path": str(global_index_path),
                    "sha256": teacher_cache.sha256_file(global_index_path),
                },
                "student_skeleton_root": str(skeleton_root),
                "split_counts": {"train": 1, "dev": 0, "test": 0},
                "total_count": 1,
            },
            "temporal_lengths": {
                "train-1": {
                    "raw_frames": 5,
                    "student_output_steps": 2,
                    "teacher_output_steps": 2,
                }
            },
        }
        np.save(root / "features" / "train-1.npy", np.zeros((2, 512), np.float32))
        np.save(root / "logits" / "train-1.npy", np.zeros((2, 2005), np.float32))
        manifest["tensor_records"] = {
            "train-1": {
                "features": {
                    "shape": [2, 512],
                    "dtype": "float32",
                    "sha256": teacher_cache.sha256_file(
                        root / "features" / "train-1.npy"
                    ),
                },
                "logits": {
                    "shape": [2, 2005],
                    "dtype": "float32",
                    "sha256": teacher_cache.sha256_file(root / "logits" / "train-1.npy"),
                },
            }
        }
        teacher_cache.atomic_write_json(root / "manifest.json", manifest)
        gate = {
            "passed": True,
            "gate_type": "full-dev-quality",
            "training_eligible": True,
            "checks": {"exact_time_alignment": True},
            "metrics": {
                "exact_time_alignment": True,
                "time_alignment_mismatches": 0,
            },
            "manifest_sha256": teacher_cache.manifest_sha256(root / "manifest.json"),
        }
        teacher_cache.atomic_write_json(root / "quality_gate.json", gate)
        return manifest, gate

    def test_training_accepts_exact_time_quality_gated_mska_cache(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._make_mska_training_cache(root)

            with mock.patch.dict(
                teacher_cache.MSKA_CSL_DAILY_SPLIT_COUNTS,
                {"train": 1, "dev": 0, "test": 0},
                clear=True,
            ):
                validated = teacher_cache.validate_cache_for_training(
                    root,
                    ["train-1"],
                    require_features=False,
                )

            self.assertEqual(validated["manifest"]["teacher"]["family"], "mska-slr")

    def test_training_rejects_mska_cache_without_exact_time_gate(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, gate = self._make_mska_training_cache(root)
            gate["checks"]["exact_time_alignment"] = False
            gate["metrics"]["exact_time_alignment"] = False
            gate["metrics"]["time_alignment_mismatches"] = 1
            teacher_cache.atomic_write_json(root / "quality_gate.json", gate)

            with mock.patch.dict(
                teacher_cache.MSKA_CSL_DAILY_SPLIT_COUNTS,
                {"train": 1, "dev": 0, "test": 0},
                clear=True,
            ):
                with self.assertRaisesRegex(RuntimeError, "exact temporal alignment"):
                    teacher_cache.validate_cache_for_training(
                        root,
                        ["train-1"],
                        require_features=False,
                    )

    def test_training_rejects_tampered_mska_train_logits(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._make_mska_training_cache(root)
            np.save(root / "logits" / "train-1.npy", np.full((2, 2005), np.nan, np.float32))

            with mock.patch.dict(
                teacher_cache.MSKA_CSL_DAILY_SPLIT_COUNTS,
                {"train": 1, "dev": 0, "test": 0},
                clear=True,
            ):
                with self.assertRaisesRegex(RuntimeError, "tensor SHA256"):
                    teacher_cache.validate_cache_for_training(
                        root,
                        ["train-1"],
                        require_features=False,
                    )


if __name__ == "__main__":
    unittest.main()
