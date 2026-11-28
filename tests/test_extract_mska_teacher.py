import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.feature_extraction import extract_mska_teacher_logits as extraction


class MSKAExtractionTest(unittest.TestCase):
    def test_parser_uses_official_csl_daily_defaults(self):
        parser = extraction.build_parser()
        args = parser.parse_args(
            [
                "--teacher-root",
                "MSKA",
                "--checkpoint",
                "best.pth",
                "--output-root",
                "cache",
            ]
        )
        self.assertEqual(args.subset, "dev")
        self.assertEqual(args.precision, "fp16")
        self.assertEqual(args.device, "cuda:0")
        self.assertEqual(args.mska_data_root, "data/CSL-Daily")

    def test_load_annotations_indexes_official_name_and_validates_frames(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "CSL-Daily.dev"
            sample = {
                "name": "folder/S000001_P0002_T00.mp4",
                "num_frames": 5,
                "keypoint": torch.zeros(5, 133, 3),
                "gloss": "hello",
            }
            with path.open("wb") as stream:
                pickle.dump({"arbitrary-key": sample}, stream)

            loaded = extraction.load_mska_annotations([path])

            self.assertEqual(list(loaded), ["S000001_P0002_T00"])
            self.assertEqual(
                loaded["S000001_P0002_T00"]["name"],
                sample["name"],
            )

    def test_load_annotations_rejects_declared_keypoint_length_mismatch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "CSL-Daily.dev"
            with path.open("wb") as stream:
                pickle.dump(
                    {
                        "x": {
                            "name": "S000001_P0002_T00",
                            "num_frames": 6,
                            "keypoint": torch.zeros(5, 133, 3),
                        }
                    },
                    stream,
                )
            with self.assertRaisesRegex(ValueError, "num_frames"):
                extraction.load_mska_annotations([path])

    def test_validate_alignment_requires_raw_and_output_lengths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            skeleton = Path(temp_dir) / "sample.npy"
            np.save(skeleton, np.zeros((5, 42, 9), dtype=np.float32))
            sample = {
                "name": "sample",
                "num_frames": 5,
                "keypoint": torch.zeros(5, 133, 3),
            }

            record = extraction.validate_sample_alignment("sample", sample, skeleton)

            self.assertEqual(
                record,
                {"raw_frames": 5, "student_output_steps": 2, "teacher_output_steps": 2},
            )
            np.save(skeleton, np.zeros((4, 42, 9), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "raw frame length"):
                extraction.validate_sample_alignment("sample", sample, skeleton)

    def test_dual_cache_layout_is_immutable(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "cache"
            paths = extraction.create_dual_cache(root)
            self.assertTrue(paths["hand"]["features"].is_dir())
            self.assertTrue(paths["hand"]["logits"].is_dir())
            self.assertTrue(paths["fused"]["features"].is_dir())
            self.assertTrue(paths["fused"]["logits"].is_dir())
            with self.assertRaises(FileExistsError):
                extraction.create_dual_cache(root)

    def test_manifest_identifies_branch_and_exact_temporal_contract(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            checkpoint = root / "best.pth"
            config = root / "csl-daily_s2g.yaml"
            gloss = root / "gloss2ids.pkl"
            student = root / "gloss_vocab.json"
            annotation = root / "CSL-Daily.dev"
            global_index = root / "global_index.json"
            skeleton_root = root / "skeletons"
            skeleton_root.mkdir()
            for path in (checkpoint, config, gloss, student, annotation, global_index):
                path.write_bytes(path.name.encode("utf-8"))

            manifest = extraction.make_manifest(
                checkpoint_path=checkpoint,
                teacher_root=root,
                config_path=config,
                teacher_gloss_path=gloss,
                student_gloss_path=student,
                annotation_paths=[annotation],
                global_index_path=global_index,
                student_skeleton_root=skeleton_root,
                split_counts={"train": 0, "dev": 1, "test": 0},
                subset="dev",
                sample_ids=["sample"],
                command=["python", "extract.py"],
                precision="fp16",
                source_commit="abc",
                code_provenance={"commit": "def", "branch": "test", "dirty": False},
                branch="hand",
                temporal_lengths={
                    "sample": {
                        "raw_frames": 5,
                        "student_output_steps": 2,
                        "teacher_output_steps": 2,
                    }
                },
            )

            self.assertEqual(manifest["teacher"]["family"], "mska-slr")
            self.assertEqual(manifest["output_branch"], "hand-left-right-posterior-mean")
            self.assertEqual(manifest["output"]["feature_dim"], 512)
            self.assertEqual(manifest["output"]["num_classes"], 2005)
            self.assertEqual(manifest["preprocessing"]["temporal_alignment"], "exact-ceil(T/4)")
            self.assertEqual(manifest["dataset"]["split_counts"]["dev"], 1)

    def test_tensor_validation_rejects_time_mismatch(self):
        features = np.zeros((2, 512), dtype=np.float16)
        logits = np.zeros((1, 2005), dtype=np.float16)
        with self.assertRaisesRegex(ValueError, "time"):
            extraction.validate_extracted_arrays(
                features,
                logits,
                sample_id="sample",
                expected_time=2,
            )


if __name__ == "__main__":
    unittest.main()
