import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.feature_extraction.extract_slowfastsign_teacher_features import (
    build_parser,
    make_manifest,
    run_extraction,
    select_sample_ids,
    validate_extracted_arrays,
)


class SlowFastSignExtractionTest(unittest.TestCase):
    def test_missing_static_inputs_do_not_create_cache_root(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            global_index = root / "global_index.json"
            global_index.write_text(
                json.dumps({"sample": {"subset": "train"}}), encoding="utf-8"
            )
            output_root = root / "cache"
            args = build_parser().parse_args(
                [
                    "--teacher-root", str(root / "missing-teacher"),
                    "--checkpoint", str(root / "missing.pt"),
                    "--teacher-gloss-dict", str(root / "missing.npy"),
                    "--student-gloss-vocab", str(root / "missing.json"),
                    "--global-index-path", str(global_index),
                    "--frames-dir", str(root / "frames_256x256"),
                    "--output-root", str(output_root),
                ]
            )

            with self.assertRaises(FileNotFoundError):
                run_extraction(args)

            self.assertFalse(output_root.exists())

    def test_sample_selection_is_sorted_and_subset_aware(self):
        index = {
            "z": {"subset": "train"},
            "b": {"subset": "dev"},
            "a": {"subset": "train"},
        }
        self.assertEqual(select_sample_ids(index, "train"), ["a", "z"])
        self.assertEqual(select_sample_ids(index, "all", limit=2), ["a", "b"])

    def test_parser_exposes_required_teacher_inputs(self):
        parser = build_parser()
        args = parser.parse_args(
            [
                "--teacher-root", "teacher",
                "--checkpoint", "teacher.pt",
                "--teacher-gloss-dict", "gloss.npy",
                "--output-root", "cache",
            ]
        )
        self.assertEqual(args.subset, "all")
        self.assertEqual(args.precision, "fp16")
        self.assertEqual(args.student_blank_id, 2004)
        self.assertEqual(args.video_dir, "data/CSL/video")
        self.assertIsNone(args.frames_dir)
        self.assertEqual(args.top_crop_rows, 40)

    def test_parser_allows_official_frames_to_override_default_video_source(self):
        args = build_parser().parse_args(
            [
                "--teacher-root", "teacher",
                "--checkpoint", "teacher.pt",
                "--teacher-gloss-dict", "gloss.npy",
                "--output-root", "cache",
                "--frames-dir", "official-frames",
            ]
        )

        self.assertEqual(args.frames_dir, "official-frames")

    def test_manifest_records_both_vocabularies_and_native_output_contract(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            checkpoint = root / "teacher.pt"
            teacher_gloss = root / "teacher.npy"
            student_gloss = root / "student.json"
            frames_dir = root / "frames_256x256"
            checkpoint.write_bytes(b"checkpoint")
            np.save(teacher_gloss, {"你": [1]}, allow_pickle=True)
            student_gloss.write_text(json.dumps({"vocab": {"你": 4}}), encoding="utf-8")
            frames_dir.mkdir()

            manifest = make_manifest(
                checkpoint_path=checkpoint,
                teacher_root=root,
                teacher_gloss_path=teacher_gloss,
                student_gloss_path=student_gloss,
                frames_dir=frames_dir,
                subset="all",
                sample_ids=["sample"],
                command=["python", "extract.py"],
                precision="fp16",
                resize_size=256,
                input_size=224,
                top_crop_rows=40,
                source_commit="abc123",
                code_provenance={"commit": "project", "branch": "main", "dirty": False},
            )

            self.assertEqual(manifest["teacher"]["family"], "slowfastsign")
            self.assertEqual(manifest["teacher"]["source_commit"], "abc123")
            self.assertIn("gloss_dict", manifest["teacher"])
            self.assertIn("gloss_vocab", manifest["teacher"])
            self.assertEqual(manifest["output"]["feature_shape"], ["T", 1024])
            self.assertEqual(manifest["output"]["logit_shape"], ["T", 2005])
            self.assertEqual(manifest["output"]["blank_id"], 2004)
            self.assertEqual(
                manifest["preprocessing"]["input"],
                "official-csl-daily-frames-256x256",
            )
            self.assertEqual(manifest["preprocessing"]["top_crop_rows"], 40)
            self.assertEqual(
                manifest["preprocessing"]["normalization"],
                "(x/255-0.45)/0.225",
            )

    def test_manifest_records_mp4_decode_and_official_spatial_contract(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            checkpoint = root / "teacher.pt"
            teacher_gloss = root / "teacher.npy"
            student_gloss = root / "student.json"
            video_dir = root / "video"
            checkpoint.write_bytes(b"checkpoint")
            np.save(teacher_gloss, {"你": [1]}, allow_pickle=True)
            student_gloss.write_text(json.dumps({"vocab": {"你": 4}}), encoding="utf-8")
            video_dir.mkdir()

            manifest = make_manifest(
                checkpoint_path=checkpoint,
                teacher_root=root,
                teacher_gloss_path=teacher_gloss,
                student_gloss_path=student_gloss,
                video_dir=video_dir,
                subset="dev",
                sample_ids=["sample"],
                command=["python", "extract.py"],
                precision="fp16",
                resize_size=256,
                input_size=224,
                top_crop_rows=40,
                source_commit="abc123",
                code_provenance={"commit": "project", "branch": "main", "dirty": False},
            )

            preprocessing = manifest["preprocessing"]
            self.assertEqual(preprocessing["input"], "mp4-derived-csl-daily-video")
            self.assertEqual(preprocessing["decoder"], "OpenCV VideoCapture BGR->RGB")
            self.assertEqual(preprocessing["decoded_frame_resize"], [256, 256])
            self.assertEqual(preprocessing["top_crop_rows"], 40)
            self.assertEqual(preprocessing["center_crop"], [224, 224])
            self.assertEqual(preprocessing["normalization"], "(x/255-0.45)/0.225")

    def test_missing_official_frame_root_does_not_create_cache(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            teacher_root = root / "teacher"
            teacher_root.mkdir()
            checkpoint = root / "teacher.pt"
            checkpoint.write_bytes(b"checkpoint")
            teacher_gloss = root / "teacher.npy"
            np.save(teacher_gloss, {"你": [1]}, allow_pickle=True)
            student_gloss = root / "student.json"
            student_gloss.write_text('{"vocab":{"你":4}}', encoding="utf-8")
            global_index = root / "global_index.json"
            global_index.write_text(
                json.dumps({"sample": {"subset": "dev"}}), encoding="utf-8"
            )
            output_root = root / "cache"
            args = build_parser().parse_args(
                [
                    "--teacher-root", str(teacher_root),
                    "--checkpoint", str(checkpoint),
                    "--teacher-gloss-dict", str(teacher_gloss),
                    "--student-gloss-vocab", str(student_gloss),
                    "--global-index-path", str(global_index),
                    "--frames-dir", str(root / "missing-frames"),
                    "--output-root", str(output_root),
                    "--subset", "dev",
                ]
            )

            with self.assertRaisesRegex(FileNotFoundError, "frames_256x256"):
                run_extraction(args)

            self.assertFalse(output_root.exists())

    def test_missing_selected_video_does_not_create_cache(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            teacher_root = root / "teacher"
            teacher_root.mkdir()
            checkpoint = root / "teacher.pt"
            checkpoint.write_bytes(b"checkpoint")
            teacher_gloss = root / "teacher.npy"
            np.save(teacher_gloss, {"你": [1]}, allow_pickle=True)
            student_gloss = root / "student.json"
            student_gloss.write_text('{"vocab":{"你":4}}', encoding="utf-8")
            global_index = root / "global_index.json"
            global_index.write_text(
                json.dumps({"missing-sample": {"subset": "dev"}}), encoding="utf-8"
            )
            video_dir = root / "video"
            video_dir.mkdir()
            output_root = root / "cache"
            args = build_parser().parse_args(
                [
                    "--teacher-root", str(teacher_root),
                    "--checkpoint", str(checkpoint),
                    "--teacher-gloss-dict", str(teacher_gloss),
                    "--student-gloss-vocab", str(student_gloss),
                    "--global-index-path", str(global_index),
                    "--video-dir", str(video_dir),
                    "--output-root", str(output_root),
                    "--subset", "dev",
                ]
            )

            with self.assertRaisesRegex(FileNotFoundError, "missing-sample.mp4"):
                run_extraction(args)

            self.assertFalse(output_root.exists())

    def test_missing_selected_sample_frame_directory_does_not_create_cache(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            teacher_root = root / "teacher"
            teacher_root.mkdir()
            checkpoint = root / "teacher.pt"
            checkpoint.write_bytes(b"checkpoint")
            teacher_gloss = root / "teacher.npy"
            np.save(teacher_gloss, {"你": [1]}, allow_pickle=True)
            student_gloss = root / "student.json"
            student_gloss.write_text('{"vocab":{"你":4}}', encoding="utf-8")
            global_index = root / "global_index.json"
            global_index.write_text(
                json.dumps({"missing-sample": {"subset": "dev"}}), encoding="utf-8"
            )
            frames_dir = root / "frames_256x256"
            frames_dir.mkdir()
            output_root = root / "cache"
            args = build_parser().parse_args(
                [
                    "--teacher-root", str(teacher_root),
                    "--checkpoint", str(checkpoint),
                    "--teacher-gloss-dict", str(teacher_gloss),
                    "--student-gloss-vocab", str(student_gloss),
                    "--global-index-path", str(global_index),
                    "--frames-dir", str(frames_dir),
                    "--output-root", str(output_root),
                    "--subset", "dev",
                ]
            )

            with self.assertRaisesRegex(FileNotFoundError, "missing-sample"):
                run_extraction(args)

            self.assertFalse(output_root.exists())

    def test_nonofficial_spatial_options_do_not_create_cache(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            global_index = root / "global_index.json"
            global_index.write_text(
                json.dumps({"sample": {"subset": "dev"}}), encoding="utf-8"
            )
            output_root = root / "cache"
            args = build_parser().parse_args(
                [
                    "--teacher-root", str(root / "teacher"),
                    "--checkpoint", str(root / "teacher.pt"),
                    "--teacher-gloss-dict", str(root / "teacher.npy"),
                    "--global-index-path", str(global_index),
                    "--output-root", str(output_root),
                    "--input-size", "192",
                ]
            )

            with self.assertRaisesRegex(ValueError, "official spatial preprocessing"):
                run_extraction(args)

            self.assertFalse(output_root.exists())

    def test_array_contract_rejects_length_or_width_mismatch(self):
        validate_extracted_arrays(
            np.zeros((2, 1024), np.float16),
            np.zeros((2, 2005), np.float16),
            sample_id="ok",
        )
        with self.assertRaisesRegex(ValueError, "time lengths"):
            validate_extracted_arrays(
                np.zeros((2, 1024), np.float32),
                np.zeros((3, 2005), np.float32),
                sample_id="bad",
            )


if __name__ == "__main__":
    unittest.main()
