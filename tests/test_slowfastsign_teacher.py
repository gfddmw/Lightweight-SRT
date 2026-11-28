import unittest
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

import src.common.slowfastsign_teacher as slowfastsign_teacher

from src.common.slowfastsign_teacher import (
    SlowFastClassMapping,
    build_class_mapping,
    pad_video_for_slowfastsign,
    preprocess_rgb_frames,
    remap_teacher_logits,
    select_fused_outputs,
    temporal_padding,
)


class SlowFastSignVocabularyTest(unittest.TestCase):
    def test_remaps_blank_and_glosses_into_student_native_space(self):
        teacher = {"你": [1, 10], "好": np.array([2, 4])}
        student = {"<PAD>": 0, "<BOS>": 1, "<EOS>": 2, "<UNK>": 3, "好": 4, "你": 5}

        mapping = build_class_mapping(
            teacher,
            student,
            student_num_classes=7,
            student_blank_id=6,
        )

        self.assertEqual(mapping.teacher_to_student.tolist(), [6, 5, 4])
        logits = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        remapped = remap_teacher_logits(logits, mapping, fill_value=-10000.0)
        self.assertEqual(remapped.shape, (1, 7))
        np.testing.assert_array_equal(remapped[0, [4, 5, 6]], [3.0, 2.0, 1.0])
        np.testing.assert_array_equal(remapped[0, :4], [-10000.0] * 4)

    def test_rejects_missing_student_gloss(self):
        with self.assertRaisesRegex(ValueError, "missing from student vocabulary"):
            build_class_mapping(
                {"不存在": [1, 1]},
                {"<PAD>": 0},
                student_num_classes=2,
                student_blank_id=1,
            )

    def test_rejects_duplicate_or_sparse_teacher_ids(self):
        student = {"甲": 4, "乙": 5}
        with self.assertRaisesRegex(ValueError, "duplicate teacher class id"):
            build_class_mapping(
                {"甲": [1], "乙": [1]}, student, student_num_classes=7, student_blank_id=6
            )
        with self.assertRaisesRegex(ValueError, "dense"):
            build_class_mapping(
                {"甲": [1], "乙": [3]}, student, student_num_classes=7, student_blank_id=6
            )


class SlowFastSignPreprocessingTest(unittest.TestCase):
    def test_preprocessing_applies_official_top_crop_and_normalization(self):
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        frame[0, :, 0] = 255
        frame[1:, :, 1] = 255

        tensor = preprocess_rgb_frames(
            [frame],
            resize_size=4,
            input_size=2,
            top_crop_rows=1,
        )

        self.assertEqual(tuple(tensor.shape), (1, 3, 2, 2))
        self.assertTrue(torch.allclose(tensor[:, 0], torch.full((1, 2, 2), -2.0)))
        self.assertTrue(
            torch.allclose(
                tensor[:, 1],
                torch.full((1, 2, 2), (1.0 - 0.45) / 0.225),
            )
        )
        self.assertTrue(torch.allclose(tensor[:, 2], torch.full((1, 2, 2), -2.0)))

    def test_official_frame_reader_sorts_files_and_converts_bgr_to_rgb(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            sample_dir = Path(temp_dir) / "sample"
            sample_dir.mkdir()
            red_bgr = np.zeros((4, 4, 3), dtype=np.uint8)
            red_bgr[:, :, 2] = 255
            green_bgr = np.zeros((4, 4, 3), dtype=np.uint8)
            green_bgr[:, :, 1] = 255
            cv2.imwrite(str(sample_dir / "frame_002.png"), green_bgr)
            cv2.imwrite(str(sample_dir / "frame_001.png"), red_bgr)

            tensor = slowfastsign_teacher.read_preprocessed_frame_directory(
                sample_dir,
                resize_size=4,
                input_size=2,
                top_crop_rows=1,
            )

        self.assertEqual(tuple(tensor.shape), (2, 3, 2, 2))
        self.assertGreater(float(tensor[0, 0].mean()), 2.4)
        self.assertLess(float(tensor[0, 1].mean()), -1.9)
        self.assertGreater(float(tensor[1, 1].mean()), 2.4)

    def test_official_frame_reader_rejects_wrong_dimensions_or_empty_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            empty = root / "empty"
            empty.mkdir()
            with self.assertRaisesRegex(RuntimeError, "no image frames"):
                slowfastsign_teacher.read_preprocessed_frame_directory(empty)

            wrong = root / "wrong"
            wrong.mkdir()
            cv2.imwrite(str(wrong / "0001.png"), np.zeros((3, 4, 3), np.uint8))
            with self.assertRaisesRegex(ValueError, "256x256"):
                slowfastsign_teacher.read_preprocessed_frame_directory(wrong)

    def test_temporal_padding_matches_official_feeder_contract(self):
        kernels = [("K", 5), ("P", 2), ("K", 3), ("P", 2)]
        padding = temporal_padding(7, kernels)

        self.assertEqual(padding.left, 5)
        self.assertEqual(padding.total_stride, 4)
        self.assertEqual(padding.padded_length, 18)
        self.assertEqual(padding.right, 6)

        video = torch.arange(7, dtype=torch.float32).reshape(7, 1, 1, 1)
        padded, length = pad_video_for_slowfastsign(video, kernels)
        self.assertEqual(tuple(padded.shape), (18, 1, 1, 1))
        self.assertEqual(length, 18)
        self.assertTrue(torch.equal(padded[:5], video[0].expand(5, -1, -1, -1)))
        self.assertTrue(torch.equal(padded[-6:], video[-1].expand(6, -1, -1, -1)))


class SlowFastSignOutputTest(unittest.TestCase):
    def test_selects_fused_time_major_logits_and_classifier_input(self):
        features = torch.arange(3 * 1024, dtype=torch.float32).reshape(3, 1, 1024)
        logits = torch.arange(3 * 3, dtype=torch.float32).reshape(3, 1, 3)
        output = {
            "feat_len": torch.tensor([2]),
            "sequence_logits": [logits, logits + 1, logits + 2],
        }

        selected_features, selected_logits = select_fused_outputs(output, features)

        self.assertEqual(tuple(selected_features.shape), (2, 1024))
        self.assertEqual(tuple(selected_logits.shape), (2, 3))
        self.assertTrue(torch.equal(selected_features, features[:2, 0]))
        self.assertTrue(torch.equal(selected_logits, logits[:2, 0]))

    def test_rejects_wrong_feature_width(self):
        output = {
            "feat_len": torch.tensor([2]),
            "sequence_logits": [torch.zeros(2, 1, 3)],
        }
        with self.assertRaisesRegex(ValueError, "1024"):
            select_fused_outputs(output, torch.zeros(2, 1, 16))


if __name__ == "__main__":
    unittest.main()
