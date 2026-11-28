import math
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.common import mska_teacher


class MSKATeacherContractTest(unittest.TestCase):
    def test_extract_recognition_state_dict_strips_wrappers(self):
        weight = torch.tensor([1.0])
        checkpoint = {
            "model": {
                "module.recognition_network.layer.weight": weight,
            }
        }

        state = mska_teacher.extract_recognition_state_dict(checkpoint)

        self.assertEqual(list(state), ["layer.weight"])
        self.assertIs(state["layer.weight"], weight)

    def test_extract_recognition_state_dict_rejects_non_recognition_weights(self):
        with self.assertRaisesRegex(RuntimeError, "non-recognition"):
            mska_teacher.extract_recognition_state_dict(
                {
                    "model": {
                        "recognition_network.layer.weight": torch.tensor([1.0]),
                        "translation_network.layer.weight": torch.tensor([2.0]),
                    }
                }
            )

    def test_load_gloss_vocabulary_requires_dense_ids(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "gloss2ids.pkl"
            with path.open("wb") as stream:
                pickle.dump({"<s>": 0, "<pad>": 1, "<unk>": 3}, stream)

            with self.assertRaisesRegex(ValueError, "dense"):
                mska_teacher.load_mska_gloss_vocab(path)

    def test_class_mapping_maps_specials_glosses_and_blank(self):
        teacher = {"<s>": 0, "<pad>": 1, "<unk>": 2, "hello": 3, "world": 4}
        student = {
            "<PAD>": 0,
            "<BOS>": 1,
            "<EOS>": 2,
            "<UNK>": 3,
            "hello": 4,
            "world": 5,
        }

        mapping = mska_teacher.build_class_mapping(
            teacher,
            student,
            student_num_classes=7,
            student_blank_id=6,
        )

        np.testing.assert_array_equal(mapping.teacher_to_student, [6, 0, 3, 4, 5])
        self.assertEqual(mapping.teacher_blank_id, 0)
        self.assertEqual(mapping.student_blank_id, 6)

    def test_class_mapping_rejects_missing_or_duplicate_student_targets(self):
        teacher = {"<s>": 0, "<pad>": 1, "<unk>": 2, "hello": 3}
        with self.assertRaisesRegex(ValueError, "missing"):
            mska_teacher.build_class_mapping(
                teacher,
                {"<PAD>": 0, "<UNK>": 3},
                student_num_classes=5,
                student_blank_id=4,
            )

    def test_class_mapping_uses_unique_case_insensitive_gloss_fallback(self):
        teacher = {"<si>": 0, "<unk>": 1, "<pad>": 2, "</s>": 3, "app": 4}
        student = {"<PAD>": 0, "<BOS>": 1, "<EOS>": 2, "<UNK>": 3, "APP": 4}

        mapping = mska_teacher.build_class_mapping(
            teacher,
            student,
            student_num_classes=6,
            student_blank_id=5,
        )

        np.testing.assert_array_equal(mapping.teacher_to_student, [5, 3, 0, 2, 4])

    def test_remap_logits_uses_student_native_width_and_fill(self):
        mapping = mska_teacher.MSKAClassMapping(
            teacher_to_student=np.array([6, 0, 3, 4, 5], dtype=np.int64),
            student_num_classes=7,
            student_blank_id=6,
            teacher_blank_id=0,
        )
        teacher_logits = torch.tensor([[10.0, 11.0, 12.0, 13.0, 14.0]])

        remapped = mska_teacher.remap_logits(teacher_logits, mapping)

        self.assertEqual(tuple(remapped.shape), (1, 7))
        self.assertEqual(remapped[0, 6].item(), 10.0)
        self.assertEqual(remapped[0, 0].item(), 11.0)
        self.assertEqual(remapped[0, 3].item(), 12.0)
        self.assertEqual(remapped[0, 4].item(), 13.0)
        self.assertEqual(remapped[0, 5].item(), 14.0)
        self.assertEqual(remapped[0, 1].item(), mska_teacher.DEFAULT_FILL_VALUE)
        self.assertEqual(remapped[0, 2].item(), mska_teacher.DEFAULT_FILL_VALUE)

    def test_hand_logits_are_mean_of_left_and_right_posteriors(self):
        left = torch.tensor([[[4.0, 0.0], [0.0, 4.0]]])
        right = torch.tensor([[[0.0, 4.0], [0.0, 4.0]]])

        actual = mska_teacher.fuse_hand_logits(left, right)
        expected = torch.logaddexp(
            torch.log_softmax(left, dim=-1),
            torch.log_softmax(right, dim=-1),
        ) - math.log(2.0)

        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual.exp().sum(dim=-1), torch.ones((1, 2)))

    def test_official_keypoint_normalization_preserves_confidence(self):
        raw = np.array(
            [
                [[0.0, 0.0, 0.25], [512.0, 512.0, 0.75]],
                [[256.0, 128.0, 0.5], [128.0, 256.0, 1.0]],
            ],
            dtype=np.float32,
        )

        actual = mska_teacher.normalize_csl_daily_keypoints(raw)

        self.assertEqual(actual.shape, (3, 2, 2))
        np.testing.assert_allclose(actual[0], [[-1.0, 1.0], [0.0, -0.5]])
        np.testing.assert_allclose(actual[1], [[1.0, -1.0], [0.5, 0.0]])
        np.testing.assert_allclose(actual[2], [[0.25, 0.75], [0.5, 1.0]])

    def test_chunking_replicates_tail_and_preserves_student_time(self):
        keypoints = np.arange(3 * 405 * 2, dtype=np.float32).reshape(3, 405, 2)

        chunks = mska_teacher.prepare_keypoint_chunks(
            keypoints,
            max_frames=400,
            temporal_stride=4,
        )

        self.assertEqual([chunk.shape[1] for chunk in chunks], [400, 8])
        np.testing.assert_array_equal(chunks[1][:, :5], keypoints[:, 400:])
        for index in range(5, 8):
            np.testing.assert_array_equal(chunks[1][:, index], keypoints[:, -1])
        output_steps = sum(chunk.shape[1] // 4 for chunk in chunks)
        self.assertEqual(output_steps, mska_teacher.student_output_length(405))
        self.assertEqual(output_steps, 102)

    def test_chunking_rejects_invalid_layout_or_empty_sequence(self):
        with self.assertRaisesRegex(ValueError, "\[C,T,V\]"):
            mska_teacher.prepare_keypoint_chunks(np.zeros((10, 3), np.float32))
        with self.assertRaisesRegex(ValueError, "empty"):
            mska_teacher.prepare_keypoint_chunks(np.zeros((3, 0, 133), np.float32))


if __name__ == "__main__":
    unittest.main()
