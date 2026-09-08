import unittest
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.common.skeleton_layouts import (
    HOLISTIC77_BODY_INDICES,
    HOLISTIC77_FACE_INDICES,
    HOLISTIC77_PARENT,
    HOLISTIC77_PART_SLICES,
    compute_bones,
    compute_motion,
    validate_extraction_layout,
)


class Holistic77ExtractionTest(unittest.TestCase):
    def test_extraction_script_help_runs_from_project_root(self):
        project_root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [
                sys.executable,
                "scripts/feature_extraction/extract_skeleton_csl_daily.py",
                "--help",
            ],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)

        batch_help = subprocess.run(
            [
                sys.executable,
                "scripts/feature_extraction/extract_skeleton_csl_daily.py",
                "batch",
                "--help",
            ],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(batch_help.returncode, 0, batch_help.stderr)
        self.assertIn("--video_dir", batch_help.stdout)

    def test_layout_contains_body_hands_and_face_in_fixed_order(self):
        self.assertEqual(len(HOLISTIC77_BODY_INDICES), 9)
        self.assertEqual(len(HOLISTIC77_FACE_INDICES), 26)
        self.assertEqual(len(HOLISTIC77_PARENT), 77)
        self.assertEqual(HOLISTIC77_PART_SLICES["body"], slice(0, 9))
        self.assertEqual(HOLISTIC77_PART_SLICES["left_hand"], slice(9, 30))
        self.assertEqual(HOLISTIC77_PART_SLICES["right_hand"], slice(30, 51))
        self.assertEqual(HOLISTIC77_PART_SLICES["face"], slice(51, 77))

    def test_bone_and_motion_streams_preserve_77_point_shape(self):
        joints = np.arange(2 * 77 * 3, dtype=np.float32).reshape(2, 77, 3)

        bones = compute_bones(joints, "holistic77")
        motion = compute_motion(joints)

        self.assertEqual(bones.shape, (2, 77, 3))
        self.assertEqual(motion.shape, (2, 77, 3))
        root_indices = np.flatnonzero(HOLISTIC77_PARENT < 0)
        self.assertTrue(np.all(bones[:, root_indices, :] == 0))
        self.assertTrue(np.all(motion[0] == 0))
        np.testing.assert_array_equal(motion[1], joints[1] - joints[0])

    def test_holistic77_rejects_hand_only_detector(self):
        with self.assertRaisesRegex(ValueError, "holistic"):
            validate_extraction_layout(
                method="full_frame",
                skeleton_layout="holistic77",
            )


if __name__ == "__main__":
    unittest.main()
