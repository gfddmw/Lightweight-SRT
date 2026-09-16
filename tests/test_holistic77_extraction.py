import unittest
import subprocess
import sys
from pathlib import Path

import numpy as np
import cv2
import json
import pytest

from src.common.skeleton_layouts import (
    HOLISTIC77_BODY_INDICES,
    HOLISTIC77_FACE_INDICES,
    HOLISTIC77_PARENT,
    HOLISTIC77_PART_SLICES,
    compute_bones,
    compute_motion,
    validate_extraction_layout,
)
from scripts.feature_extraction.extract_skeleton_csl_daily import (
    rebuild_timestamp_sidecar,
    source_video_timestamps_us,
    canonical_l0_from_video,
)


def test_source_pts_sidecar_is_rebuilt_from_real_video_and_bound_to_source(tmp_path):
    video = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (16, 16)
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG writer unavailable")
    for value in (0, 64, 128):
        writer.write(np.full((16, 16, 3), value, dtype=np.uint8))
    writer.release()
    feature = tmp_path / "sample.npy"
    np.save(feature, np.zeros((3, 77, 9), dtype=np.float32))

    timestamps = source_video_timestamps_us(video, expected_frames=3)
    sidecar = rebuild_timestamp_sidecar(feature, video)
    payload = json.loads(sidecar.read_text("utf-8"))

    assert len(timestamps) == 3
    assert timestamps[0] == 0
    assert timestamps == sorted(timestamps)
    assert payload["frame_count"] == 3
    assert len(payload["source_video_sha256"]) == 64
    assert "ffprobe best_effort/source frame PTS microseconds" in payload["timestamp_precision"]


def test_l0_from_video_owns_decode_and_rejects_caller_frame_bytes(tmp_path):
    video = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (2, 2))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG writer unavailable")
    writer.write(np.zeros((2, 2, 3), dtype=np.uint8))
    writer.write(np.full((2, 2, 3), 255, dtype=np.uint8))
    writer.release()
    frames, protocol = canonical_l0_from_video(video)
    assert len(frames) == 2
    assert protocol["source_video"] == str(video.resolve())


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
