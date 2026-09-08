"""Shared point ordering and kinematic topology for CSLT skeleton inputs."""

import numpy as np


HAND_PARENT = np.array(
    [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19],
    dtype=np.int32,
)
DUAL_HAND_PARENT = np.concatenate(
    [
        HAND_PARENT,
        np.array(
            [parent + 21 if parent >= 0 else -1 for parent in HAND_PARENT],
            dtype=np.int32,
        ),
    ]
)

# MediaPipe landmark indices retained by the mobile 77-point layout.
HOLISTIC77_BODY_INDICES = (0, 11, 12, 13, 14, 15, 16, 23, 24)
HOLISTIC77_FACE_INDICES = (
    10, 70, 63, 105, 336, 296, 334, 33, 159, 133, 362, 386, 263,
    1, 2, 98, 327, 61, 13, 291, 14, 78, 308, 234, 454, 152,
)
HOLISTIC77_PART_SLICES = {
    "body": slice(0, 9),
    "left_hand": slice(9, 30),
    "right_hand": slice(30, 51),
    "face": slice(51, 77),
}

_BODY_PARENT = np.array([-1, 0, 0, 1, 2, 3, 4, 1, 2], dtype=np.int32)
_FACE_PARENT = np.array(
    [
        -1, 0, 1, 2, 0, 4, 5, 2, 7, 8, 5, 10, 11,
        0, 13, 13, 13, 13, 17, 18, 19, 17, 19, 13, 13, 23,
    ],
    dtype=np.int32,
)


def _offset_parents(parents, offset):
    return np.array(
        [parent + offset if parent >= 0 else -1 for parent in parents],
        dtype=np.int32,
    )


HOLISTIC77_PARENT = np.concatenate(
    [
        _BODY_PARENT,
        _offset_parents(HAND_PARENT, 9),
        _offset_parents(HAND_PARENT, 30),
        _offset_parents(_FACE_PARENT, 51),
    ]
)


def validate_extraction_layout(method, skeleton_layout):
    if skeleton_layout not in {"hand42", "holistic77"}:
        raise ValueError("skeleton_layout must be 'hand42' or 'holistic77'")
    if skeleton_layout == "holistic77" and method != "holistic":
        raise ValueError("holistic77 requires the holistic extraction method")


def parent_array_for_layout(skeleton_layout):
    if skeleton_layout == "hand42":
        return DUAL_HAND_PARENT
    if skeleton_layout == "holistic77":
        return HOLISTIC77_PARENT
    raise ValueError(f"Unsupported skeleton layout: {skeleton_layout}")


def compute_bones(joints, skeleton_layout):
    parents = parent_array_for_layout(skeleton_layout)
    if joints.ndim != 3 or joints.shape[2] != 3:
        raise ValueError(f"joints must be [T,V,3], got {joints.shape}")
    if joints.shape[1] != len(parents):
        raise ValueError(
            f"{skeleton_layout} expects {len(parents)} points, "
            f"got {joints.shape[1]}"
        )
    bones = np.zeros_like(joints)
    for joint_index, parent_index in enumerate(parents):
        if parent_index >= 0:
            bones[:, joint_index, :] = (
                joints[:, joint_index, :] - joints[:, parent_index, :]
            )
    return bones


def compute_motion(joints):
    if joints.ndim != 3 or joints.shape[2] != 3:
        raise ValueError(f"joints must be [T,V,3], got {joints.shape}")
    motion = np.zeros_like(joints)
    if joints.shape[0] > 1:
        motion[1:] = joints[1:] - joints[:-1]
    return motion
