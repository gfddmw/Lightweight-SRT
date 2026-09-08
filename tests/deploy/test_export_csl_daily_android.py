import torch
from torch import nn

from scripts.deploy.export_for_android import (
    CslDailyAndroidWrapper,
    android_lite_exporter_compatibility_error,
    derive_holistic_bones,
    derive_motion,
)


def test_export_requires_the_pytorch_version_used_by_android_lite():
    assert android_lite_exporter_compatibility_error("1.13.1+cpu") is None
    error = android_lite_exporter_compatibility_error("2.7.1+cu118")
    assert error is not None
    assert "Re-export" in error


class _CslProbe(nn.Module):
    def forward(self, joints, bones, motion):
        return {
            "ctc_logits": torch.stack(
                (
                    bones[:, 0, :, 1, 0],
                    motion[:, 0, :, 0, 0],
                ),
                dim=-1,
            )
        }


def test_wrapper_returns_continuous_logits_for_variable_length_sequences():
    wrapper = CslDailyAndroidWrapper(_CslProbe()).eval()

    assert wrapper(torch.zeros(1, 3, 64, 77, 1)).shape == (1, 64, 2)
    assert wrapper(torch.zeros(1, 3, 96, 77, 1)).shape == (1, 96, 2)


def test_wrapper_derives_holistic_bones_and_motion_in_training_order():
    joints = torch.zeros(1, 3, 3, 77, 1)
    joints[:, 0, :, 0, :] = torch.arange(3).view(1, 3, 1)
    joints[:, 0, :, 1, :] = joints[:, 0, :, 0, :] + 3

    bones = derive_holistic_bones(joints)
    motion = derive_motion(joints)

    torch.testing.assert_close(bones[:, 0, :, 1, 0], torch.full((1, 3), 3.0))
    assert torch.count_nonzero(motion[:, :, 0]) == 0
    torch.testing.assert_close(
        motion[:, :, 1],
        joints[:, :, 1] - joints[:, :, 0],
    )


def test_wrapper_rejects_non_holistic_input():
    wrapper = CslDailyAndroidWrapper(_CslProbe()).eval()

    try:
        wrapper(torch.zeros(1, 3, 64, 42, 1))
    except ValueError as error:
        assert "[N,3,T,77,1]" in str(error)
    else:
        raise AssertionError("non-holistic input must be rejected")
