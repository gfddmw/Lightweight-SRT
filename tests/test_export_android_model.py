import torch
from torch import nn

from scripts.deploy.export_for_android import (
    CslDailyAndroidWrapper,
    DEFAULT_OUTPUT,
    lite_bytecode_version,
)


class _StreamProbe(nn.Module):
    def forward(self, joints, bones, motion):
        return {
            "ctc_logits": torch.stack(
                (bones[:, 0, :, 1, 0], motion[:, 0, :, 0, 0]),
                dim=-1,
            )
        }


def test_android_wrapper_builds_bone_and_motion_streams_from_joint_input():
    wrapper = CslDailyAndroidWrapper(_StreamProbe()).eval()
    joints = torch.zeros(1, 3, 4, 77, 1)
    joints[:, 0, :, 0, :] = torch.arange(4).view(1, 4, 1)
    joints[:, 0, :, 1, :] = joints[:, 0, :, 0, :] + 3

    output = wrapper(joints)

    torch.testing.assert_close(output[:, :, 0], torch.full((1, 4), 3.0))
    torch.testing.assert_close(output[:, :, 1], torch.tensor([[0.0, 1.0, 1.0, 1.0]]))


def test_lite_bytecode_version_reads_a_saved_mobile_archive(tmp_path):
    module = torch.jit.trace(nn.ReLU().eval(), torch.zeros(1))
    output = tmp_path / "probe.ptl"
    module._save_for_lite_interpreter(str(output))

    assert lite_bytecode_version(output) >= 8


def test_default_export_uses_a_versioned_android_asset_name():
    assert DEFAULT_OUTPUT.name == "csl_daily_holistic77_residual020_v1.ptl"
