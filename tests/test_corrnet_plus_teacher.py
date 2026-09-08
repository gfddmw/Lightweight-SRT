from __future__ import annotations

import cv2
import numpy as np
import pytest
import torch

from src.common.corrnet_plus_teacher import (
    CorrNetPlusRunner,
    autocast_enabled_for_precision,
    build_corrnet_plus,
    import_corrnet_plus_model,
    infer_video_tensor,
    load_corrnet_plus_gloss_dict,
    pad_video_for_temporal_conv,
    preprocess_bgr_frame,
    read_video,
    resolve_corrnet_plus_root,
    tensors_to_teacher_result,
    temporal_padding_spec,
    validate_teacher_arrays,
)


def test_preprocess_frame_resizes_to_256_then_center_crops_224():
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    frame[:, :, 0] = np.arange(400, dtype=np.uint16)[None, :] % 256

    actual = preprocess_bgr_frame(frame)

    resized = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_LANCZOS4)
    expected = cv2.cvtColor(resized[16:240, 16:240], cv2.COLOR_BGR2RGB)
    assert actual.shape == (224, 224, 3)
    np.testing.assert_array_equal(actual, expected)


def test_preprocess_frame_rejects_invalid_input_shape():
    with pytest.raises(ValueError, match="H,W,3"):
        preprocess_bgr_frame(np.zeros((224, 224), dtype=np.uint8))


@pytest.mark.parametrize(
    ("frame_count", "left", "right", "padded", "output"),
    [
        (1, 6, 9, 16, 1),
        (4, 6, 6, 16, 1),
        (5, 6, 9, 20, 2),
        (168, 6, 6, 180, 42),
    ],
)
def test_conv_type_2_padding_matches_official_collate(
    frame_count: int,
    left: int,
    right: int,
    padded: int,
    output: int,
):
    spec = temporal_padding_spec(frame_count)

    assert (
        spec.left,
        spec.right,
        spec.padded_length,
        spec.output_length,
    ) == (left, right, padded, output)


def test_temporal_padding_rejects_empty_video():
    with pytest.raises(ValueError, match="positive"):
        temporal_padding_spec(0)


def test_pad_video_replicates_first_and_last_frames():
    video = torch.arange(3 * 2, dtype=torch.float32).reshape(3, 2, 1, 1)

    padded, spec = pad_video_for_temporal_conv(video)

    assert padded.shape == (16, 2, 1, 1)
    assert torch.equal(padded[: spec.left], video[0].expand(spec.left, -1, -1, -1))
    assert torch.equal(padded[spec.left : spec.left + 3], video)
    assert torch.equal(padded[-spec.right :], video[-1].expand(spec.right, -1, -1, -1))


def test_resolve_corrnet_plus_root_rejects_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError, match="CorrNet\\+ source tree"):
        resolve_corrnet_plus_root(tmp_path)


def test_resolve_corrnet_plus_root_accepts_official_layout(tmp_path):
    source_root = (
        tmp_path
        / "src"
        / "teacher_model"
        / "CorrNet_Plus"
        / "CorrNet_Plus_CSLR"
    )
    source_root.mkdir(parents=True)
    (source_root / "slr_network.py").write_text("# fixture\n", encoding="utf-8")

    assert resolve_corrnet_plus_root(tmp_path) == source_root.resolve()


def test_import_corrnet_plus_model_does_not_require_native_ctcdecode():
    model_class = import_corrnet_plus_model(".")

    assert model_class.__name__ == "SLRModel"
    assert "CorrNet_Plus_CSLR" in model_class.__module__ or model_class.__module__ == "slr_network"


def test_official_gloss_dictionary_has_contiguous_2000_classes():
    gloss_dict = load_corrnet_plus_gloss_dict(
        "src/teacher_model/CorrNet_Plus/CorrNet_Plus_CSLR/preprocess/CSL-Daily/gloss_dict.npy"
    )

    assert len(gloss_dict) == 2000
    assert sorted(int(entry[0]) for entry in gloss_dict.values()) == list(range(1, 2001))


def test_validate_teacher_arrays_accepts_expected_shapes():
    logits = np.zeros((3, 2001), dtype=np.float32)
    features = np.zeros((3, 1024), dtype=np.float32)

    validate_teacher_arrays(logits, features, teacher_length=3)


@pytest.mark.parametrize(
    ("logits", "features", "teacher_length", "message"),
    [
        (
            np.zeros((3, 2000), dtype=np.float32),
            np.zeros((3, 1024), dtype=np.float32),
            3,
            "class dimension",
        ),
        (
            np.zeros((3, 2001), dtype=np.float32),
            np.zeros((3, 512), dtype=np.float32),
            3,
            "feature dimension",
        ),
        (
            np.zeros((3, 2001), dtype=np.float32),
            np.zeros((2, 1024), dtype=np.float32),
            3,
            "time dimensions",
        ),
        (
            np.zeros((3, 2001), dtype=np.float32),
            np.zeros((3, 1024), dtype=np.float32),
            2,
            "teacher_length",
        ),
    ],
)
def test_validate_teacher_arrays_rejects_invalid_outputs(
    logits: np.ndarray,
    features: np.ndarray,
    teacher_length: int,
    message: str,
):
    with pytest.raises(RuntimeError, match=message):
        validate_teacher_arrays(logits, features, teacher_length)


def test_validate_teacher_arrays_rejects_non_finite_values():
    logits = np.zeros((3, 2001), dtype=np.float32)
    features = np.zeros((3, 1024), dtype=np.float32)
    logits[0, 0] = np.nan

    with pytest.raises(FloatingPointError, match="NaN or infinite"):
        validate_teacher_arrays(logits, features, teacher_length=3)


def test_tensors_to_teacher_result_converts_time_major_outputs():
    output = {
        "sequence_logits": torch.zeros(3, 1, 2001),
        "feat_len": torch.tensor([3]),
    }
    temporal_features = torch.zeros(3, 1, 1024)

    result = tensors_to_teacher_result(
        output,
        temporal_features,
        frame_count=9,
    )

    assert result["logits"].shape == (3, 2001)
    assert result["features"].shape == (3, 1024)
    assert result["frame_count"] == 9
    assert result["teacher_length"] == 3
    assert result["logits"].dtype == np.float32
    assert result["features"].dtype == np.float32


def test_tensors_to_teacher_result_rejects_non_singleton_batch():
    output = {
        "sequence_logits": torch.zeros(3, 2, 2001),
        "feat_len": torch.tensor([3, 3]),
    }
    temporal_features = torch.zeros(3, 2, 1024)

    with pytest.raises(RuntimeError, match="batch dimension"):
        tensors_to_teacher_result(output, temporal_features, frame_count=9)


def test_build_corrnet_plus_uses_official_csl_daily_dimensions():
    class FakeModel(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.kwargs = kwargs
            self.decoder = object()

    model = build_corrnet_plus(
        ".",
        gloss_dict_path=(
            "src/teacher_model/CorrNet_Plus/CorrNet_Plus_CSLR/"
            "preprocess/CSL-Daily/gloss_dict.npy"
        ),
        model_class=FakeModel,
    )

    assert model.kwargs["num_classes"] == 2001
    assert model.kwargs["hidden_size"] == 1024
    assert model.kwargs["c2d_type"] == "resnet18"
    assert model.kwargs["conv_type"] == 2
    assert model.kwargs["use_bn"] is True
    assert model.kwargs["share_classifier"] is True
    assert model.kwargs["weight_norm"] is True
    assert len(model.kwargs["gloss_dict"]) == 2000
    assert model.decoder.decode(None, None) is None


def test_infer_video_tensor_pads_and_captures_temporal_features():
    class FakeTemporal(torch.nn.Module):
        def forward(self, _value, _lengths):
            return {"predictions": torch.zeros(1, 1, 1024)}

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.temporal_model = FakeTemporal()
            self.received_shape = None
            self.received_length = None

        def forward(self, video, lengths):
            self.received_shape = tuple(video.shape)
            self.received_length = int(lengths[0].item())
            temporal = self.temporal_model(None, None)
            return {
                "sequence_logits": torch.zeros(1, 1, 2001),
                "feat_len": torch.tensor([1]),
                "recognized_sents": None,
            }

    model = FakeModel()
    video = torch.zeros(1, 3, 224, 224)

    result = infer_video_tensor(
        model,
        video,
        frame_count=1,
        device=torch.device("cpu"),
    )

    assert model.received_shape == (1, 16, 3, 224, 224)
    assert model.received_length == 16
    assert result["teacher_length"] == 1
    assert result["logits"].shape == (1, 2001)
    assert result["features"].shape == (1, 1024)


def test_fp32_precision_disables_cuda_autocast():
    assert autocast_enabled_for_precision(torch.device("cuda"), "fp32") is False
    assert autocast_enabled_for_precision(torch.device("cuda"), "fp16") is True
    assert autocast_enabled_for_precision(torch.device("cpu"), "fp16") is False

    with pytest.raises(ValueError, match="precision"):
        autocast_enabled_for_precision(torch.device("cuda"), "bf16")


def _write_test_video(path, frame_count: int = 2) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (64, 64),
    )
    assert writer.isOpened()
    try:
        for index in range(frame_count):
            writer.write(np.full((64, 64, 3), index * 50, dtype=np.uint8))
    finally:
        writer.release()


def test_read_video_applies_normalization(tmp_path):
    video_path = tmp_path / "sample.avi"
    _write_test_video(video_path)

    video, frame_count = read_video(video_path)

    assert frame_count == 2
    assert video.shape == (2, 3, 224, 224)
    assert video.dtype == torch.float32
    assert torch.isfinite(video).all()
    assert float(video.min()) >= -1.0
    assert float(video.max()) <= 1.0


def test_corrnet_plus_runner_strict_loads_and_infers_with_injected_model(tmp_path):
    class FakeTemporal(torch.nn.Module):
        def forward(self, _value, _lengths):
            return {"predictions": torch.zeros(1, 1, 1024)}

    class FakeModel(torch.nn.Module):
        def __init__(self, **_kwargs):
            super().__init__()
            self.temporal_model = FakeTemporal()
            self.anchor = torch.nn.Parameter(torch.zeros(()))
            self.decoder = object()

        def forward(self, video, _lengths):
            temporal = self.temporal_model(None, None)
            return {
                "sequence_logits": torch.zeros(
                    1, video.shape[0], 2001, device=video.device
                )
                + self.anchor,
                "feat_len": torch.tensor([1], device=video.device),
                "recognized_sents": None,
            }

    checkpoint_path = tmp_path / "teacher.pt"
    torch.save({"model_state_dict": FakeModel().state_dict()}, checkpoint_path)
    video_path = tmp_path / "sample.avi"
    _write_test_video(video_path)

    runner = CorrNetPlusRunner(
        project_root=".",
        checkpoint_path=checkpoint_path,
        gloss_dict_path=(
            "src/teacher_model/CorrNet_Plus/CorrNet_Plus_CSLR/"
            "preprocess/CSL-Daily/gloss_dict.npy"
        ),
        device="cpu",
        model_class=FakeModel,
    )
    result = runner.infer_video(video_path)

    assert result["frame_count"] == 2
    assert result["teacher_length"] == 1
    assert result["logits"].shape == (1, 2001)
    assert result["features"].shape == (1, 1024)
