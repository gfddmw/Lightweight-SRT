"""CorrNet+ teacher inference with official CSL-Daily preprocessing."""

from __future__ import annotations

import math
import importlib
import inspect
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch

from src.common.teacher_cache import strict_load_checkpoint


OFFICIAL_RESIZE = (256, 256)
OFFICIAL_CROP_SIZE = 224
OFFICIAL_TEMPORAL_KERNELS = ("K5", "P2", "K5", "P2")
OFFICIAL_SOURCE_COMMIT = "f58b4ede6aa463ce95e0c4e8f34629873d5ecef3"
NUM_TEACHER_CLASSES = 2001
TEACHER_FEATURE_DIM = 1024
OUTPUT_BRANCH = "sequence_logits"
PREPROCESSING = {
    "decoder": "opencv.VideoCapture",
    "color": "BGR_to_RGB",
    "resize": [256, 256],
    "resize_interpolation": "cv2.INTER_LANCZOS4",
    "crop": [224, 224],
    "crop_mode": "center",
    "normalization": "float32(x) / 127.5 - 1.0",
    "temporal_padding": "official_conv_type_2_replicate",
    "temporal_kernels": list(OFFICIAL_TEMPORAL_KERNELS),
    "layout": "T,C,H,W",
}
INFERENCE_PRECISIONS = ("fp16", "fp32")


@dataclass(frozen=True)
class TemporalPaddingSpec:
    left: int
    right: int
    padded_length: int
    output_length: int


class _UnavailableCTCBeamDecoder:
    """Constructor-compatible stand-in used only while exporting raw logits."""

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def decode(self, *_args, **_kwargs):
        raise RuntimeError(
            "Native ctcdecode is unavailable; raw CorrNet+ cache extraction "
            "does not call the upstream beam decoder"
        )


class _NoOpDecoder:
    def decode(self, *_args, **_kwargs):
        return None


def resolve_corrnet_plus_root(project_root: str | Path) -> Path:
    source_root = (
        Path(project_root).resolve()
        / "src"
        / "teacher_model"
        / "CorrNet_Plus"
        / "CorrNet_Plus_CSLR"
    )
    if not (source_root / "slr_network.py").is_file():
        raise FileNotFoundError(f"CorrNet+ source tree not found: {source_root}")
    return source_root


def _install_ctcdecode_compat() -> None:
    try:
        importlib.import_module("ctcdecode")
        return
    except ImportError:
        compatibility_module = types.ModuleType("ctcdecode")
        compatibility_module.CTCBeamDecoder = _UnavailableCTCBeamDecoder
        sys.modules["ctcdecode"] = compatibility_module


def import_corrnet_plus_model(project_root: str | Path):
    """Import the pinned upstream model without requiring native ctcdecode."""
    source_root = resolve_corrnet_plus_root(project_root)
    _install_ctcdecode_compat()

    conflicting_names = [
        name
        for name in tuple(sys.modules)
        if name == "slr_network"
        or name == "utils"
        or name.startswith("utils.")
        or name == "modules"
        or name.startswith("modules.")
    ]
    for name in conflicting_names:
        sys.modules.pop(name, None)
    if str(source_root) in sys.path:
        sys.path.remove(str(source_root))
    sys.path.insert(0, str(source_root))
    importlib.invalidate_caches()

    module = importlib.import_module("slr_network")
    model_class = module.SLRModel
    model_file = Path(inspect.getfile(model_class)).resolve()
    if not model_file.is_relative_to(source_root):
        raise ImportError(
            f"Imported SLRModel from unexpected source {model_file}; expected {source_root}"
        )
    return model_class


def load_corrnet_plus_gloss_dict(path: str | Path) -> dict:
    gloss_path = Path(path).resolve()
    if not gloss_path.is_file():
        raise FileNotFoundError(f"CorrNet+ gloss dictionary not found: {gloss_path}")
    gloss_dict = np.load(gloss_path, allow_pickle=True).item()
    if not isinstance(gloss_dict, dict) or len(gloss_dict) != 2000:
        raise RuntimeError(
            f"Expected a 2000-entry CorrNet+ gloss dictionary, got {type(gloss_dict)} "
            f"with length {len(gloss_dict) if hasattr(gloss_dict, '__len__') else 'unknown'}"
        )
    class_ids = sorted(int(entry[0]) for entry in gloss_dict.values())
    if class_ids != list(range(1, NUM_TEACHER_CLASSES)):
        raise RuntimeError("CorrNet+ gloss class ids must be contiguous from 1 to 2000")
    return gloss_dict


def build_corrnet_plus(
    project_root: str | Path,
    *,
    gloss_dict_path: str | Path,
    model_class=None,
) -> torch.nn.Module:
    if model_class is None:
        model_class = import_corrnet_plus_model(project_root)
    gloss_dict = load_corrnet_plus_gloss_dict(gloss_dict_path)
    model = model_class(
        num_classes=NUM_TEACHER_CLASSES,
        c2d_type="resnet18",
        conv_type=2,
        use_bn=True,
        hidden_size=TEACHER_FEATURE_DIM,
        gloss_dict=gloss_dict,
        loss_weights={},
        weight_norm=True,
        share_classifier=True,
    )
    model.decoder = _NoOpDecoder()
    return model


def validate_teacher_arrays(
    logits: np.ndarray,
    features: np.ndarray,
    teacher_length: int,
) -> None:
    logits = np.asarray(logits)
    features = np.asarray(features)
    if logits.ndim != 2:
        raise RuntimeError(f"Expected rank-2 teacher logits, got {logits.shape}")
    if features.ndim != 2:
        raise RuntimeError(f"Expected rank-2 teacher features, got {features.shape}")
    if logits.shape[1] != NUM_TEACHER_CLASSES:
        raise RuntimeError(
            f"Unexpected teacher class dimension: {logits.shape[1]} "
            f"(expected {NUM_TEACHER_CLASSES})"
        )
    if features.shape[1] != TEACHER_FEATURE_DIM:
        raise RuntimeError(
            f"Unexpected teacher feature dimension: {features.shape[1]} "
            f"(expected {TEACHER_FEATURE_DIM})"
        )
    if logits.shape[0] != features.shape[0]:
        raise RuntimeError(
            f"Teacher feature/logit time dimensions differ: "
            f"{features.shape[0]} != {logits.shape[0]}"
        )
    if int(teacher_length) != logits.shape[0]:
        raise RuntimeError(
            f"teacher_length {teacher_length} does not match output time {logits.shape[0]}"
        )
    if not np.isfinite(logits).all() or not np.isfinite(features).all():
        raise FloatingPointError("CorrNet+ produced NaN or infinite cache values")


def tensors_to_teacher_result(
    output: dict,
    temporal_features: torch.Tensor,
    *,
    frame_count: int,
) -> dict[str, np.ndarray | int]:
    if "sequence_logits" not in output or "feat_len" not in output:
        raise RuntimeError("CorrNet+ output is missing sequence_logits or feat_len")
    logits = output["sequence_logits"]
    if logits.ndim != 3 or temporal_features.ndim != 3:
        raise RuntimeError(
            f"Expected time-major rank-3 tensors, got logits={tuple(logits.shape)} "
            f"and features={tuple(temporal_features.shape)}"
        )
    if logits.shape[1] != 1 or temporal_features.shape[1] != 1:
        raise RuntimeError(
            "CorrNet+ cache extraction requires a singleton batch dimension; "
            f"got logits={tuple(logits.shape)}, features={tuple(temporal_features.shape)}"
        )
    teacher_length = int(torch.as_tensor(output["feat_len"]).reshape(-1)[0].item())
    logits_array = logits[:, 0].detach().cpu().float().numpy()
    feature_array = temporal_features[:, 0].detach().cpu().float().numpy()
    validate_teacher_arrays(logits_array, feature_array, teacher_length)
    return {
        "features": feature_array,
        "logits": logits_array,
        "frame_count": int(frame_count),
        "teacher_length": teacher_length,
    }


def autocast_enabled_for_precision(
    device: torch.device,
    precision: str,
) -> bool:
    if precision not in INFERENCE_PRECISIONS:
        raise ValueError(
            f"Unsupported inference precision {precision!r}; "
            f"expected one of {INFERENCE_PRECISIONS}"
        )
    return device.type == "cuda" and precision == "fp16"


def infer_video_tensor(
    model: torch.nn.Module,
    video: torch.Tensor,
    *,
    frame_count: int,
    device: torch.device,
    precision: str = "fp16",
) -> dict[str, np.ndarray | int]:
    """Run a normalized unpadded T,C,H,W tensor through CorrNet+."""
    padded_video, padding = pad_video_for_temporal_conv(video)
    inputs = padded_video.unsqueeze(0).to(device)
    lengths = torch.tensor(
        [padding.padded_length],
        dtype=torch.long,
        device=device,
    )
    captured: dict[str, torch.Tensor] = {}

    def capture_features(_module, _inputs, output):
        if not isinstance(output, dict) or "predictions" not in output:
            raise RuntimeError("CorrNet+ temporal_model did not expose predictions")
        captured["value"] = output["predictions"]

    hook = model.temporal_model.register_forward_hook(capture_features)
    try:
        with torch.inference_mode():
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=autocast_enabled_for_precision(device, precision),
            ):
                output = model(inputs, lengths)
    finally:
        hook.remove()
    if "value" not in captured:
        raise RuntimeError("CorrNet+ temporal feature hook did not run")
    result = tensors_to_teacher_result(
        output,
        captured["value"],
        frame_count=frame_count,
    )
    if result["teacher_length"] != padding.output_length:
        raise RuntimeError(
            f"CorrNet+ reported teacher length {result['teacher_length']}, "
            f"expected {padding.output_length} from official temporal padding"
        )
    return result


def preprocess_bgr_frame(frame: np.ndarray) -> np.ndarray:
    """Apply the official CSL-Daily evaluation spatial transform."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Expected a BGR frame with shape H,W,3, got {frame.shape}")
    resized = cv2.resize(frame, OFFICIAL_RESIZE, interpolation=cv2.INTER_LANCZOS4)
    offset = (OFFICIAL_RESIZE[0] - OFFICIAL_CROP_SIZE) // 2
    cropped = resized[
        offset : offset + OFFICIAL_CROP_SIZE,
        offset : offset + OFFICIAL_CROP_SIZE,
    ]
    return cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)


def read_video(video_path: str | Path) -> tuple[torch.Tensor, int]:
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    try:
        while capture.isOpened():
            success, frame = capture.read()
            if not success:
                break
            frames.append(preprocess_bgr_frame(frame))
    finally:
        capture.release()
    if not frames:
        raise RuntimeError(f"Video contains no readable frames: {path}")
    array = np.stack(frames, axis=0)
    tensor = torch.from_numpy(array).to(torch.float32).permute(0, 3, 1, 2)
    tensor = tensor / 127.5 - 1.0
    return tensor, len(frames)


def temporal_padding_spec(
    frame_count: int,
    kernel_sizes: Sequence[str] = OFFICIAL_TEMPORAL_KERNELS,
) -> TemporalPaddingSpec:
    """Reproduce CorrNet+'s collate padding and resulting valid CTC length."""
    if frame_count <= 0:
        raise ValueError("frame_count must be positive")

    left_pad = 0
    last_stride = 1
    total_stride = 1
    for kernel in kernel_sizes:
        kind = kernel[0]
        size = int(kernel[1:])
        if kind == "K":
            left_pad = left_pad * last_stride + (size - 1) // 2
        elif kind == "P":
            last_stride = size
            total_stride *= size
        else:
            raise ValueError(f"Unsupported temporal kernel descriptor: {kernel!r}")

    rounded_length = math.ceil(frame_count / total_stride) * total_stride
    right_pad = rounded_length - frame_count + left_pad
    padded_length = frame_count + left_pad + right_pad

    output_length = padded_length
    for kernel in kernel_sizes:
        kind = kernel[0]
        size = int(kernel[1:])
        if kind == "K":
            output_length -= size - 1
        else:
            output_length //= size

    return TemporalPaddingSpec(
        left=left_pad,
        right=right_pad,
        padded_length=padded_length,
        output_length=output_length,
    )


def pad_video_for_temporal_conv(
    video: torch.Tensor,
    kernel_sizes: Sequence[str] = OFFICIAL_TEMPORAL_KERNELS,
) -> tuple[torch.Tensor, TemporalPaddingSpec]:
    """Replicate boundary frames exactly as the official video collate function."""
    if video.ndim != 4:
        raise ValueError(f"Expected video shape T,C,H,W, got {tuple(video.shape)}")
    spec = temporal_padding_spec(int(video.shape[0]), kernel_sizes)
    padded = torch.cat(
        (
            video[0].unsqueeze(0).expand(spec.left, -1, -1, -1),
            video,
            video[-1].unsqueeze(0).expand(spec.right, -1, -1, -1),
        ),
        dim=0,
    )
    return padded, spec


class CorrNetPlusRunner:
    def __init__(
        self,
        *,
        project_root: str | Path,
        checkpoint_path: str | Path,
        gloss_dict_path: str | Path,
        device: str = "cuda",
        precision: str = "fp16",
        model_class=None,
    ) -> None:
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; pass --device cpu explicitly")
        self.device = torch.device(device)
        autocast_enabled_for_precision(self.device, precision)
        self.precision = precision
        self.model = build_corrnet_plus(
            project_root,
            gloss_dict_path=gloss_dict_path,
            model_class=model_class,
        )
        strict_load_checkpoint(
            self.model,
            checkpoint_path,
            map_location=self.device,
        )
        self.model.to(self.device).eval()

    def infer_video(self, video_path: str | Path) -> dict[str, np.ndarray | int]:
        video, frame_count = read_video(video_path)
        return infer_video_tensor(
            self.model,
            video,
            frame_count=frame_count,
            device=self.device,
            precision=self.precision,
        )
