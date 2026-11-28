"""Adapter for the official SlowFastSign CSL-Daily teacher.

The upstream checkout and checkpoint intentionally remain external.  This
module supplies the stable boundary used by this project: exact evaluation
preprocessing, fused temporal features, and student-native CTC logits.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch


FEATURE_DIM = 1024
STUDENT_NUM_CLASSES = 2005
STUDENT_BLANK_ID = 2004
DEFAULT_FILL_VALUE = -10_000.0
OFFICIAL_FRAME_SIZE = 256
OFFICIAL_TOP_CROP_ROWS = 40
OFFICIAL_NORMALIZATION_MEAN = 0.45
OFFICIAL_NORMALIZATION_STD = 0.225


@dataclass(frozen=True)
class SlowFastClassMapping:
    """Dense mapping from SlowFastSign class IDs to student class IDs."""

    teacher_to_student: np.ndarray
    student_num_classes: int
    student_blank_id: int

    @property
    def teacher_num_classes(self) -> int:
        return int(self.teacher_to_student.shape[0])


@dataclass(frozen=True)
class TemporalPadding:
    left: int
    right: int
    total_stride: int
    padded_length: int


def _teacher_class_id(value: Any) -> int:
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)
        if value.size == 0:
            raise ValueError("teacher gloss entry cannot be empty")
        value = value[0]
    elif isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("teacher gloss entry cannot be empty")
        value = value[0]
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid teacher class id: {value!r}") from error


def load_teacher_gloss_dict(path: os.PathLike[str] | str) -> dict[str, Any]:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SlowFastSign gloss dictionary not found: {path}")
    loaded = np.load(path, allow_pickle=True)
    if isinstance(loaded, np.ndarray) and loaded.shape == ():
        loaded = loaded.item()
    if not isinstance(loaded, dict):
        raise TypeError("SlowFastSign gloss dictionary must contain a Python dict")
    return {str(token): value for token, value in loaded.items()}


def load_student_gloss_vocab(path: os.PathLike[str] | str) -> dict[str, int]:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Student gloss vocabulary not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    vocabulary = payload.get("vocab", payload) if isinstance(payload, dict) else None
    if not isinstance(vocabulary, dict):
        raise TypeError("Student gloss vocabulary must be a JSON object or contain 'vocab'")
    result = {str(token): int(class_id) for token, class_id in vocabulary.items()}
    if len(set(result.values())) != len(result):
        raise ValueError("student vocabulary contains duplicate class ids")
    return result


def build_class_mapping(
    teacher_gloss_dict: Mapping[str, Any],
    student_gloss_vocab: Mapping[str, int],
    *,
    student_num_classes: int = STUDENT_NUM_CLASSES,
    student_blank_id: int = STUDENT_BLANK_ID,
) -> SlowFastClassMapping:
    """Build an exact gloss-string mapping and reserve teacher class 0 as blank."""
    student_num_classes = int(student_num_classes)
    student_blank_id = int(student_blank_id)
    if not 0 <= student_blank_id < student_num_classes:
        raise ValueError("student_blank_id must be within student_num_classes")
    teacher_ids: dict[int, str] = {}
    for token, raw_class_id in teacher_gloss_dict.items():
        class_id = _teacher_class_id(raw_class_id)
        if class_id <= 0:
            raise ValueError(
                f"teacher gloss {token!r} uses class id {class_id}; class 0 is reserved for CTC blank"
            )
        if class_id in teacher_ids:
            raise ValueError(
                f"duplicate teacher class id {class_id}: {teacher_ids[class_id]!r} and {token!r}"
            )
        teacher_ids[class_id] = str(token)
    expected_ids = set(range(1, len(teacher_ids) + 1))
    if set(teacher_ids) != expected_ids:
        raise ValueError("teacher gloss class ids must be dense from 1 through vocabulary size")

    mapping = np.empty(len(teacher_ids) + 1, dtype=np.int64)
    mapping[0] = student_blank_id
    used_student_ids = {student_blank_id}
    for teacher_id in range(1, len(mapping)):
        token = teacher_ids[teacher_id]
        if token not in student_gloss_vocab:
            raise ValueError(f"teacher gloss {token!r} is missing from student vocabulary")
        student_id = int(student_gloss_vocab[token])
        if not 0 <= student_id < student_num_classes:
            raise ValueError(
                f"student class id for {token!r} is outside [0, {student_num_classes}): {student_id}"
            )
        if student_id == student_blank_id:
            raise ValueError(f"student gloss {token!r} collides with CTC blank")
        if student_id in used_student_ids:
            raise ValueError(f"multiple teacher glosses map to student class id {student_id}")
        mapping[teacher_id] = student_id
        used_student_ids.add(student_id)
    return SlowFastClassMapping(mapping, student_num_classes, student_blank_id)


def remap_teacher_logits(
    logits: np.ndarray,
    mapping: SlowFastClassMapping,
    *,
    fill_value: float = DEFAULT_FILL_VALUE,
) -> np.ndarray:
    logits = np.asarray(logits)
    if logits.ndim != 2 or logits.shape[1] != mapping.teacher_num_classes:
        raise ValueError(
            "teacher logits must have shape "
            f"[T,{mapping.teacher_num_classes}], got {tuple(logits.shape)}"
        )
    result = np.full(
        (logits.shape[0], mapping.student_num_classes),
        fill_value,
        dtype=logits.dtype,
    )
    result[:, mapping.teacher_to_student] = logits
    return result


def preprocess_rgb_frames(
    frames: Sequence[np.ndarray],
    *,
    resize_size: int = 256,
    input_size: int = 224,
    top_crop_rows: int = OFFICIAL_TOP_CROP_ROWS,
) -> torch.Tensor:
    """Reproduce official CSL-Daily evaluation preprocessing for RGB frames."""
    resize_size = int(resize_size)
    input_size = int(input_size)
    top_crop_rows = int(top_crop_rows)
    if resize_size <= 0 or input_size <= 0 or input_size > resize_size:
        raise ValueError("require 0 < input_size <= resize_size")
    if top_crop_rows < 0 or top_crop_rows >= resize_size:
        raise ValueError("top_crop_rows must be within the source frame height")
    if not frames:
        raise ValueError("video contains no frames")
    processed: list[np.ndarray] = []
    for index, frame in enumerate(frames):
        array = np.asarray(frame)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError(f"RGB frame {index} must have shape [H,W,3], got {array.shape}")
        if array.shape[:2] != (resize_size, resize_size):
            raise ValueError(
                f"official CSL-Daily frame {index} must be {resize_size}x{resize_size}, "
                f"got {array.shape[1]}x{array.shape[0]}"
            )
        cropped = array[top_crop_rows:, :, :]
        resized = cv2.resize(
            cropped,
            (resize_size, resize_size),
            interpolation=cv2.INTER_LINEAR,
        )
        offset = (resize_size - input_size) // 2
        processed.append(
            np.ascontiguousarray(
                resized[offset : offset + input_size, offset : offset + input_size]
            )
        )
    array = np.stack(processed, axis=0)
    tensor = torch.from_numpy(array).permute(0, 3, 1, 2).float()
    return tensor.div_(255.0).sub_(OFFICIAL_NORMALIZATION_MEAN).div_(
        OFFICIAL_NORMALIZATION_STD
    )


def read_video_rgb(path: os.PathLike[str] | str) -> list[np.ndarray]:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"CSL-Daily video not found: {path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from video: {path}")
    return frames


def read_preprocessed_video(
    path: os.PathLike[str] | str,
    *,
    resize_size: int = 256,
    input_size: int = 224,
    top_crop_rows: int = OFFICIAL_TOP_CROP_ROWS,
) -> torch.Tensor:
    """Legacy MP4 reader using official spatial transforms after frame decoding."""
    resize_size = int(resize_size)
    input_size = int(input_size)
    if resize_size <= 0 or input_size <= 0 or input_size > resize_size:
        raise ValueError("require 0 < input_size <= resize_size")
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"CSL-Daily video not found: {path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {path}")
    official_sized_frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            official_sized_frames.append(
                cv2.resize(
                    rgb,
                    (resize_size, resize_size),
                    interpolation=cv2.INTER_LANCZOS4,
                )
            )
    finally:
        capture.release()
    if not official_sized_frames:
        raise RuntimeError(f"No frames decoded from video: {path}")
    return preprocess_rgb_frames(
        official_sized_frames,
        resize_size=resize_size,
        input_size=input_size,
        top_crop_rows=top_crop_rows,
    )


def read_preprocessed_frame_directory(
    sample_directory: os.PathLike[str] | str,
    *,
    resize_size: int = OFFICIAL_FRAME_SIZE,
    input_size: int = 224,
    top_crop_rows: int = OFFICIAL_TOP_CROP_ROWS,
) -> torch.Tensor:
    """Load one official CSL-Daily ``frames_256x256/<sample_id>`` sequence."""
    sample_directory = Path(sample_directory).resolve()
    if not sample_directory.is_dir():
        raise FileNotFoundError(
            f"Official CSL-Daily sample frame directory not found: {sample_directory}"
        )
    frame_paths = sorted(
        path
        for path in sample_directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not frame_paths:
        raise RuntimeError(
            f"Official CSL-Daily sample directory contains no image frames: {sample_directory}"
        )
    frames: list[np.ndarray] = []
    for frame_path in frame_paths:
        bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"OpenCV could not read CSL-Daily frame: {frame_path}")
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return preprocess_rgb_frames(
        frames,
        resize_size=resize_size,
        input_size=input_size,
        top_crop_rows=top_crop_rows,
    )


def _kernel_entry(entry: Any) -> tuple[str, int]:
    if isinstance(entry, str):
        if len(entry) < 2:
            raise ValueError(f"invalid temporal kernel descriptor: {entry!r}")
        return entry[0].upper(), int(entry[1:])
    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
        return str(entry[0]).upper(), int(entry[1])
    raise ValueError(f"invalid temporal kernel descriptor: {entry!r}")


def temporal_padding(num_frames: int, kernel_sizes: Sequence[Any]) -> TemporalPadding:
    """Mirror `BaseFeeder.collate_fn` from the upstream CSLR data loader."""
    num_frames = int(num_frames)
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    left_pad = 0
    last_stride = 1
    total_stride = 1
    for entry in kernel_sizes:
        kind, size = _kernel_entry(entry)
        if size <= 0:
            raise ValueError(f"temporal kernel size must be positive: {entry!r}")
        if kind == "K":
            left_pad *= last_stride
            left_pad += (size - 1) // 2
        elif kind == "P":
            last_stride = size
            total_stride *= last_stride
        else:
            raise ValueError(f"unknown temporal kernel kind {kind!r}")
    padded_length = int(math.ceil(num_frames / total_stride) * total_stride + 2 * left_pad)
    right_pad = padded_length - num_frames - left_pad
    return TemporalPadding(left_pad, right_pad, total_stride, padded_length)


def pad_video_for_slowfastsign(
    video: torch.Tensor,
    kernel_sizes: Sequence[Any],
) -> tuple[torch.Tensor, int]:
    if video.ndim != 4 or video.shape[0] <= 0:
        raise ValueError(f"video must have shape [T,C,H,W], got {tuple(video.shape)}")
    padding = temporal_padding(video.shape[0], kernel_sizes)
    pieces = []
    if padding.left:
        pieces.append(video[0:1].expand(padding.left, -1, -1, -1))
    pieces.append(video)
    if padding.right:
        pieces.append(video[-1:].expand(padding.right, -1, -1, -1))
    return torch.cat(pieces, dim=0), padding.padded_length


def select_fused_outputs(
    output: Mapping[str, Any],
    captured_features: torch.Tensor,
    *,
    expected_feature_dim: int = FEATURE_DIM,
) -> tuple[torch.Tensor, torch.Tensor]:
    if "feat_len" not in output or "sequence_logits" not in output:
        raise KeyError("SlowFastSign output must contain feat_len and sequence_logits")
    sequence_logits = output["sequence_logits"]
    logits = sequence_logits[0] if isinstance(sequence_logits, (list, tuple)) else sequence_logits
    if not torch.is_tensor(logits) or logits.ndim != 3:
        raise ValueError("fused sequence logits must have shape [T,B,C]")
    if not torch.is_tensor(captured_features) or captured_features.ndim != 3:
        raise ValueError("captured fused features must have shape [T,B,H]")
    if captured_features.shape[2] != expected_feature_dim:
        raise ValueError(
            f"SlowFastSign fused features must have width {expected_feature_dim}, "
            f"got {captured_features.shape[2]}"
        )
    lengths = torch.as_tensor(output["feat_len"]).reshape(-1)
    if lengths.numel() != logits.shape[1] or logits.shape[:2] != captured_features.shape[:2]:
        raise ValueError("SlowFastSign feature/logit batch and time dimensions do not match")
    if logits.shape[1] != 1:
        raise ValueError("offline adapter currently requires batch size 1")
    length = int(lengths[0].item())
    if length <= 0 or length > logits.shape[0]:
        raise ValueError(f"invalid SlowFastSign output length {length} for T={logits.shape[0]}")
    return captured_features[:length, 0], logits[:length, 0]


def slowfastsign_source_commit(teacher_root: os.PathLike[str] | str) -> str:
    root = Path(teacher_root).resolve()
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class SlowFastSignTeacher:
    """Load and run the official fused SlowFastSign CSL-Daily branch."""

    def __init__(
        self,
        *,
        teacher_root: os.PathLike[str] | str,
        checkpoint_path: os.PathLike[str] | str,
        teacher_gloss_path: os.PathLike[str] | str,
        student_gloss_path: os.PathLike[str] | str,
        device: str = "cuda:0",
        precision: str = "fp16",
        slowfast_config: str = "SLOWFAST_64x2_R101_50_50.yaml",
        resize_size: int = 256,
        input_size: int = 224,
        top_crop_rows: int = OFFICIAL_TOP_CROP_ROWS,
        student_num_classes: int = STUDENT_NUM_CLASSES,
        student_blank_id: int = STUDENT_BLANK_ID,
    ):
        self.teacher_root = Path(teacher_root).resolve()
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.teacher_gloss_path = Path(teacher_gloss_path).resolve()
        self.student_gloss_path = Path(student_gloss_path).resolve()
        self.device = torch.device(device)
        self.precision = str(precision)
        self.resize_size = int(resize_size)
        self.input_size = int(input_size)
        self.top_crop_rows = int(top_crop_rows)
        if self.precision not in {"fp16", "fp32"}:
            raise ValueError("precision must be fp16 or fp32")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {self.device}")
        if self.precision == "fp16" and self.device.type != "cuda":
            raise ValueError("fp16 SlowFastSign inference requires CUDA")

        teacher_gloss = load_teacher_gloss_dict(self.teacher_gloss_path)
        student_gloss = load_student_gloss_vocab(self.student_gloss_path)
        self.class_mapping = build_class_mapping(
            teacher_gloss,
            student_gloss,
            student_num_classes=student_num_classes,
            student_blank_id=student_blank_id,
        )
        self.model = self._load_model(teacher_gloss, slowfast_config)
        self.kernel_sizes = list(self.model.conv1d.kernel_size)
        self._captured_features: list[torch.Tensor] = []
        self._feature_hook = self.model.classifier[0].register_forward_pre_hook(
            self._capture_classifier_input
        )

    def _validate_checkout(self, config_path: Path) -> None:
        required = [
            self.teacher_root / "slr_network_multi.py",
            self.teacher_root / "modules",
            self.teacher_root / "slowfast_modules",
            config_path,
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Incomplete SlowFastSign checkout; missing: " + ", ".join(missing)
            )
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"SlowFastSign checkpoint not found: {self.checkpoint_path}")

    def _load_model(self, teacher_gloss: Mapping[str, Any], slowfast_config: str):
        config_path = Path(slowfast_config)
        if not config_path.is_absolute():
            config_path = self.teacher_root / "slowfast_modules" / "configs" / config_path
        config_path = config_path.resolve()
        self._validate_checkout(config_path)

        for namespace in ("slr_network_multi", "modules", "slowfast_modules", "utils"):
            loaded = sys.modules.get(namespace)
            loaded_file = getattr(loaded, "__file__", None) if loaded else None
            if loaded_file and self.teacher_root not in Path(loaded_file).resolve().parents:
                raise RuntimeError(
                    f"Python namespace {namespace!r} is already loaded from {loaded_file}; "
                    "run extraction in a fresh process"
                )
        sys.path.insert(0, str(self.teacher_root))
        try:
            module = importlib.import_module("slr_network_multi")
        finally:
            try:
                sys.path.remove(str(self.teacher_root))
            except ValueError:
                pass
        module_path = Path(module.__file__).resolve()
        if self.teacher_root not in module_path.parents:
            raise RuntimeError(f"Loaded slr_network_multi from unexpected path: {module_path}")

        model = module.SLRModel(
            num_classes=self.class_mapping.teacher_num_classes,
            c2d_type="slowfast101",
            conv_type=2,
            load_pkl=False,
            slowfast_config=str(config_path),
            slowfast_args=[],
            use_bn=1,
            hidden_size=FEATURE_DIM,
            gloss_dict=dict(teacher_gloss),
            loss_weights={"SeqCTC": 1.0},
            weight_norm=True,
            share_classifier=1,
        )
        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        if not isinstance(state_dict, Mapping):
            raise TypeError("SlowFastSign checkpoint must contain model_state_dict")
        normalized = {
            str(key).removeprefix("module.").replace(".module", ""): value
            for key, value in state_dict.items()
        }
        model.load_state_dict(normalized, strict=True)
        return model.eval().to(self.device)

    def _capture_classifier_input(self, _module, inputs) -> None:
        if not inputs or not torch.is_tensor(inputs[0]):
            raise RuntimeError("SlowFastSign classifier hook did not receive a tensor")
        self._captured_features.append(inputs[0])

    def extract_video(
        self,
        video_path: os.PathLike[str] | str,
    ) -> tuple[np.ndarray, np.ndarray]:
        video = read_preprocessed_video(
            video_path,
            resize_size=self.resize_size,
            input_size=self.input_size,
            top_crop_rows=self.top_crop_rows,
        )
        return self._extract_preprocessed_tensor(video)

    def extract_frame_directory(
        self,
        sample_directory: os.PathLike[str] | str,
    ) -> tuple[np.ndarray, np.ndarray]:
        video = read_preprocessed_frame_directory(
            sample_directory,
            resize_size=self.resize_size,
            input_size=self.input_size,
            top_crop_rows=self.top_crop_rows,
        )
        return self._extract_preprocessed_tensor(video)

    def _extract_preprocessed_tensor(
        self,
        video: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray]:
        video, padded_length = pad_video_for_slowfastsign(video, self.kernel_sizes)
        batch = video.unsqueeze(0).to(self.device, non_blocking=True)
        lengths = torch.tensor([padded_length], dtype=torch.long, device=self.device)
        self._captured_features.clear()
        autocast_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if self.precision == "fp16"
            else nullcontext()
        )
        # The upstream top-level forward runs beam decoding whenever
        # `self.training` is false.  Keep every child in eval mode, but flip
        # only the top-level flag so extraction returns tensors without doing
        # an unnecessary decode for every sample.
        self.model.eval()
        self.model.training = True
        try:
            with torch.inference_mode(), autocast_context:
                output = self.model(batch, lengths)
        finally:
            self.model.training = False
        if not self._captured_features:
            raise RuntimeError("SlowFastSign fused classifier hook was not called")
        features, logits = select_fused_outputs(output, self._captured_features[-1])
        raw_logits = logits.detach().float().cpu().numpy()
        student_logits = remap_teacher_logits(raw_logits, self.class_mapping)
        features_array = features.detach().float().cpu().numpy()
        output_dtype = np.float16 if self.precision == "fp16" else np.float32
        return features_array.astype(output_dtype), student_logits.astype(output_dtype)

    def close(self) -> None:
        if getattr(self, "_feature_hook", None) is not None:
            self._feature_hook.remove()
            self._feature_hook = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
