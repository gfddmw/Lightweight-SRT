"""Fail-closed adapter for the official MSKA-SLR CSL-Daily teacher."""

from __future__ import annotations

import importlib
import importlib.util
import importlib.machinery
import json
import math
import os
import pickle
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from types import ModuleType
from typing import Any, Mapping

import numpy as np
import torch


FEATURE_DIM = 512
STUDENT_NUM_CLASSES = 2005
STUDENT_BLANK_ID = 2004
MSKA_BLANK_ID = 0
DEFAULT_FILL_VALUE = -10_000.0
OFFICIAL_IMAGE_SIZE = 512
OFFICIAL_MAX_FRAMES = 400
TEMPORAL_STRIDE = 4


@dataclass(frozen=True)
class MSKAClassMapping:
    teacher_to_student: np.ndarray
    student_num_classes: int
    student_blank_id: int
    teacher_blank_id: int = MSKA_BLANK_ID

    @property
    def teacher_num_classes(self) -> int:
        return int(self.teacher_to_student.shape[0])


def load_mska_gloss_vocab(path: os.PathLike[str] | str) -> dict[str, int]:
    """Load the trusted official ``gloss2ids.pkl`` and validate dense IDs."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"MSKA gloss vocabulary not found: {path}")
    with path.open("rb") as stream:
        payload = pickle.load(stream)
    if not isinstance(payload, Mapping) or not payload:
        raise TypeError("MSKA gloss vocabulary must contain a non-empty mapping")
    result = {str(token): int(class_id) for token, class_id in payload.items()}
    if len(set(result.values())) != len(result):
        raise ValueError("MSKA gloss vocabulary contains duplicate class ids")
    if set(result.values()) != set(range(len(result))):
        raise ValueError("MSKA gloss class ids must be dense from 0")
    silence_tokens = [token for token in ("<s>", "<si>") if token in result]
    if len(silence_tokens) != 1 or result[silence_tokens[0]] != MSKA_BLANK_ID:
        raise ValueError("MSKA vocabulary must use <s> or <si> as class-0 CTC blank")
    return result


def load_student_gloss_vocab(path: os.PathLike[str] | str) -> dict[str, int]:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Student gloss vocabulary not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    vocabulary = payload.get("vocab", payload) if isinstance(payload, Mapping) else None
    if not isinstance(vocabulary, Mapping):
        raise TypeError("Student gloss vocabulary must be a JSON object or contain 'vocab'")
    result = {str(token): int(class_id) for token, class_id in vocabulary.items()}
    if len(set(result.values())) != len(result):
        raise ValueError("student vocabulary contains duplicate class ids")
    return result


def _student_token_for_teacher(token: str) -> str | None:
    aliases = {
        "<pad>": "<PAD>",
        "<unk>": "<UNK>",
        "</s>": "<EOS>",
    }
    lowered = token.lower()
    if lowered in {"<s>", "<si>"}:
        return None
    return aliases.get(lowered, token)


def build_class_mapping(
    teacher_gloss_vocab: Mapping[str, int],
    student_gloss_vocab: Mapping[str, int],
    *,
    student_num_classes: int = STUDENT_NUM_CLASSES,
    student_blank_id: int = STUDENT_BLANK_ID,
) -> MSKAClassMapping:
    student_num_classes = int(student_num_classes)
    student_blank_id = int(student_blank_id)
    if not 0 <= student_blank_id < student_num_classes:
        raise ValueError("student_blank_id must be within student_num_classes")
    teacher_by_id: dict[int, str] = {}
    for token, raw_class_id in teacher_gloss_vocab.items():
        class_id = int(raw_class_id)
        if class_id in teacher_by_id:
            raise ValueError(f"duplicate MSKA class id {class_id}")
        teacher_by_id[class_id] = str(token)
    if set(teacher_by_id) != set(range(len(teacher_by_id))):
        raise ValueError("MSKA gloss class ids must be dense from 0")
    if teacher_by_id.get(MSKA_BLANK_ID, "").lower() not in {"<s>", "<si>"}:
        raise ValueError("MSKA class 0 must be the CTC blank token <s> or <si>")

    mapping = np.empty(len(teacher_by_id), dtype=np.int64)
    mapping[MSKA_BLANK_ID] = student_blank_id
    used = {student_blank_id}
    student_casefold: dict[str, list[str]] = {}
    for token in student_gloss_vocab:
        student_casefold.setdefault(str(token).casefold(), []).append(str(token))
    for teacher_id in range(1, len(teacher_by_id)):
        teacher_token = teacher_by_id[teacher_id]
        student_token = _student_token_for_teacher(teacher_token)
        if student_token is None:
            raise ValueError(f"unexpected extra MSKA silence token {teacher_token!r}")
        if student_token not in student_gloss_vocab:
            candidates = student_casefold.get(student_token.casefold(), [])
            if len(candidates) != 1:
                raise ValueError(
                    f"MSKA gloss {teacher_token!r} is missing from student vocabulary"
                )
            student_token = candidates[0]
        student_id = int(student_gloss_vocab[student_token])
        if not 0 <= student_id < student_num_classes:
            raise ValueError(f"student class id out of range for {student_token!r}")
        if student_id in used:
            raise ValueError(
                f"MSKA gloss {teacher_token!r} maps to duplicate student class {student_id}"
            )
        used.add(student_id)
        mapping[teacher_id] = student_id
    return MSKAClassMapping(
        teacher_to_student=mapping,
        student_num_classes=student_num_classes,
        student_blank_id=student_blank_id,
        teacher_blank_id=MSKA_BLANK_ID,
    )


def remap_logits(
    teacher_logits: torch.Tensor,
    mapping: MSKAClassMapping,
    *,
    fill_value: float = DEFAULT_FILL_VALUE,
) -> torch.Tensor:
    if teacher_logits.ndim < 2:
        raise ValueError("MSKA logits must have a class dimension")
    if teacher_logits.shape[-1] != mapping.teacher_num_classes:
        raise ValueError(
            f"MSKA logits have {teacher_logits.shape[-1]} classes, expected "
            f"{mapping.teacher_num_classes}"
        )
    output = teacher_logits.new_full(
        (*teacher_logits.shape[:-1], mapping.student_num_classes),
        float(fill_value),
    )
    destination = torch.as_tensor(
        mapping.teacher_to_student,
        dtype=torch.long,
        device=teacher_logits.device,
    )
    output.index_copy_(-1, destination, teacher_logits)
    return output


def fuse_hand_logits(left_logits: torch.Tensor, right_logits: torch.Tensor) -> torch.Tensor:
    """Return log of the equally weighted left/right posterior mixture."""
    if left_logits.shape != right_logits.shape or left_logits.ndim != 3:
        raise ValueError("left and right logits must have matching [B,T,C] shapes")
    left_log_prob = torch.log_softmax(left_logits, dim=-1)
    right_log_prob = torch.log_softmax(right_logits, dim=-1)
    return torch.logaddexp(left_log_prob, right_log_prob) - math.log(2.0)


def normalize_csl_daily_keypoints(keypoints: np.ndarray | torch.Tensor) -> np.ndarray:
    """Apply the exact MSKA CSL-Daily evaluation coordinate normalization."""
    if torch.is_tensor(keypoints):
        keypoints = keypoints.detach().cpu().numpy()
    value = np.asarray(keypoints, dtype=np.float32)
    if value.ndim != 3 or value.shape[-1] != 3:
        raise ValueError(f"MSKA keypoints must be [T,V,3], got {value.shape}")
    if value.shape[0] <= 0 or value.shape[1] <= 0:
        raise ValueError("MSKA keypoint sequence cannot be empty")
    output = np.array(value.transpose(2, 0, 1), dtype=np.float32, copy=True)
    output[0] /= float(OFFICIAL_IMAGE_SIZE)
    output[1] = (float(OFFICIAL_IMAGE_SIZE) - output[1]) / float(OFFICIAL_IMAGE_SIZE)
    output[:2] = (output[:2] - 0.5) / 0.5
    if not np.isfinite(output).all():
        raise ValueError("MSKA keypoints contain NaN or infinity")
    return output


def student_output_length(frame_count: int, temporal_stride: int = TEMPORAL_STRIDE) -> int:
    frame_count = int(frame_count)
    temporal_stride = int(temporal_stride)
    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    if temporal_stride <= 0:
        raise ValueError("temporal_stride must be positive")
    return (frame_count - 1) // temporal_stride + 1


def prepare_keypoint_chunks(
    keypoints: np.ndarray,
    *,
    max_frames: int = OFFICIAL_MAX_FRAMES,
    temporal_stride: int = TEMPORAL_STRIDE,
) -> list[np.ndarray]:
    """Split `[C,T,V]` keypoints and replicate-pad every chunk to the stride."""
    value = np.asarray(keypoints, dtype=np.float32)
    if value.ndim != 3:
        raise ValueError(f"keypoints must be [C,T,V], got {value.shape}")
    if value.shape[1] <= 0:
        raise ValueError("keypoint sequence cannot be empty")
    max_frames = int(max_frames)
    temporal_stride = int(temporal_stride)
    if max_frames <= 0 or max_frames % temporal_stride != 0:
        raise ValueError("max_frames must be a positive multiple of temporal_stride")
    chunks: list[np.ndarray] = []
    for start in range(0, value.shape[1], max_frames):
        chunk = np.array(value[:, start : start + max_frames, :], copy=True)
        remainder = chunk.shape[1] % temporal_stride
        if remainder:
            pad_count = temporal_stride - remainder
            tail = np.repeat(chunk[:, -1:, :], pad_count, axis=1)
            chunk = np.concatenate([chunk, tail], axis=1)
        chunks.append(chunk)
    expected = student_output_length(value.shape[1], temporal_stride)
    actual = sum(chunk.shape[1] // temporal_stride for chunk in chunks)
    if actual != expected:
        raise RuntimeError(f"MSKA chunking changed output time: {actual} != {expected}")
    return chunks


def mska_source_commit(teacher_root: os.PathLike[str] | str) -> str:
    root = Path(teacher_root).resolve()
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as error:
        raise ImportError("PyYAML is required to load the official MSKA config") from error
    with path.open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise TypeError("MSKA config must contain a YAML mapping")
    return payload


def extract_recognition_state_dict(checkpoint: Any) -> dict[str, Any]:
    """Extract only the official S2G recognition weights from an MSKA checkpoint."""
    if not isinstance(checkpoint, Mapping) or not isinstance(checkpoint.get("model"), Mapping):
        raise TypeError("Official MSKA checkpoint must contain a 'model' state_dict")
    normalized = {
        str(key).removeprefix("module."): value
        for key, value in checkpoint["model"].items()
    }
    unexpected = [key for key in normalized if not key.startswith("recognition_network.")]
    if unexpected:
        raise RuntimeError(
            "MSKA S2G checkpoint contains non-recognition weights; first=" + unexpected[0]
        )
    state = {
        key.removeprefix("recognition_network."): value
        for key, value in normalized.items()
    }
    if not state:
        raise RuntimeError("MSKA S2G checkpoint contains no recognition weights")
    return state


class MSKATeacher:
    """Run the official MSKA hand mixture and fused head in one forward pass."""

    def __init__(
        self,
        *,
        teacher_root: os.PathLike[str] | str,
        checkpoint_path: os.PathLike[str] | str,
        config_path: os.PathLike[str] | str,
        teacher_gloss_path: os.PathLike[str] | str,
        student_gloss_path: os.PathLike[str] | str,
        device: str = "cuda:0",
        precision: str = "fp16",
        student_num_classes: int = STUDENT_NUM_CLASSES,
        student_blank_id: int = STUDENT_BLANK_ID,
    ):
        self.teacher_root = Path(teacher_root).resolve()
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.config_path = Path(config_path).resolve()
        self.teacher_gloss_path = Path(teacher_gloss_path).resolve()
        self.student_gloss_path = Path(student_gloss_path).resolve()
        self.device = torch.device(device)
        self.precision = str(precision)
        if self.device.type != "cuda":
            raise ValueError("The official MSKA implementation requires a CUDA device")
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {self.device}")
        if self.precision not in {"fp16", "fp32"}:
            raise ValueError("precision must be fp16 or fp32")
        self._validate_assets()
        teacher_vocab = load_mska_gloss_vocab(self.teacher_gloss_path)
        student_vocab = load_student_gloss_vocab(self.student_gloss_path)
        self.class_mapping = build_class_mapping(
            teacher_vocab,
            student_vocab,
            student_num_classes=student_num_classes,
            student_blank_id=student_blank_id,
        )
        self.config = _load_yaml(self.config_path)
        recognition_cfg = self.config.get("model", {}).get("RecognitionNetwork", {})
        if recognition_cfg.get("input_type") != "keypoint":
            raise ValueError("MSKA adapter requires the official keypoint RecognitionNetwork")
        recognition_cfg.setdefault("GlossTokenizer", {})["gloss2id_file"] = str(
            self.teacher_gloss_path
        )
        if "gloss" in self.config:
            self.config["gloss"]["gloss2id_file"] = str(self.teacher_gloss_path)
        self.model = self._load_model()

    def _validate_assets(self) -> None:
        required_source = [
            self.teacher_root / "recognition.py",
            self.teacher_root / "Visualhead.py",
            self.teacher_root / "Tokenizer.py",
            self.teacher_root / "utils.py",
        ]
        missing = [str(path) for path in required_source if not path.is_file()]
        if missing:
            raise FileNotFoundError("Incomplete MSKA checkout; missing: " + ", ".join(missing))
        for label, path in (
            ("MSKA checkpoint", self.checkpoint_path),
            ("MSKA config", self.config_path),
            ("MSKA gloss vocabulary", self.teacher_gloss_path),
            ("student gloss vocabulary", self.student_gloss_path),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"{label} not found: {path}")

    def _load_model(self):
        namespaces = ("recognition", "Visualhead", "Tokenizer", "utils")
        for namespace in namespaces:
            loaded = sys.modules.get(namespace)
            loaded_file = getattr(loaded, "__file__", None) if loaded else None
            if loaded_file and self.teacher_root not in Path(loaded_file).resolve().parents:
                raise RuntimeError(
                    f"Python namespace {namespace!r} is already loaded from {loaded_file}; "
                    "run extraction in a fresh process"
                )
        temporary_modules: list[str] = []

        def install_stub(name: str, **attributes: Any) -> None:
            if importlib.util.find_spec(name) is not None:
                return
            module = ModuleType(name)
            module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
            for attribute, value in attributes.items():
                setattr(module, attribute, value)
            sys.modules[name] = module
            temporary_modules.append(name)

        class _UnavailableMBartTokenizer:
            @classmethod
            def from_pretrained(cls, *args: Any, **kwargs: Any):
                raise RuntimeError("MBart is unavailable in the logits-only MSKA adapter")

        def unavailable_einops(*args: Any, **kwargs: Any):
            raise RuntimeError("einops is unavailable in the logits-only MSKA adapter")

        # The official source imports these optional translation/decoding packages
        # at module scope, although S2G feature extraction does not execute them.
        install_stub("tensorflow")
        install_stub("transformers", MBartTokenizer=_UnavailableMBartTokenizer)
        install_stub("einops", rearrange=unavailable_einops, repeat=unavailable_einops)

        sys.path.insert(0, str(self.teacher_root))
        try:
            module = importlib.import_module("recognition")
        finally:
            try:
                sys.path.remove(str(self.teacher_root))
            except ValueError:
                pass
            for name in temporary_modules:
                sys.modules.pop(name, None)
        if self.teacher_root not in Path(module.__file__).resolve().parents:
            raise RuntimeError(f"Loaded MSKA recognition module from unexpected path: {module.__file__}")
        args = SimpleNamespace(device=str(self.device), eval=True, resume=str(self.checkpoint_path))
        recognition = module.Recognition(
            cfg=self.config["model"]["RecognitionNetwork"],
            args=args,
        )
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        state = extract_recognition_state_dict(checkpoint)
        recognition.load_state_dict(state, strict=True)
        recognition = recognition.eval().to(self.device)
        return SimpleNamespace(recognition_network=recognition)

    @torch.inference_mode()
    def _infer_chunk(self, chunk: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if chunk.shape[0] != 3 or chunk.shape[2] != 133 or chunk.shape[1] % 4:
            raise ValueError(f"MSKA normalized chunk must be [3,4k,133], got {chunk.shape}")
        expected_time = chunk.shape[1] // TEMPORAL_STRIDE
        keypoint = torch.from_numpy(chunk).unsqueeze(0).to(self.device)
        valid_length = torch.tensor([expected_time], dtype=torch.long, device=self.device)
        mask = torch.ones((1, 1, expected_time), dtype=torch.bool, device=self.device)
        recognition = self.model.recognition_network
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if self.precision == "fp16"
            else nullcontext()
        )
        cuda_index = self.device.index if self.device.index is not None else torch.cuda.current_device()
        with torch.cuda.device(cuda_index), autocast:
            fuse, left, right, _body = recognition.visual_backbone_keypoint(
                {"keypoint": keypoint}
            )
            fuse_head = recognition.fuse_visual_head(
                x=fuse,
                mask=mask,
                valid_len_in=valid_length,
            )
            left_head = recognition.left_visual_head(
                x=left,
                mask=mask,
                valid_len_in=valid_length,
            )
            right_head = recognition.right_visual_head(
                x=right,
                mask=mask,
                valid_len_in=valid_length,
            )
            fused_logits = fuse_head["gloss_logits"]
            hand_logits = fuse_hand_logits(
                left_head["gloss_logits"],
                right_head["gloss_logits"],
            )
            features = fuse_head["gloss_feature"]
        for label, value, width in (
            ("hand logits", hand_logits, self.class_mapping.teacher_num_classes),
            ("fused logits", fused_logits, self.class_mapping.teacher_num_classes),
            ("fused features", features, FEATURE_DIM),
        ):
            if value.shape != (1, expected_time, width):
                raise ValueError(
                    f"MSKA {label} has shape {tuple(value.shape)}, expected "
                    f"(1, {expected_time}, {width})"
                )
        return hand_logits[0], fused_logits[0], features[0]

    def extract_keypoints(
        self,
        raw_keypoints: np.ndarray | torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        normalized = normalize_csl_daily_keypoints(raw_keypoints)
        if normalized.shape[2] != 133:
            raise ValueError(f"MSKA requires 133 HRNet keypoints, got {normalized.shape[2]}")
        hand_parts: list[torch.Tensor] = []
        fused_parts: list[torch.Tensor] = []
        feature_parts: list[torch.Tensor] = []
        for chunk in prepare_keypoint_chunks(normalized):
            hand, fused, features = self._infer_chunk(chunk)
            hand_parts.append(remap_logits(hand, self.class_mapping))
            fused_parts.append(remap_logits(fused, self.class_mapping))
            feature_parts.append(features)
        hand_logits = torch.cat(hand_parts, dim=0)
        fused_logits = torch.cat(fused_parts, dim=0)
        features = torch.cat(feature_parts, dim=0)
        expected_time = student_output_length(normalized.shape[1])
        if not (
            hand_logits.shape == (expected_time, self.class_mapping.student_num_classes)
            and fused_logits.shape == hand_logits.shape
            and features.shape == (expected_time, FEATURE_DIM)
        ):
            raise RuntimeError("MSKA concatenated outputs violate the temporal/cache contract")
        output_dtype = np.float16 if self.precision == "fp16" else np.float32
        return (
            hand_logits.float().cpu().numpy().astype(output_dtype),
            fused_logits.float().cpu().numpy().astype(output_dtype),
            features.float().cpu().numpy().astype(output_dtype),
        )
