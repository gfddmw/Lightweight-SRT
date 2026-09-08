"""Single source of truth for CorrNet cache extraction and online validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src.common.teacher_cache import strict_load_checkpoint


PREPROCESSING = {
    "decoder": "opencv.VideoCapture",
    "color": "BGR_to_RGB",
    "resize": [224, 224],
    "resize_interpolation": "cv2.INTER_LINEAR",
    "normalization": "float32(x) / 127.5 - 1.0",
    "layout": "T,C,H,W",
}
OUTPUT_BRANCH = "sequence_logits"


def load_annotations(path: str | Path) -> dict[str, dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def select_sample_ids(
    annotations: dict[str, dict[str, Any]], subset: str, limit: int | None = None
) -> list[str]:
    ids = sorted(
        sample_id
        for sample_id, metadata in annotations.items()
        if subset == "all" or metadata.get("split") == subset
    )
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        ids = ids[:limit]
    if not ids:
        raise ValueError(f"No samples selected for subset={subset!r}")
    return ids


def read_video(video_path: str | Path) -> tuple[torch.Tensor, int]:
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    try:
        while capture.isOpened():
            success, frame = capture.read()
            if not success:
                break
            if frame.shape[:2] != (224, 224):
                frame = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if not frames:
        raise RuntimeError(f"Video contains no readable frames: {video_path}")
    array = np.stack(frames, axis=0)
    tensor = torch.from_numpy(array).to(torch.float32).permute(0, 3, 1, 2)
    tensor = tensor / 127.5 - 1.0
    return tensor, len(frames)


def import_corrnet_model(project_root: str | Path):
    corrnet_root = Path(project_root).resolve() / "src" / "teacher_model" / "CorrNet"
    if not corrnet_root.is_dir():
        raise FileNotFoundError(f"CorrNet source tree not found: {corrnet_root}")
    if str(corrnet_root) not in sys.path:
        sys.path.insert(0, str(corrnet_root))
    from slr_network import SLRModel

    return SLRModel


def build_corrnet(project_root: str | Path) -> torch.nn.Module:
    model_class = import_corrnet_model(project_root)
    fake_gloss_dict = {str(index): [index] for index in range(2001)}
    return model_class(
        num_classes=2001,
        c2d_type="resnet18",
        conv_type=2,
        use_bn=True,
        share_classifier=True,
        weight_norm=True,
        gloss_dict=fake_gloss_dict,
    )


class CorrNetRunner:
    def __init__(
        self,
        *,
        project_root: str | Path,
        checkpoint_path: str | Path,
        device: str = "cuda",
    ) -> None:
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; pass --device cpu explicitly")
        self.device = torch.device(device)
        self.model = build_corrnet(project_root)
        strict_load_checkpoint(self.model, checkpoint_path, map_location=self.device)
        self.model.to(self.device).eval()
        self._features: dict[str, torch.Tensor] = {}

        def capture_features(_module, _inputs, output):
            if not isinstance(output, dict) or "predictions" not in output:
                raise RuntimeError("CorrNet temporal_model did not expose predictions")
            self._features["value"] = output["predictions"]

        self._hook = self.model.temporal_model.register_forward_hook(capture_features)

    def infer_video(self, video_path: str | Path) -> dict[str, Any]:
        video, frame_count = read_video(video_path)
        video = video.unsqueeze(0).to(self.device)
        lengths = torch.tensor([frame_count], dtype=torch.long, device=self.device)
        self._features.clear()
        with torch.inference_mode():
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.device.type == "cuda",
            ):
                output = self.model(video, lengths)
        if "value" not in self._features:
            raise RuntimeError("CorrNet feature hook did not run")
        logits = output[OUTPUT_BRANCH]
        features = self._features["value"]
        if logits.ndim != 3 or features.ndim != 3 or logits.shape[1] != 1 or features.shape[1] != 1:
            raise RuntimeError(
                f"Unexpected CorrNet output shapes: logits={tuple(logits.shape)}, "
                f"features={tuple(features.shape)}"
            )
        logits_array = logits.squeeze(1).detach().cpu().float().numpy()
        feature_array = features.squeeze(1).detach().cpu().float().numpy()
        if logits_array.shape[0] != feature_array.shape[0]:
            raise RuntimeError("Teacher feature/logit time dimensions differ")
        if logits_array.shape[1] != 2001 or feature_array.shape[1] != 1024:
            raise RuntimeError(
                f"Unexpected CorrNet class/feature dimensions: {logits_array.shape}, {feature_array.shape}"
            )
        if not np.isfinite(logits_array).all() or not np.isfinite(feature_array).all():
            raise FloatingPointError("CorrNet produced NaN or infinite cache values")
        return {
            "features": feature_array,
            "logits": logits_array,
            "frame_count": frame_count,
        }
