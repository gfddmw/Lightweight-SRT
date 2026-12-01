"""Export the best CSL-Daily holistic77 model for PyTorch Lite on Android.

The exported module accepts only MediaPipe holistic joints in
``[N, 3, T, 77, 1]`` order. Bone and motion streams are derived inside the
TorchScript graph so the Android preprocessing contract stays small and exact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

# The project-local embedded Python 3.10 exporter needs its own DLL directory
# available before importing the CPU-only PyTorch 1.13 wheel on Windows.
if os.name == "nt" and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(str(Path(sys.executable).resolve().parent))

import torch
from torch import nn
from torch.jit.mobile import _get_model_bytecode_version
from torch.utils.mobile_optimizer import optimize_for_mobile


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.deploy.csl_daily_contract import (  # noqa: E402
    CONTRACT,
    export_android_vocabulary,
)
from src.common.skeleton_layouts import HOLISTIC77_PARENT  # noqa: E402
from src.student_model.architecture.cslt_model import CSLTModel  # noqa: E402
from src.student_model.architecture.four_part_stgcn import (  # noqa: E402
    FourPartMultiStreamSTGCN,
    FourPartStreamSTGCN,
)
from src.student_model.architecture.holistic_early_fusion import (  # noqa: E402
    HolisticEarlyFusionEncoder,
)


DEFAULT_CHECKPOINT = CONTRACT.checkpoint_path
DEFAULT_OUTPUT = CONTRACT.output_path


def android_lite_exporter_compatibility_error(torch_version: str) -> str | None:
    """Return an actionable error when the exporter cannot target Android Lite."""
    if torch_version.startswith(CONTRACT.android_lite_runtime_version + "+") or (
        torch_version == CONTRACT.android_lite_runtime_version
    ):
        return None
    return (
        "Android uses pytorch_android_lite "
        f"{CONTRACT.android_lite_runtime_version}, but this exporter uses "
        f"PyTorch {torch_version}. Re-export with PyTorch "
        f"{CONTRACT.android_lite_runtime_version}.x so the Lite bytecode and "
        "runtime are compatible."
    )


def derive_holistic_bones(joints: torch.Tensor) -> torch.Tensor:
    """Derive the training-time 77-node bone stream."""
    bone_nodes = []
    for target, parent in enumerate(HOLISTIC77_PARENT.tolist()):
        target_node = joints[:, :, :, target : target + 1, :]
        if parent < 0:
            bone_nodes.append(torch.zeros_like(target_node))
        else:
            bone_nodes.append(
                target_node - joints[:, :, :, parent : parent + 1, :]
            )
    return torch.cat(bone_nodes, dim=3)


def derive_motion(joints: torch.Tensor) -> torch.Tensor:
    """Derive first-order motion with a zero first frame, as in training."""
    temporal_delta = joints[:, :, 1:, :, :] - joints[:, :, :-1, :, :]
    return torch.cat(
        (torch.zeros_like(joints[:, :, :1, :, :]), temporal_delta),
        dim=2,
    )


class CslDailyAndroidWrapper(nn.Module):
    """Expose a joint-only variable-length interface and CTC logits output."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, joints: torch.Tensor) -> torch.Tensor:
        if (
            joints.ndim != 5
            or joints.shape[1] != 3
            or joints.shape[3] != CONTRACT.point_count
            or joints.shape[4] != 1
        ):
            raise ValueError(
                f"Expected joints [N,3,T,77,1], got {tuple(joints.shape)}"
            )
        bones = derive_holistic_bones(joints)
        motion = derive_motion(joints)
        output = self.model(joints, bones, motion)
        if isinstance(output, dict):
            return output["ctc_logits"]
        return output


def _detect_sequence_head_config(state: dict) -> dict:
    if any(k.startswith("holistic_context_head.gate_proj.") for k in state):
        holistic_ctx = "geom_asym_gated"
    elif any(k.startswith("holistic_context_head.") for k in state):
        holistic_ctx = "geom_asym"
    else:
        holistic_ctx = "none"
    encoder_arch = "holistic_early_fusion" if any(k.startswith("encoder.hand_stem.") for k in state) else "stgcn"
    has_conformer_v2 = any(
        key.startswith("sequence_head.blocks.")
        and ("rel_pos_emb" in key or "conv_dw_long" in key)
        for key in state
    )
    if has_conformer_v2 or any(key.startswith("sequence_head.blocks.") for key in state):
        w0 = state.get("sequence_head.blocks.0.qkv.weight")
        hidden = int(w0.shape[1] // 2) if w0 is not None else 256
        layers = 0
        while f"sequence_head.blocks.{layers}.qkv.weight" in state:
            layers += 1
        return {
            "sequence_head": "conformer_v2" if has_conformer_v2 else "transformer",
            "seq_hidden": hidden,
            "seq_layers": max(layers, 1),
            "holistic_context_head": holistic_ctx,
            "encoder_arch": encoder_arch,
        }
    if any(key.startswith("sequence_head.lstm.") for key in state):
        w0 = state.get("sequence_head.lstm.weight_ih_l0")
        hidden = int(w0.shape[0] // 4) if w0 is not None else 256
        layers = 0
        while f"sequence_head.lstm.weight_ih_l{layers}" in state:
            layers += 1
        return {
            "sequence_head": "bilstm",
            "seq_hidden": hidden,
            "seq_layers": max(layers, 1),
            "holistic_context_head": holistic_ctx,
            "encoder_arch": encoder_arch,
        }
    return {
        "sequence_head": "none",
        "seq_hidden": 256,
        "seq_layers": 2,
        "holistic_context_head": holistic_ctx,
        "encoder_arch": encoder_arch,
    }


def _build_model(
    sequence_head: str = "none",
    seq_hidden: int = 256,
    seq_layers: int = 2,
    seq_dropout: float = 0.2,
    holistic_context_head: str = "none",
    encoder_arch: str = "stgcn",
) -> CSLTModel:
    if encoder_arch == "holistic_early_fusion":
        encoder = HolisticEarlyFusionEncoder(
            in_channels=3,
            out_channels=768,
            dropout=0.0,
            drop_path=0.0,
        )
    else:
        encoder = FourPartMultiStreamSTGCN(
            num_class=10,
            in_channels=3,
            edge_importance_weighting=True,
        )
    model = CSLTModel(
        encoder=encoder,
        in_channels=768,
        out_channels=1024,
        num_classes=CONTRACT.class_count,
        temporal_adapter_type="legacy",
        sequence_head=sequence_head,
        seq_hidden=seq_hidden,
        seq_layers=seq_layers,
        seq_dropout=seq_dropout,
        holistic_context_head=holistic_context_head,
    )
    matched = 0
    for module in model.modules():
        if isinstance(module, FourPartStreamSTGCN):
            module.residual_scale = CONTRACT.residual_scale
            if holistic_context_head != "none":
                module.body_scale = 0.0
                module.face_scale = 0.0
            matched += 1
    if encoder_arch != "holistic_early_fusion" and matched != 3:
        raise RuntimeError(f"Expected 3 holistic streams, found {matched}")
    return model


def _load_weights(model: nn.Module, checkpoint: Path) -> None:
    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception:  # PyTorch 1.13 lacks weights_only or rejects metadata payloads
        state = torch.load(checkpoint, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint payload: {type(state)!r}")
    normalized = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(normalized, strict=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lite_bytecode_version(path: Path) -> int:
    with Path(path).open("rb") as handle:
        return _get_model_bytecode_version(handle)


def export(checkpoint: Path = DEFAULT_CHECKPOINT, output: Path = DEFAULT_OUTPUT) -> dict:
    compatibility_error = android_lite_exporter_compatibility_error(torch.__version__)
    if compatibility_error:
        raise RuntimeError(compatibility_error)
    checkpoint = checkpoint.resolve()
    output = output.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    checkpoint_hash = _sha256(checkpoint)
    if checkpoint == DEFAULT_CHECKPOINT.resolve() and checkpoint_hash != CONTRACT.checkpoint_sha256:
        raise RuntimeError(
            "Selected checkpoint hash does not match the pinned residual020 contract"
        )

    torch.manual_seed(42)
    try:
        raw_payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception:
        raw_payload = torch.load(checkpoint, map_location="cpu")
    raw_state = (
        raw_payload.get("model_state_dict")
        or raw_payload.get("state_dict")
        or raw_payload
        if isinstance(raw_payload, dict)
        else {}
    )
    raw_state = {k.removeprefix("module."): v for k, v in raw_state.items()} if isinstance(raw_state, dict) else {}
    seq_cfg = _detect_sequence_head_config(raw_state)
    model = _build_model(**seq_cfg)
    _load_weights(model, checkpoint)
    wrapper = CslDailyAndroidWrapper(model).eval()
    example = torch.zeros(1, 3, 96, CONTRACT.point_count, 1)

    with torch.inference_mode():
        eager_output = wrapper(example)
        traced = torch.jit.trace(wrapper, example, strict=False)
        traced = torch.jit.freeze(traced.eval())
        optimized = optimize_for_mobile(traced)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_suffix(".tmp.ptl")
    optimized._save_for_lite_interpreter(str(temporary_output))

    loaded = torch.jit.load(str(temporary_output), map_location="cpu").eval()
    with torch.inference_mode():
        lite_output = loaded(example)
        variable_output = loaded(
            torch.zeros(1, 3, 64, CONTRACT.point_count, 1)
        )
    if lite_output.ndim != 3 or lite_output.shape[-1] != CONTRACT.class_count:
        raise RuntimeError(
            f"Unexpected mobile output shape: {tuple(lite_output.shape)}"
        )
    if variable_output.ndim != 3 or variable_output.shape[-1] != CONTRACT.class_count:
        raise RuntimeError("Exported model did not retain variable-length input support")
    torch.testing.assert_close(lite_output, eager_output, rtol=1e-3, atol=1e-3)

    os.replace(temporary_output, output)
    vocabulary_output = export_android_vocabulary()
    manifest = {
        "schema_version": 2,
        "dataset": "CSL-Daily",
        "pipeline": CONTRACT.pipeline,
        "architecture": seq_cfg,
        "total_parameters": int(sum(p.numel() for p in model.parameters())),
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_sha256": checkpoint_hash,
        "input_shape": [1, 3, "T", CONTRACT.point_count, 1],
        "example_input_frames": 96,
        "output_shape": [1, "T'", CONTRACT.class_count],
        "derived_streams": ["bones", "motion"],
        "residual_scale": CONTRACT.residual_scale,
        "decoder": {
            "type": "ctc_prefix_beam",
            "blank_id": CONTRACT.blank_id,
            "token_min_id": CONTRACT.token_min_id,
            "token_max_id": CONTRACT.token_max_id,
            "temperature": CONTRACT.temperature,
            "blank_bias": CONTRACT.blank_bias,
            "beam_width": CONTRACT.beam_width,
            "token_top_k": CONTRACT.token_top_k,
        },
        "validated_dev_metrics": {
            "wer": CONTRACT.dev_wer,
            "bleu_4": CONTRACT.dev_bleu_4,
            "rouge_l": CONTRACT.dev_rouge_l,
        },
        "validated_test_metrics": {
            "wer": CONTRACT.test_wer,
            "bleu_4": CONTRACT.test_bleu_4,
            "rouge_l": CONTRACT.test_rouge_l,
        },
        "vocabulary": str(vocabulary_output.resolve()),
        "torch_version": torch.__version__,
        "android_lite_runtime_version": CONTRACT.android_lite_runtime_version,
        "lite_bytecode_version": lite_bytecode_version(output),
        "output": str(output),
        "output_size_bytes": output.stat().st_size,
        "output_sha256": _sha256(output),
    }
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(export(args.checkpoint, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
