"""Deterministic full-vocabulary log-probability caches for CSLT models."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Mapping

import torch
import torch.nn.functional as F


CACHE_SCHEMA_VERSION = 1


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_model_state_dict(checkpoint: Mapping) -> Mapping[str, torch.Tensor]:
    """Extract a model state dictionary from a plain or epoch checkpoint."""
    if not isinstance(checkpoint, Mapping):
        raise ValueError("checkpoint does not contain a model state_dict")
    candidate = checkpoint.get("model_state_dict", checkpoint)
    if (
        not isinstance(candidate, Mapping)
        or not candidate
        or not all(isinstance(value, torch.Tensor) for value in candidate.values())
    ):
        raise ValueError("checkpoint does not contain a tensor model state_dict")
    return candidate


def trim_valid_log_probabilities(
    logits: torch.Tensor,
    input_lengths: torch.Tensor,
) -> list[torch.Tensor]:
    """Convert batched logits to valid FP16 CPU log-probability fragments."""
    logits = torch.as_tensor(logits)
    input_lengths = torch.as_tensor(input_lengths)
    if logits.ndim != 3:
        raise ValueError("logits must have shape [batch, time, class]")
    if input_lengths.ndim != 1 or input_lengths.numel() != logits.size(0):
        raise ValueError("input_lengths must contain one value per sample")
    log_probs = F.log_softmax(logits.float(), dim=-1).cpu()
    fragments = []
    for index, raw_length in enumerate(input_lengths.tolist()):
        valid_steps = (int(raw_length) - 1) // 4 + 1
        if not 0 < valid_steps <= logits.size(1):
            raise ValueError("derived valid output length is outside logits")
        fragments.append(log_probs[index, :valid_steps].to(torch.float16))
    return fragments


def save_logit_cache(payload: Mapping, output_path: Path | str) -> None:
    """Atomically save one cache payload."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(dict(payload), temporary_path)
    os.replace(temporary_path, output_path)


def load_logit_cache(path: Path | str) -> dict:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("logit cache must contain a dictionary")
    if payload.get("schema_version") != CACHE_SCHEMA_VERSION:
        raise ValueError("unsupported logit cache schema")
    return payload


def cache_matches_checkpoint(
    cache_path: Path | str,
    checkpoint_path: Path | str,
) -> bool:
    cache_path = Path(cache_path)
    checkpoint_path = Path(checkpoint_path).resolve()
    if not cache_path.is_file() or not checkpoint_path.is_file():
        return False
    try:
        payload = load_logit_cache(cache_path)
    except (OSError, RuntimeError, ValueError):
        return False
    return (
        payload.get("checkpoint_path") == str(checkpoint_path)
        and payload.get("checkpoint_sha256") == sha256_file(checkpoint_path)
    )


def extract_checkpoint_logit_cache(
    *,
    model,
    checkpoint_path: Path | str,
    dataloader,
    device: torch.device,
    label: str,
    skeleton_layout: str = "hand42",
    blank_id: int = 2004,
) -> dict:
    """Load a checkpoint and extract trimmed Dev log-probabilities."""
    from src.student_model.evaluate_cslt import prepare_evaluation_input

    checkpoint_path = Path(checkpoint_path).resolve()
    payload = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    state_dict = extract_model_state_dict(payload)
    model.load_state_dict(state_dict, strict=True)
    del payload
    del state_dict

    model.to(device)
    model.eval()
    references = []
    fragments = []
    with torch.inference_mode():
        for batch in dataloader:
            joints, bones, motion, input_lengths, gloss_ids, gloss_lengths = (
                prepare_evaluation_input(
                    batch,
                    device,
                    skeleton_layout=skeleton_layout,
                )
            )
            outputs = model(joints=joints, bones=bones, motion=motion)
            logits = outputs["ctc_logits"]
            fragments.extend(
                trim_valid_log_probabilities(logits, input_lengths)
            )
            for index, length in enumerate(gloss_lengths.tolist()):
                references.append(
                    [
                        int(value)
                        for value in gloss_ids[index, : int(length)].tolist()
                    ]
                )

    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "label": str(label),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "subset": "dev",
        "precision": "fp32_inference_fp16_storage",
        "blank_id": int(blank_id),
        "num_classes": int(fragments[0].size(1)) if fragments else 0,
        "references": references,
        "log_probs": fragments,
    }


# Separate from the legacy FP16 log-probability format: decoding calibration
# must operate on unmodified FP32 logits to reproduce the retained baseline.
RAW_CACHE_SCHEMA_VERSION = 2


def validate_raw_logit_cache(payload, expected_provenance=None):
    if (not isinstance(payload, dict)
            or payload.get('schema_version') != RAW_CACHE_SCHEMA_VERSION
            or payload.get('kind') != 'raw_ctc_logits'
            or payload.get('precision') != 'fp32'):
        raise ValueError('Expected a version 2 FP32 raw logit cache')
    if not isinstance(payload.get('provenance'), dict):
        raise ValueError('Missing cache provenance')
    if expected_provenance is not None and payload['provenance'] != expected_provenance:
        raise ValueError('Cache provenance does not match requested inputs')
    classes, blank = payload.get('num_classes', 0), payload.get('blank_id', -1)
    if not isinstance(classes, int) or not isinstance(blank, int) or not 0 <= blank < classes:
        raise ValueError('Invalid cache vocabulary or blank ID')
    if not isinstance(payload.get('vocabulary'), dict) or not payload.get('records'):
        raise ValueError('Cache must include vocabulary and nonempty records')
    ids = set()
    for row in payload['records']:
        sid, logits = row.get('sample_id'), row.get('logits')
        if not isinstance(sid, str) or not sid or sid in ids:
            raise ValueError('Cache sample IDs must be nonempty and unique')
        ids.add(sid)
        frames = row.get('input_frames', 0)
        if not isinstance(frames, int) or frames <= 0:
            raise ValueError(f'Invalid input length: {sid}')
        if (not isinstance(logits, torch.Tensor) or logits.dtype != torch.float32
                or logits.device.type != 'cpu' or logits.ndim != 2
                or tuple(logits.shape) != ((frames - 1) // 4 + 1, classes)
                or not torch.isfinite(logits).all()):
            raise ValueError(f'Invalid FP32 logits or output length: {sid}')
        ref = row.get('reference_ids')
        if not isinstance(ref, list) or any(
                not isinstance(t, int) or t < 0 or t >= classes or t == blank for t in ref):
            raise ValueError(f'Invalid reference IDs: {sid}')
    return payload


def save_raw_logit_cache(payload, output_path):
    """Publish a validated cache without replacing an existing artifact."""
    validate_raw_logit_cache(payload)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    # Unique temporary file, then hard-link atomically with no-clobber semantics.
    import tempfile
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_raw_logit_cache(path, expected_provenance=None):
    payload = torch.load(Path(path), map_location='cpu', weights_only=True)
    return validate_raw_logit_cache(payload, expected_provenance)


def extract_raw_logit_cache(*, model, dataloader, device, provenance,
                            expected_sample_ids, blank_id=2004, vocabulary=None,
                            progress=None):
    """Extract raw hand42 logits with stable sample IDs, full classes and no AMP.

    The caller loads the checkpoint and supplies its complete input provenance.
    Input/output lengths use the same stride-4 formula as evaluate_model.
    """
    from src.student_model.evaluate_cslt import prepare_evaluation_input

    expected = list(expected_sample_ids)
    if not expected or len(set(expected)) != len(expected):
        raise ValueError('Expected sample IDs must be nonempty and unique')
    records = []
    modes = [(module, module.training) for module in model.modules()]
    device = torch.device(device)
    try:
        model.eval()
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            for batch in dataloader:
                joints, bones, motion, lengths, gloss, gloss_lengths = prepare_evaluation_input(batch, device)
                logits = model(joints=joints, bones=bones, motion=motion)['ctc_logits'].detach().cpu()
                if logits.dtype != torch.float32 or logits.ndim != 3:
                    raise ValueError('Model must produce FP32 [batch,time,class] logits')
                if len(batch['vids']) != logits.size(0):
                    raise ValueError('Batch sample IDs do not match logits')
                for i, sid in enumerate(batch['vids']):
                    frames = int(lengths[i])
                    records.append(dict(sample_id=sid, input_frames=frames,
                        reference_ids=gloss[i, :int(gloss_lengths[i])].tolist(),
                        logits=logits[i, :(frames - 1) // 4 + 1].clone().contiguous()))
                if progress is not None:
                    progress(len(records), len(expected))
    finally:
        for module, training in modes:
            module.training = training
    if [r['sample_id'] for r in records] != expected:
        raise ValueError('Extracted sample IDs/order differ from expected sample coverage')
    payload = dict(schema_version=RAW_CACHE_SCHEMA_VERSION, kind='raw_ctc_logits',
        precision='fp32', provenance=provenance, blank_id=blank_id,
        num_classes=records[0]['logits'].size(1), vocabulary=dict(vocabulary or {}), records=records)
    return validate_raw_logit_cache(payload)
