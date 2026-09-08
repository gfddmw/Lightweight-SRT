"""Fail-closed utilities for CorrNet teacher-logit caches."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch


MANIFEST_SCHEMA = 2


def sha256_file(path: os.PathLike[str] | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def create_fresh_cache(root: os.PathLike[str] | str) -> dict[str, Path]:
    """Create an immutable cache layout, rejecting any pre-existing root."""
    root = Path(root).resolve()
    if root.exists():
        raise FileExistsError(f"Cache root already exists; refusing reuse: {root}")
    root.mkdir(parents=True, exist_ok=False)
    features = root / "features"
    logits = root / "logits"
    features.mkdir()
    logits.mkdir()
    return {"root": root, "features": features, "logits": logits}


def atomic_save_npy(path: os.PathLike[str] | str, value: np.ndarray) -> None:
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_write_json(path: os.PathLike[str] | str, value: Any) -> None:
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def git_provenance(project_root: os.PathLike[str] | str) -> dict[str, Any]:
    project_root = str(Path(project_root).resolve())

    def run(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=project_root, text=True, stderr=subprocess.STDOUT
        ).strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(run("status", "--porcelain")),
    }


def build_manifest(
    *,
    checkpoint_path: os.PathLike[str] | str,
    code_commit: str,
    code_branch: str,
    preprocessing: dict[str, Any],
    output_branch: str,
    subset: str,
    sample_ids: Sequence[str],
    command: Sequence[str],
    code_dirty: bool = False,
) -> dict[str, Any]:
    checkpoint = Path(checkpoint_path).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Teacher checkpoint not found: {checkpoint}")
    return {
        "schema_version": MANIFEST_SCHEMA,
        "status": "extracting",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": sha256_file(checkpoint),
        },
        "code": {
            "commit": code_commit,
            "branch": code_branch,
            "dirty": bool(code_dirty),
        },
        "preprocessing": preprocessing,
        "output_branch": output_branch,
        "subset": subset,
        "sample_count": len(sample_ids),
        "sample_ids": list(sample_ids),
        "command": list(command),
    }


def manifest_sha256(path: os.PathLike[str] | str) -> str:
    return sha256_file(path)


def validate_cache_for_training(
    cache_root: os.PathLike[str] | str,
    required_sample_ids: Sequence[str],
    *,
    require_features: bool = True,
    require_logits: bool = True,
) -> dict[str, Any]:
    """Require a complete all-split cache and its matching full-dev gate."""
    root = Path(cache_root).resolve()
    manifest_path = root / "manifest.json"
    gate_path = root / "quality_gate.json"
    if not manifest_path.is_file() or not gate_path.is_file():
        raise FileNotFoundError(
            f"Validated teacher cache requires manifest.json and quality_gate.json: {root}"
        )
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    with gate_path.open("r", encoding="utf-8") as stream:
        gate = json.load(stream)
    if manifest.get("status") != "complete" or manifest.get("subset") != "all":
        raise RuntimeError("KD requires a complete cache extracted with --subset all")
    if gate.get("gate_type") != "full-dev-quality" or not gate.get("passed"):
        raise RuntimeError("KD requires a passed full-dev-quality gate")
    if gate.get("manifest_sha256") != manifest_sha256(manifest_path):
        raise RuntimeError("Quality gate does not match the current cache manifest")
    checkpoint = Path(manifest["checkpoint"]["path"])
    if sha256_file(checkpoint) != manifest["checkpoint"]["sha256"]:
        raise RuntimeError("Teacher checkpoint SHA256 does not match cache manifest")
    teacher_metadata = manifest.get("teacher")
    if isinstance(teacher_metadata, dict) and "gloss_dict" in teacher_metadata:
        gloss_metadata = teacher_metadata["gloss_dict"]
        gloss_path = Path(gloss_metadata["path"])
        if not gloss_path.is_file():
            raise FileNotFoundError(
                f"Teacher gloss dictionary recorded by cache is missing: {gloss_path}"
            )
        if sha256_file(gloss_path) != gloss_metadata["sha256"]:
            raise RuntimeError("Teacher gloss dictionary SHA256 does not match cache manifest")
    if isinstance(teacher_metadata, dict) and "gloss_vocab" in teacher_metadata:
        gloss_metadata = teacher_metadata["gloss_vocab"]
        gloss_path = Path(gloss_metadata["path"])
        if not gloss_path.is_file():
            raise FileNotFoundError(
                f"Teacher gloss vocabulary recorded by cache is missing: {gloss_path}"
            )
        if sha256_file(gloss_path) != gloss_metadata["sha256"]:
            raise RuntimeError("Teacher gloss vocabulary SHA256 does not match cache manifest")
    cached_ids = set(manifest.get("sample_ids", []))
    missing_ids = [sample_id for sample_id in required_sample_ids if sample_id not in cached_ids]
    if missing_ids:
        raise RuntimeError(
            f"Teacher cache is missing {len(missing_ids)} required samples; first={missing_ids[0]}"
        )
    features = root / "features"
    logits = root / "logits"
    missing_files = []
    for sample_id in required_sample_ids:
        if require_features and not (features / f"{sample_id}.npy").is_file():
            missing_files.append(sample_id)
            continue
        if require_logits and not (logits / f"{sample_id}.npy").is_file():
            missing_files.append(sample_id)
    if missing_files:
        raise RuntimeError(
            f"Teacher cache files are missing for {len(missing_files)} samples; first={missing_files[0]}"
        )
    return {
        "root": root,
        "features": features,
        "logits": logits,
        "manifest_path": manifest_path,
        "manifest_sha256": manifest_sha256(manifest_path),
        "manifest": manifest,
        "gate": gate,
    }


def strict_load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: os.PathLike[str] | str,
    *,
    map_location: Any = "cpu",
) -> torch.nn.Module:
    checkpoint_path = Path(checkpoint_path).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Teacher checkpoint not found: {checkpoint_path}")
    # This repository's trusted CorrNet checkpoint contains NumPy metadata and
    # predates PyTorch 2.6's weights_only=True default. Integrity is separately
    # pinned by SHA256 in every cache manifest.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=False,
    )
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(state_dict, dict):
        raise TypeError("Checkpoint must contain a state_dict mapping")
    normalized = {
        key.removeprefix("module."): value for key, value in state_dict.items()
    }
    model.load_state_dict(normalized, strict=True)
    return model


def compare_logits(
    online: np.ndarray,
    cached: np.ndarray,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> dict[str, Any]:
    online = np.asarray(online)
    cached = np.asarray(cached)
    same_shape = online.shape == cached.shape
    same_dtype = online.dtype == cached.dtype
    finite = bool(np.isfinite(online).all() and np.isfinite(cached).all())
    if not same_shape:
        return {
            "passed": False,
            "same_shape": False,
            "same_dtype": same_dtype,
            "finite": finite,
            "online_shape": list(online.shape),
            "cached_shape": list(cached.shape),
            "max_abs_diff": float("inf"),
            "max_rel_diff": float("inf"),
        }
    difference = np.abs(online.astype(np.float64) - cached.astype(np.float64))
    denominator = np.maximum(np.abs(online.astype(np.float64)), np.finfo(np.float64).eps)
    max_abs = float(difference.max(initial=0.0))
    max_rel = float((difference / denominator).max(initial=0.0))
    passed = finite and bool(np.allclose(online, cached, atol=atol, rtol=rtol))
    return {
        "passed": passed,
        "same_shape": True,
        "same_dtype": same_dtype,
        "finite": finite,
        "online_shape": list(online.shape),
        "cached_shape": list(cached.shape),
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "atol": atol,
        "rtol": rtol,
    }


def ctc_greedy_decode(logits: np.ndarray, blank: int = 0) -> list[int]:
    path = np.asarray(logits).argmax(axis=-1).tolist()
    result: list[int] = []
    previous = None
    for token in path:
        if token != blank and token != previous:
            result.append(int(token))
        previous = token
    return result


def _log_add(*values: float) -> float:
    finite = [value for value in values if value != -math.inf]
    if not finite:
        return -math.inf
    maximum = max(finite)
    return maximum + math.log(sum(math.exp(value - maximum) for value in finite))


def ctc_prefix_beam_decode(
    logits: np.ndarray,
    *,
    blank: int = 0,
    beam_width: int = 10,
    token_top_k: int | None = 50,
) -> list[int]:
    """Dependency-free CTC prefix beam search in log space."""
    tensor = torch.as_tensor(logits, dtype=torch.float32)
    log_probs = torch.log_softmax(tensor, dim=-1).cpu().numpy()
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -math.inf)}
    for frame in log_probs:
        if token_top_k is None or token_top_k >= frame.shape[0]:
            token_ids = np.arange(frame.shape[0])
        else:
            token_ids = np.argpartition(frame, -token_top_k)[-token_top_k:]
            if blank not in token_ids:
                token_ids = np.append(token_ids, blank)
        next_beams: dict[tuple[int, ...], list[float]] = defaultdict(
            lambda: [-math.inf, -math.inf]
        )
        for prefix, (prob_blank, prob_non_blank) in beams.items():
            for token_value in token_ids:
                token = int(token_value)
                probability = float(frame[token])
                if token == blank:
                    next_beams[prefix][0] = _log_add(
                        next_beams[prefix][0], prob_blank + probability, prob_non_blank + probability
                    )
                    continue
                end = prefix[-1] if prefix else None
                extended = prefix + (token,)
                if token == end:
                    next_beams[prefix][1] = _log_add(
                        next_beams[prefix][1], prob_non_blank + probability
                    )
                    next_beams[extended][1] = _log_add(
                        next_beams[extended][1], prob_blank + probability
                    )
                else:
                    next_beams[extended][1] = _log_add(
                        next_beams[extended][1],
                        prob_blank + probability,
                        prob_non_blank + probability,
                    )
        ranked = sorted(
            next_beams.items(),
            key=lambda item: _log_add(item[1][0], item[1][1]),
            reverse=True,
        )[:beam_width]
        beams = {prefix: (scores[0], scores[1]) for prefix, scores in ranked}
    return list(max(beams, key=lambda prefix: _log_add(*beams[prefix])))


def edit_distance(reference: Sequence[Any], hypothesis: Sequence[Any]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for ref_index, ref_token in enumerate(reference, start=1):
        current = [ref_index]
        for hyp_index, hyp_token in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[hyp_index] + 1,
                    previous[hyp_index - 1] + (ref_token != hyp_token),
                )
            )
        previous = current
    return previous[-1]


def corpus_wer(references: Iterable[Sequence[Any]], hypotheses: Iterable[Sequence[Any]]) -> float:
    errors = 0
    words = 0
    for reference, hypothesis in zip(references, hypotheses):
        errors += edit_distance(reference, hypothesis)
        words += len(reference)
    if words == 0:
        raise ValueError("Cannot compute WER with zero reference tokens")
    return 100.0 * errors / words
