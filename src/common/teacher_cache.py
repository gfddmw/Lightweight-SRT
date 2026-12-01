"""Fail-closed utilities for teacher-logit caches."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch


MANIFEST_SCHEMA = 2
MSKA_CSL_DAILY_SPLIT_COUNTS = {"train": 18401, "dev": 1077, "test": 1176}


def validate_mska_global_index(global_index: Any) -> dict[str, int]:
    """Require the canonical CSL-Daily split cardinalities used by this project."""
    if not isinstance(global_index, dict):
        raise TypeError("CSL-Daily global index must be an object keyed by sample id")
    counts = {name: 0 for name in MSKA_CSL_DAILY_SPLIT_COUNTS}
    for sample_id, metadata in global_index.items():
        if not isinstance(metadata, dict):
            raise TypeError(f"global index metadata must be an object: {sample_id}")
        subset = metadata.get("subset")
        if subset not in counts:
            raise ValueError(f"global index has unsupported subset {subset!r}: {sample_id}")
        counts[subset] += 1
    if counts != MSKA_CSL_DAILY_SPLIT_COUNTS:
        raise RuntimeError(
            "CSL-Daily global index split counts do not match the canonical dataset: "
            f"{counts} != {MSKA_CSL_DAILY_SPLIT_COUNTS}"
        )
    return counts


def validate_mska_dataset_manifest(manifest: Mapping[str, Any]) -> tuple[dict[str, Any], Path]:
    """Verify the recorded canonical index and student-skeleton source."""
    dataset = manifest.get("dataset")
    if not isinstance(dataset, dict) or dataset.get("name") != "CSL-Daily":
        raise RuntimeError("MSKA cache must record the canonical CSL-Daily dataset")
    index_metadata = dataset.get("global_index")
    if not isinstance(index_metadata, dict):
        raise RuntimeError("MSKA cache has no global-index provenance")
    index_path = Path(str(index_metadata.get("path", "")))
    if not index_path.is_file():
        raise FileNotFoundError(f"MSKA global index recorded by cache is missing: {index_path}")
    if sha256_file(index_path) != index_metadata.get("sha256"):
        raise RuntimeError("MSKA global index SHA256 does not match cache manifest")
    with index_path.open("r", encoding="utf-8") as stream:
        global_index = json.load(stream)
    counts = validate_mska_global_index(global_index)
    if dataset.get("split_counts") != counts or dataset.get("total_count") != sum(counts.values()):
        raise RuntimeError("MSKA dataset counts do not match the recorded global index")
    skeleton_root = Path(str(dataset.get("student_skeleton_root", "")))
    if not skeleton_root.is_dir():
        raise FileNotFoundError(
            f"MSKA student skeleton root recorded by cache is missing: {skeleton_root}"
        )
    return global_index, skeleton_root


def validate_mska_tensor_file(
    path: os.PathLike[str] | str,
    metadata: Mapping[str, Any],
    *,
    expected_shape: Sequence[int],
    label: str,
) -> np.ndarray:
    """Verify an immutable cached tensor against its manifest record."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing MSKA {label}: {path}")
    if not isinstance(metadata, Mapping):
        raise RuntimeError(f"MSKA manifest has no tensor record for {label}")
    if sha256_file(path) != metadata.get("sha256"):
        raise RuntimeError(f"MSKA {label} tensor SHA256 does not match cache manifest")
    value = np.load(path, mmap_mode="r", allow_pickle=False)
    recorded_shape = metadata.get("shape")
    if list(value.shape) != list(expected_shape) or recorded_shape != list(expected_shape):
        raise RuntimeError(
            f"MSKA {label} shape mismatch: actual={list(value.shape)} "
            f"recorded={recorded_shape} expected={list(expected_shape)}"
        )
    if str(value.dtype) != metadata.get("dtype"):
        raise RuntimeError(f"MSKA {label} dtype does not match cache manifest")
    if not np.isfinite(value).all():
        raise RuntimeError(f"MSKA {label} contains NaN or infinity")
    return value


def is_supported_mska_preprocessing(preprocessing: Any) -> bool:
    """Return whether a cache records the supported exact-time MSKA contract."""
    return isinstance(preprocessing, dict) and (
        preprocessing.get("input") in {
            "official-mska-csl-daily-hrnet-keypoints",
            "mp4-derived-coco-wholebody-hrnet-w48",
        }
        and preprocessing.get("keypoint_layout") == ["T", 133, 3]
        and preprocessing.get("image_size") == [512, 512]
        and preprocessing.get("normalization")
        == "x/512; (512-y)/512; xy=(xy-0.5)/0.5; confidence unchanged"
        and preprocessing.get("temporal_stride") == 4
        and preprocessing.get("max_chunk_frames") == 400
        and preprocessing.get("chunking")
        == "contiguous <=400-frame chunks; last-frame replication per chunk"
        and preprocessing.get("temporal_alignment") == "exact-ceil(T/4)"
    )


def is_supported_slowfastsign_preprocessing(preprocessing: Any) -> bool:
    """Return whether a cache records a reproducible supported input contract."""
    if not isinstance(preprocessing, dict):
        return False
    if (
        preprocessing.get("frame_size") != [256, 256]
        or preprocessing.get("top_crop_rows") != 40
        or preprocessing.get("post_crop_resize") != [256, 256]
        or preprocessing.get("center_crop") != [224, 224]
        or preprocessing.get("normalization") != "(x/255-0.45)/0.225"
    ):
        return False
    input_source = preprocessing.get("input")
    if input_source == "official-csl-daily-frames-256x256":
        return True
    if input_source != "mp4-derived-csl-daily-video":
        return False
    return (
        preprocessing.get("decoder") == "OpenCV VideoCapture BGR->RGB"
        and preprocessing.get("decoded_frame_resize") == [256, 256]
        and preprocessing.get("decoded_frame_resize_interpolation") == "INTER_LANCZOS4"
        and preprocessing.get("video_extension") == ".mp4"
    )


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
    teacher_metadata = manifest.get("teacher")
    is_omni = (
        isinstance(teacher_metadata, dict)
        and teacher_metadata.get("family") == "omni-ensemble-kd"
    )
    if is_omni:
        if manifest.get("status") != "complete" or manifest.get("subset") not in {
            "train_dev",
            "all",
        }:
            raise RuntimeError(
                "Omni-Teacher KD requires a complete cache with subset train_dev or all"
            )
    else:
        if manifest.get("status") != "complete" or manifest.get("subset") != "all":
            raise RuntimeError("KD requires a complete cache extracted with --subset all")
    if gate.get("gate_type") != "full-dev-quality" or not gate.get("passed"):
        raise RuntimeError("KD requires a passed full-dev-quality gate")
    if gate.get("manifest_sha256") != manifest_sha256(manifest_path):
        raise RuntimeError("Quality gate does not match the current cache manifest")
    if is_omni:
        if gate.get("training_eligible") is not True:
            raise RuntimeError("Omni-Teacher KD requires a training-eligible quality gate")
        checks = gate.get("checks", {})
        metrics = gate.get("metrics", {})
        if not (
            isinstance(checks, dict)
            and checks.get("exact_time_alignment") is True
            and isinstance(metrics, dict)
            and metrics.get("time_alignment_mismatches") == 0
        ):
            raise RuntimeError(
                "Omni-Teacher KD requires exact temporal alignment with the student"
            )
        if checks.get("test_split_excluded") is not True:
            raise RuntimeError(
                "Omni-Teacher KD requires explicit test_split_excluded quality gate verification"
            )
        upstream_sources = teacher_metadata.get("upstream_sources")
        if isinstance(upstream_sources, dict):
            upstream_entries = [
                {"name": name, **entry} if isinstance(entry, dict) else entry
                for name, entry in upstream_sources.items()
            ]
        elif isinstance(upstream_sources, list):
            upstream_entries = upstream_sources
        else:
            upstream_entries = []
        if not upstream_entries:
            raise RuntimeError(
                "Omni-Teacher cache manifest has no upstream_sources provenance"
            )
        for source in upstream_entries:
            if not isinstance(source, dict):
                raise RuntimeError("Omni-Teacher upstream source entry must be an object")
            source_path = Path(str(source.get("path", "")))
            if not source_path.is_file():
                raise FileNotFoundError(
                    f"Omni-Teacher upstream source recorded by cache is missing: {source_path}"
                )
            if sha256_file(source_path) != source.get("sha256"):
                raise RuntimeError(
                    "Omni-Teacher upstream source SHA256 does not match cache manifest: "
                    f"{source.get('name', source_path)}"
                )
        manifest_ids = manifest.get("sample_ids", [])
        if not isinstance(manifest_ids, list) or len(manifest_ids) != len(set(manifest_ids)):
            raise RuntimeError("Omni-Teacher manifest sample_ids must be a list of unique IDs")
        dataset_meta = manifest.get("dataset")
        if isinstance(dataset_meta, dict) and isinstance(dataset_meta.get("global_index"), dict):
            index_meta = dataset_meta["global_index"]
            index_path = Path(str(index_meta.get("path", "")))
            if not index_path.is_file():
                raise FileNotFoundError(
                    f"Omni-Teacher global index recorded by cache is missing: {index_path}"
                )
            if sha256_file(index_path) != index_meta.get("sha256"):
                raise RuntimeError(
                    "Omni-Teacher global index SHA256 does not match cache manifest"
                )
            with index_path.open("r", encoding="utf-8") as stream:
                omni_index = json.load(stream)
            leaked_in_manifest = [
                sid
                for sid in manifest_ids
                if isinstance(omni_index.get(sid), dict)
                and omni_index[sid].get("subset") == "test"
            ]
            if leaked_in_manifest:
                raise RuntimeError(
                    "Omni-Teacher cache manifest contains forbidden test split sample IDs: "
                    f"count={len(leaked_in_manifest)}, first={leaked_in_manifest[0]}"
                )
            leaked_in_required = [
                sid
                for sid in required_sample_ids
                if isinstance(omni_index.get(sid), dict)
                and omni_index[sid].get("subset") == "test"
            ]
            if leaked_in_required:
                raise RuntimeError(
                    "Refusing to validate Omni-Teacher cache for test split sample IDs: "
                    f"count={len(leaked_in_required)}, first={leaked_in_required[0]}"
                )
    else:
        checkpoint = Path(manifest["checkpoint"]["path"])
        if sha256_file(checkpoint) != manifest["checkpoint"]["sha256"]:
            raise RuntimeError("Teacher checkpoint SHA256 does not match cache manifest")
    mska_context: tuple[dict[str, Any], Path] | None = None
    if isinstance(teacher_metadata, dict) and teacher_metadata.get("family") == "slowfastsign":
        preprocessing = manifest.get("preprocessing", {})
        if not is_supported_slowfastsign_preprocessing(preprocessing):
            raise RuntimeError(
                "SlowFastSign KD requires the official CSL-Daily preprocessing contract "
                "for frames or a fully recorded MP4-derived input"
            )
        if not gate.get("training_eligible"):
            raise RuntimeError("SlowFastSign KD requires an all-split training-eligible gate")
    if isinstance(teacher_metadata, dict) and teacher_metadata.get("family") == "mska-slr":
        if not is_supported_mska_preprocessing(manifest.get("preprocessing")):
            raise RuntimeError("MSKA KD requires the supported official keypoint preprocessing")
        if manifest.get("output_branch") not in {
            "hand-left-right-posterior-mean",
            "official-fused-head-logits",
        }:
            raise RuntimeError("MSKA KD cache has an unsupported output branch")
        checks = gate.get("checks", {})
        metrics = gate.get("metrics", {})
        exact_time = (
            isinstance(checks, dict)
            and checks.get("exact_time_alignment") is True
            and isinstance(metrics, dict)
            and metrics.get("exact_time_alignment") is True
            and metrics.get("time_alignment_mismatches") == 0
        )
        if not exact_time:
            raise RuntimeError("MSKA KD requires exact temporal alignment with the student")
        if not gate.get("training_eligible"):
            raise RuntimeError("MSKA KD requires an all-split training-eligible gate")
        mska_context = validate_mska_dataset_manifest(manifest)
        canonical_index, _ = mska_context
        manifest_ids = manifest.get("sample_ids", [])
        if (
            not isinstance(manifest_ids, list)
            or len(manifest_ids) != len(set(manifest_ids))
            or set(manifest_ids) != set(canonical_index)
        ):
            raise RuntimeError("MSKA all-split manifest does not exactly cover CSL-Daily")

        config_metadata = teacher_metadata.get("config")
        if not isinstance(config_metadata, dict):
            raise RuntimeError("MSKA cache manifest has no config provenance")
        config_path = Path(str(config_metadata.get("path", "")))
        if not config_path.is_file():
            raise FileNotFoundError(f"MSKA config recorded by cache is missing: {config_path}")
        if sha256_file(config_path) != config_metadata.get("sha256"):
            raise RuntimeError("MSKA config SHA256 does not match cache manifest")
        annotation_metadata = teacher_metadata.get("annotations")
        if not isinstance(annotation_metadata, list) or not annotation_metadata:
            raise RuntimeError("MSKA cache manifest has no annotation provenance")
        for annotation in annotation_metadata:
            if not isinstance(annotation, dict):
                raise RuntimeError("MSKA annotation provenance is invalid")
            annotation_path = Path(str(annotation.get("path", "")))
            if not annotation_path.is_file():
                raise FileNotFoundError(
                    f"MSKA annotation recorded by cache is missing: {annotation_path}"
                )
            if sha256_file(annotation_path) != annotation.get("sha256"):
                raise RuntimeError("MSKA annotation SHA256 does not match cache manifest")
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
    if mska_context is not None:
        _, skeleton_root = mska_context
        temporal_records = manifest.get("temporal_lengths")
        tensor_records = manifest.get("tensor_records")
        if not isinstance(temporal_records, dict) or not isinstance(tensor_records, dict):
            raise RuntimeError("MSKA cache has no immutable temporal/tensor records")
        for sample_id in required_sample_ids:
            skeleton_path = skeleton_root / f"{sample_id}.npy"
            if not skeleton_path.is_file():
                raise FileNotFoundError(f"MSKA student skeleton is missing: {skeleton_path}")
            skeleton = np.load(skeleton_path, mmap_mode="r", allow_pickle=False)
            if skeleton.ndim != 3 or skeleton.shape[0] <= 0:
                raise RuntimeError(f"MSKA student skeleton shape is invalid: {skeleton_path}")
            raw_frames = int(skeleton.shape[0])
            expected_time = (raw_frames - 1) // 4 + 1
            temporal = temporal_records.get(sample_id)
            if not isinstance(temporal, dict) or (
                temporal.get("raw_frames") != raw_frames
                or temporal.get("student_output_steps") != expected_time
                or temporal.get("teacher_output_steps") != expected_time
            ):
                raise RuntimeError(
                    f"MSKA exact temporal record does not match student input: {sample_id}"
                )
            records = tensor_records.get(sample_id)
            if not isinstance(records, dict):
                raise RuntimeError(f"MSKA tensor records are missing: {sample_id}")
            if require_features:
                validate_mska_tensor_file(
                    features / f"{sample_id}.npy",
                    records.get("features", {}),
                    expected_shape=(expected_time, 512),
                    label=f"features/{sample_id}.npy",
                )
            if require_logits:
                validate_mska_tensor_file(
                    logits / f"{sample_id}.npy",
                    records.get("logits", {}),
                    expected_shape=(expected_time, 2005),
                    label=f"logits/{sample_id}.npy",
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
    # Legacy trusted checkpoints may contain NumPy metadata and predate
    # PyTorch 2.6's weights_only=True default. Cache manifests pin integrity.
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
