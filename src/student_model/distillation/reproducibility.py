"""Reproducibility and provenance helpers for WLASL training."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import numpy as np
import torch


_FEEDER_INPUT_KEYS = (
    "split_json",
    "index_path",
    "data_dir",
    "bones_dir",
    "motion_dir",
    "teacher_logits_dir",
    "teacher_feature_dir",
)


def seed_everything(
    seed: int,
    deterministic: bool = True,
    warn_only: bool = False,
) -> Dict[str, Any]:
    """Seed every RNG used by the WLASL pipeline and configure CUDA."""
    seed = int(seed)
    launch_python_hash_seed = os.environ.get("PYTHONHASHSEED")

    # This must be set before CUDA creates a cuBLAS handle. Launcher scripts
    # should also set PYTHONHASHSEED before starting Python.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = bool(deterministic)
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = not deterministic
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = not deterministic
    torch.use_deterministic_algorithms(
        bool(deterministic),
        warn_only=bool(warn_only),
    )

    return {
        "seed": seed,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": bool(warn_only),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "python_hash_seed": os.environ["PYTHONHASHSEED"],
        "python_hash_seed_set_at_launch": launch_python_hash_seed == str(seed),
    }


def seed_worker(worker_id: int) -> None:
    """Seed NumPy/Python inside a DataLoader worker from PyTorch's seed."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """Return an explicitly seeded CPU generator for a DataLoader."""
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Calculate a file SHA-256 without loading the full file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _directory_files(path: Path) -> Iterable[Path]:
    return sorted(
        (item for item in path.rglob("*") if item.is_file()),
        key=lambda item: item.relative_to(path).as_posix(),
    )


def hash_path(path: Path, mode: str = "full") -> Dict[str, Any]:
    """Hash one file or an entire directory in deterministic path order."""
    path = Path(path).resolve()
    if mode not in {"none", "metadata", "full"}:
        raise ValueError(f"Unsupported input hash mode: {mode}")
    if not path.exists():
        return {
            "path": str(path),
            "exists": False,
            "kind": "missing",
            "mode": mode,
        }

    if mode == "none":
        return {
            "path": str(path),
            "exists": True,
            "kind": "directory" if path.is_dir() else "file",
            "mode": mode,
        }

    if path.is_file():
        stat = path.stat()
        record = {
            "path": str(path),
            "exists": True,
            "kind": "file",
            "mode": mode,
            "size": stat.st_size,
        }
        if mode == "metadata":
            record["mtime_ns"] = stat.st_mtime_ns
        elif mode == "full":
            record["sha256"] = sha256_file(path)
        return record

    entries = []
    aggregate = hashlib.sha256()
    total_size = 0
    for file_path in _directory_files(path):
        relative_path = file_path.relative_to(path).as_posix()
        stat = file_path.stat()
        entry = {
            "relative_path": relative_path,
            "size": stat.st_size,
        }
        if mode == "metadata":
            entry["mtime_ns"] = stat.st_mtime_ns
        elif mode == "full":
            entry["sha256"] = sha256_file(file_path)
        entries.append(entry)
        total_size += stat.st_size
        aggregate.update(
            json.dumps(
                entry,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        aggregate.update(b"\n")

    record = {
        "path": str(path),
        "exists": True,
        "kind": "directory",
        "mode": mode,
        "file_count": len(entries),
        "total_size": total_size,
        "sha256": aggregate.hexdigest(),
    }
    if mode != "none":
        record["files"] = entries
    return record


def _resolve_path(value: Any, project_root: Path) -> Optional[Path]:
    if value in (None, ""):
        return None
    path = Path(str(value))
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _iter_declared_inputs(args: Any, project_root: Path):
    for role in ("config", "weights"):
        path = _resolve_path(getattr(args, role, None), project_root)
        if path is not None:
            yield role, path

    for feeder_name in ("train_feeder_args", "test_feeder_args"):
        feeder_args = getattr(args, feeder_name, {}) or {}
        if not isinstance(feeder_args, Mapping):
            continue
        for key in _FEEDER_INPUT_KEYS:
            path = _resolve_path(feeder_args.get(key), project_root)
            if path is not None:
                yield key, path


def runtime_metadata() -> Dict[str, Any]:
    """Return version and hardware information relevant to reproducibility."""
    cuda_available = torch.cuda.is_available()
    gpu_names = []
    if cuda_available:
        gpu_names = [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ]
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": cuda_available,
        "torch_cuda": torch.version.cuda,
        "cudnn": (
            torch.backends.cudnn.version()
            if torch.backends.cudnn.is_available()
            else None
        ),
        "gpu_names": gpu_names,
    }


def build_input_manifest(
    args: Any,
    project_root: Optional[Path] = None,
    reproducibility_state: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a JSON-serializable record of all declared WLASL inputs."""
    project_root = Path(project_root or Path.cwd()).resolve()
    mode = str(getattr(args, "input_hash_mode", "full"))
    seen = set()
    inputs = []
    for role, path in _iter_declared_inputs(args, project_root):
        identity = (role, str(path).casefold())
        if identity in seen:
            continue
        seen.add(identity)
        inputs.append(
            {
                "role": role,
                "path_hash": hash_path(path, mode=mode),
            }
        )

    deterministic = {
        "enabled": bool(getattr(args, "deterministic", True)),
        "warn_only": bool(getattr(args, "deterministic_warn_only", False)),
    }
    if reproducibility_state:
        deterministic.update(dict(reproducibility_state))

    return {
        "schema_version": 1,
        "project_root": str(project_root),
        "seed": int(getattr(args, "seed", 42)),
        "input_hash_mode": mode,
        "deterministic": deterministic,
        "runtime": runtime_metadata(),
        "inputs": inputs,
    }
