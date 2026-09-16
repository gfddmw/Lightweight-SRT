"""Reproducible, same-sample L0-L5 oracle artifacts and attribution reports."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import mmap
import os
from typing import Mapping, Sequence

import numpy as np


LADDER_LAYERS = ("L0", "L1", "L2", "L3", "L4", "L5")
CLASS_COUNT = 2005
REPORT_PATHS = {
    "pc_l3_pc_model_decoder": "WER(L3-PC -> PC model/decoder)",
    "pc_l3_android_model_decoder": "WER(L3-PC -> Android model/decoder)",
    "android_l3_android_model_decoder": (
        "WER(L3-Android -> Android model/decoder)"
    ),
    "endpoint_android_model_decoder": "WER(endpoint -> Android model/decoder)",
}
ROUTE_PROVENANCE = {
    "pc_l3_pc_model_decoder": ("L3-PC", "pc", "pc"),
    "pc_l3_android_model_decoder": ("L3-PC", "pc", "android"),
    "android_l3_android_model_decoder": ("L3-Android", "android", "android"),
    "endpoint_android_model_decoder": ("endpoint", "android", "android"),
}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SAFE_SAMPLE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def canonical_frame_sha256(width: int, height: int, rgb_row_major: bytes) -> str:
    if width <= 0 or height <= 0 or len(rgb_row_major) != width * height * 3:
        raise ValueError("canonical RGB payload length does not match dimensions")
    return _sha256_bytes(struct.pack("<II", width, height) + rgb_row_major)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_android_tensor(path: Path, *, logits: bool = True) -> np.ndarray:
    if Path(path).suffix == ".npy":
        array = np.load(path, allow_pickle=False)
        if logits and (array.ndim != 2 or array.shape[1] != CLASS_COUNT):
            raise ValueError("L4 logits artifact must have shape [T,2005]")
        if not np.isfinite(array).all():
            raise ValueError("tensor artifact contains non-finite values")
        return np.asarray(array, dtype=np.float32)
    handle = Path(path).open("rb")
    payload = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        return _read_android_tensor_mapped(payload, logits=logits)
    finally:
        payload.close()
        handle.close()


def _read_android_tensor_mapped(payload, *, logits: bool = True) -> np.ndarray:
    if len(payload) < 4:
        raise ValueError("Android tensor is truncated")
    magic = payload[:4]
    if magic == b"SRTF":
        if len(payload) < 16:
            raise ValueError("SRTF header is truncated")
        _, version, frames, points = struct.unpack_from("<4sIII", payload)
        if version not in (1, 2) or frames <= 0 or points != 77:
            raise ValueError("invalid SRTF header")
        offset = 16 + (frames * 8 if version == 2 else 0)
        expected = offset + frames * points * 3 * 4
        if len(payload) != expected:
            raise ValueError("SRTF payload length mismatch")
        values = np.frombuffer(payload, dtype="<f4", offset=offset)
        array = values.reshape(3, frames, points).transpose(1, 2, 0).copy()
    elif magic == b"SRTT":
        if len(payload) < 12:
            raise ValueError("SRTT header is truncated")
        _, version, rank = struct.unpack_from("<4sII", payload)
        if version != 1 or not 1 <= rank <= 8:
            raise ValueError("invalid SRTT header")
        shape_offset = 12
        shape_end = shape_offset + rank * 4
        if len(payload) < shape_end:
            raise ValueError("SRTT shape is truncated")
        shape = struct.unpack_from(f"<{rank}I", payload, shape_offset)
        if any(d <= 0 for d in shape):
            raise ValueError("SRTT dimensions must be positive")
        count = 1
        for dimension in shape:
            count *= dimension
            if count > 100_000_000:
                raise ValueError("SRTT tensor is too large")
        expected = shape_end + count * 4
        if len(payload) != expected:
            raise ValueError("SRTT payload length mismatch")
        array = np.frombuffer(payload, dtype="<f4", offset=shape_end).reshape(shape).copy()
    else:
        raise ValueError("unsupported tensor artifact format")
    if logits and (array.ndim != 2 or array.shape[1] != CLASS_COUNT):
        raise ValueError("L4 logits artifact must have shape [T,2005]")
    if not np.isfinite(array).all():
        raise ValueError("tensor artifact contains non-finite values")
    return np.asarray(array, dtype=np.float32)


def load_prediction_evidence(value: Mapping[str, object]) -> dict[str, object]:
    """Load one route receipt and verify every referenced immutable artifact."""
    required = ("route", "run_id", "sample_id", "l3_path", "l3_sha256", "l4_path",
                "l4_sha256", "l5_path", "l5_sha256", "model_path", "model_sha256",
                "decoder_config_path", "decoder_config_sha256")
    if not isinstance(value, Mapping):
        raise ValueError("prediction evidence must be an object")
    missing = [field for field in required if field not in value]
    if missing:
        raise ValueError("prediction evidence missing " + ", ".join(missing))
    route = value["route"]
    if route not in ROUTE_PROVENANCE:
        raise ValueError(f"unsupported prediction route: {route}")
    loaded: dict[str, object] = dict(value)
    for kind in ("l3", "l4", "l5", "model", "decoder_config"):
        path = Path(str(value[f"{kind}_path"]))
        if not path.is_file():
            raise ValueError(f"{kind} artifact does not exist: {path}")
        expected = str(value[f"{kind}_sha256"]).lower()
        if _SHA256.fullmatch(expected) is None or _file_sha256(path) != expected:
            raise ValueError(f"{kind} artifact hash mismatch: {path}")
        loaded[f"{kind}_path"] = path
    try:
        tokens = json.loads(Path(loaded["l5_path"]).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("L5 tokens artifact is invalid") from error
    if not isinstance(tokens, list) or any(isinstance(token, bool) or not isinstance(token, int) for token in tokens):
        raise ValueError("L5 tokens artifact must be an integer list")
    try:
        logits = _read_android_tensor(loaded["l4_path"], logits=True)
    except Exception as error:
        raise ValueError("L4 logits artifact is not a readable numpy tensor") from error
    try:
        _read_android_tensor(loaded["l3_path"], logits=False)
    except Exception as error:
        raise ValueError("L3 tensor artifact is not a readable Android tensor") from error
    loaded["tokens"] = tokens
    loaded["logits"] = logits
    return loaded


def _trusted_context(record: Mapping[str, object], contract_path: Path, pc_root: Path, android_root: Path):
    contract_payload = json.loads(Path(contract_path).read_text(encoding="utf-8"))
    contract = contract_payload.get("run_contract", contract_payload)
    if not isinstance(contract, Mapping):
        raise ValueError("trusted contract file must contain run_contract")
    from scripts.evaluation.android_run_contract import run_id as compute_run_id, validate_run_contract
    validate_run_contract(contract)
    run_id = compute_run_id(contract)
    declared = contract_payload.get("run_id")
    if declared is not None and declared != run_id:
        raise ValueError("trusted contract run_id does not match computed run ID")
    if not _SHA256.fullmatch(run_id):
        raise ValueError("trusted run contract must contain a SHA-256 run_id")
    sample_id = str(record.get("sample_id", ""))
    if _SAFE_SAMPLE_ID.fullmatch(sample_id) is None:
        raise ValueError("trusted sample_id is not path-safe")
    contexts = {}
    for owner, root in (("pc", pc_root), ("android", android_root)):
        base = (Path(root) / run_id).resolve()
        manifest_path = (base / sample_id / "oracle_manifest.json").resolve()
        if base not in manifest_path.parents:
            raise ValueError("trusted manifest escapes run namespace")
        if not manifest_path.is_file():
            raise ValueError(f"trusted {owner} oracle manifest does not exist: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("run_id") != run_id or manifest.get("sample_id") != sample_id:
            raise ValueError("oracle manifest identity does not match trusted run/sample")
        layers = manifest.get("layers")
        if not isinstance(layers, Mapping) or set(layers) != set(LADDER_LAYERS):
            raise ValueError("trusted oracle manifest must contain L0-L5")
        for layer, entry in layers.items():
            entries = entry.get("streams") if layer == "L3" else {"main": entry}
            if layer == "L3" and (not isinstance(entries, Mapping) or set(entries) != {"joint", "bone", "motion"}):
                raise ValueError("trusted L3 must contain joint/bone/motion streams")
            if not isinstance(entries, Mapping):
                raise ValueError(f"trusted manifest has invalid {layer} artifact")
            checked = {}
            for stream, artifact in entries.items():
                if not isinstance(artifact, Mapping) or not isinstance(artifact.get("path"), str):
                    raise ValueError(f"trusted manifest has invalid {layer}/{stream} artifact")
                path = (manifest_path.parent / str(artifact["path"])).resolve()
                if manifest_path.parent.resolve() not in path.parents:
                    raise ValueError("oracle artifact escapes sample namespace")
                if not path.is_file() or not isinstance(artifact.get("size"), int) or artifact["size"] <= 0:
                    raise ValueError("trusted oracle artifact missing positive size")
                if path.stat().st_size != artifact["size"] or _file_sha256(path) != artifact.get("sha256"):
                    raise ValueError("trusted oracle artifact hash/size mismatch")
                declared_shape = artifact.get("shape")
                declared_dtype = artifact.get("dtype")
                if layer in {"L1", "L2"} and (declared_shape is None or len(declared_shape) != 3 or declared_shape[1:] != [77, 3] or declared_dtype != "float32"):
                    raise ValueError(f"trusted {layer} shape/dtype contract is invalid")
                if layer == "L3" and (declared_shape is None or len(declared_shape) != 3 or declared_shape[1:] != [77, 3] or declared_dtype != "float32"):
                    raise ValueError("trusted L3 stream shape/dtype contract is invalid")
                if layer == "L4" and (declared_shape is None or len(declared_shape) != 2 or declared_shape[1] != 2005 or declared_dtype != "float32"):
                    raise ValueError("trusted L4 shape/dtype contract is invalid")
                if layer == "L5" and artifact.get("token_schema") != "int_list":
                    raise ValueError("trusted L5 token schema is invalid")
                checked[stream] = {**artifact, "path": path}
            layers[layer] = checked if layer == "L3" else checked["main"]
        contexts[owner] = manifest
    return run_id, contexts, dict(contract)


def write_prediction_evidence(
    output: Path,
    *,
    route: str,
    run_id: str,
    sample_id: str,
    l3_path: Path,
    l4_path: Path,
    l5_path: Path,
    model_path: Path,
    decoder_config_path: Path,
) -> Path:
    """Write a route receipt whose hashes are computed from actual artifacts."""
    if route not in ROUTE_PROVENANCE:
        raise ValueError(f"unsupported prediction route: {route}")
    if _SHA256.fullmatch(run_id) is None or not sample_id:
        raise ValueError("evidence identity is invalid")
    receipt = {
        "route": route, "run_id": run_id, "sample_id": sample_id,
    }
    for kind, path in (("l3", l3_path), ("l4", l4_path), ("l5", l5_path),
                       ("model", model_path), ("decoder_config", decoder_config_path)):
        if not Path(path).is_file():
            raise ValueError(f"{kind} artifact does not exist: {path}")
        receipt[f"{kind}_path"] = str(Path(path).resolve())
        receipt[f"{kind}_sha256"] = _file_sha256(Path(path))
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(_canonical_json(receipt) + b"\n")
    return destination


def validate_l0_protocol(value: Mapping[str, object]) -> dict[str, object]:
    """Validate the cross-platform byte-level frame identity contract."""
    if not isinstance(value, Mapping):
        raise ValueError("L0 protocol must be an object")
    required = ("orientation", "crop", "mirror", "rgb_byte_order", "dimensions", "row_major")
    missing = [field for field in required if field not in value]
    if missing:
        raise ValueError("L0 protocol is missing " + ", ".join(missing))
    if value["orientation"] != "decoded_rotation_applied":
        raise ValueError("L0 protocol orientation must be decoded_rotation_applied")
    if value["crop"] != "full_frame":
        raise ValueError("L0 protocol crop must be full_frame")
    if not isinstance(value["mirror"], bool):
        raise ValueError("L0 protocol mirror must be boolean")
    if value["rgb_byte_order"] != "R,G,B":
        raise ValueError("L0 protocol rgb_byte_order must be R,G,B")
    dimensions = value["dimensions"]
    if (not isinstance(dimensions, Mapping) or
            isinstance(dimensions.get("width"), bool) or
            isinstance(dimensions.get("height"), bool) or
            not isinstance(dimensions.get("width"), int) or
            not isinstance(dimensions.get("height"), int) or
            dimensions["width"] <= 0 or dimensions["height"] <= 0):
        raise ValueError("L0 protocol dimensions must contain positive width and height")
    if value["row_major"] is not True:
        raise ValueError("L0 protocol row_major must be true")
    return dict(value)


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_bytes(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return _sha256_bytes(payload)


def _array_content_sha256(values: np.ndarray) -> str:
    canonical = np.ascontiguousarray(values, dtype="<f4")
    digest = hashlib.sha256()
    digest.update(b"SRT-ARRAY-V1\0")
    digest.update(struct.pack("<I", canonical.ndim))
    digest.update(struct.pack(f"<{canonical.ndim}q", *canonical.shape))
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def _array_payload(values: object, *, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=np.float32)
    if array.ndim != len(shape) or any(
        expected >= 0 and actual != expected
        for actual, expected in zip(array.shape, shape)
    ):
        expected_text = ",".join("T" if value < 0 else str(value) for value in shape)
        raise ValueError(f"{name} must have shape [{expected_text}], got {array.shape}")
    if array.shape[0] <= 0 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be non-empty and finite")
    return array


def _persist_array(sample_dir: Path, filename: str, values: np.ndarray) -> dict[str, object]:
    path = sample_dir / filename
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, values, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return {
        "path": filename,
        "sha256": _file_sha256(path),
        "content_sha256": _array_content_sha256(values),
        "shape": list(values.shape),
        "dtype": str(values.dtype),
    }


def _validate_l0(value: object) -> list[dict[str, object]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ValueError("L0 must be a non-empty sequence of timestamp/hash records")
    frames: list[dict[str, object]] = []
    previous = -1
    for index, frame in enumerate(value):
        if not isinstance(frame, Mapping):
            raise ValueError(f"L0 frame {index} must be an object")
        timestamp = frame.get("timestamp_us")
        digest = frame.get("sha256")
        if isinstance(timestamp, bool) or not isinstance(timestamp, int) or timestamp < 0:
            raise ValueError(f"L0 frame {index} timestamp_us must be non-negative")
        if timestamp <= previous:
            raise ValueError("L0 presentation timestamps must be strictly increasing")
        if not isinstance(digest, str) or _SHA256.fullmatch(digest.lower()) is None:
            raise ValueError(f"L0 frame {index} sha256 must be a SHA-256 digest")
        frames.append({"timestamp_us": timestamp, "sha256": digest.lower()})
        previous = timestamp
    return frames


def persist_sample_ladder(
    output_root: Path,
    sample_id: str,
    layers: Mapping[str, object],
) -> dict[str, object]:
    """Persist one complete ladder; reject partial evidence rather than inventing it."""
    if not sample_id or Path(sample_id).name != sample_id:
        raise ValueError("sample_id must be a non-empty path-safe name")
    missing = [layer for layer in LADDER_LAYERS if layer not in layers]
    extras = [layer for layer in layers if layer not in LADDER_LAYERS]
    if missing or extras:
        raise ValueError(f"oracle ladder layers mismatch: missing={missing}, extra={extras}")
    sample_dir = Path(output_root) / sample_id
    sample_dir.mkdir(parents=True, exist_ok=True)
    manifest_layers: dict[str, object] = {}

    l0 = _validate_l0(layers["L0"])
    l0_payload = _canonical_json(l0) + b"\n"
    manifest_layers["L0"] = {
        "path": "L0_frames.json",
        "sha256": _write_bytes(sample_dir / "L0_frames.json", l0_payload),
        "frame_count": len(l0),
        "content_sha256": _sha256_bytes(
            b"SRT-L0-V1\0"
            + b"".join(
                struct.pack("<q", int(frame["timestamp_us"]))
                + bytes.fromhex(str(frame["sha256"]))
                for frame in l0
            )
        ),
    }
    manifest_layers["L1"] = _persist_array(
        sample_dir,
        "L1_raw.npy",
        _array_payload(layers["L1"], shape=(-1, 77, 3), name="L1"),
    )
    manifest_layers["L2"] = _persist_array(
        sample_dir,
        "L2_repaired_resampled.npy",
        _array_payload(layers["L2"], shape=(-1, 77, 3), name="L2"),
    )

    l3 = layers["L3"]
    if not isinstance(l3, Mapping) or set(l3) != {"joint", "bone", "motion"}:
        raise ValueError("L3 must contain exactly joint, bone, and motion tensors")
    l3_entries: dict[str, object] = {}
    for stream in ("joint", "bone", "motion"):
        values = np.ascontiguousarray(l3[stream], dtype=np.float32)
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError(f"L3 {stream} tensor must be non-empty and finite")
        l3_entries[stream] = _persist_array(
            sample_dir, f"L3_{stream}.npy", values
        )
    manifest_layers["L3"] = {
        "streams": l3_entries,
        "sha256": _sha256_bytes(
            _canonical_json({name: entry["sha256"] for name, entry in l3_entries.items()})
        ),
        "content_sha256": _sha256_bytes(
            b"SRT-L3-V1\0"
            + b"".join(
                bytes.fromhex(str(l3_entries[name]["content_sha256"]))
                for name in ("joint", "bone", "motion")
            )
        ),
    }
    manifest_layers["L4"] = _persist_array(
        sample_dir,
        "L4_logits.npy",
        _array_payload(layers["L4"], shape=(-1, CLASS_COUNT), name="L4"),
    )
    token_ids = layers["L5"]
    if not isinstance(token_ids, Sequence) or isinstance(token_ids, (str, bytes)):
        raise ValueError("L5 must be a sequence of token IDs")
    normalized_tokens: list[int] = []
    for token in token_ids:
        if isinstance(token, bool) or not isinstance(token, (int, np.integer)):
            raise ValueError("L5 token IDs must be integers")
        if not 0 <= int(token) < CLASS_COUNT:
            raise ValueError(f"L5 token ID out of range: {token}")
        normalized_tokens.append(int(token))
    l5_payload = _canonical_json(normalized_tokens) + b"\n"
    manifest_layers["L5"] = {
        "path": "L5_tokens.json",
        "sha256": _write_bytes(sample_dir / "L5_tokens.json", l5_payload),
        "token_ids": normalized_tokens,
        "content_sha256": _sha256_bytes(
            b"SRT-L5-V1\0"
            + b"".join(struct.pack("<i", token) for token in normalized_tokens)
        ),
    }

    manifest = {
        "schema_version": 1,
        "sample_id": sample_id,
        "layers": manifest_layers,
    }
    manifest["layer_hashes"] = {
        layer: str(manifest_layers[layer]["content_sha256"])
        for layer in LADDER_LAYERS
    }
    _write_bytes(sample_dir / "manifest.json", _canonical_json(manifest) + b"\n")
    return manifest


def canonical_l0_frames(
    *,
    source_video: Path,
    frame_bytes: Sequence[bytes],
    timestamps_us: Sequence[int],
    width: int,
    height: int,
    orientation: str = "decoded_rotation_applied",
    crop: str = "full_frame",
    mirror: bool = False,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Create L0 from actual frame bytes and source identity, never caller hashes."""
    source = Path(source_video)
    if not source.is_file() or not frame_bytes:
        raise ValueError("L0 requires an actual source video and frame bytes")
    if len(frame_bytes) != len(timestamps_us) or width <= 0 or height <= 0:
        raise ValueError("L0 frame bytes, timestamps, and dimensions must agree")
    protocol = validate_l0_protocol({
        "orientation": orientation, "crop": crop, "mirror": mirror,
        "rgb_byte_order": "R,G,B", "dimensions": {"width": width, "height": height},
        "row_major": True,
    })
    frames: list[dict[str, object]] = []
    previous = -1
    for timestamp, payload in zip(timestamps_us, frame_bytes):
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise ValueError("L0 frame bytes must be actual byte payloads")
        if isinstance(timestamp, bool) or not isinstance(timestamp, int) or timestamp <= previous:
            raise ValueError("L0 timestamps must be strictly increasing")
        frames.append({"timestamp_us": timestamp, "sha256": canonical_frame_sha256(width, height, bytes(payload))})
        previous = timestamp
    source_hash = _file_sha256(source)
    protocol["source_video"] = str(source.resolve())
    protocol["source_video_sha256"] = source_hash
    return frames, protocol


def _same_value(left: object, right: object) -> bool:
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        try:
            return bool(np.array_equal(np.asarray(left), np.asarray(right)))
        except ValueError:
            return False
    return left == right


def classify_gap(
    pc_logits: object,
    android_logits: object,
    pc_tokens: Sequence[int],
    android_tokens: Sequence[int],
) -> str:
    """Attribute an L4/L5 difference to the model boundary or decoder boundary."""
    if not _same_value(pc_logits, android_logits):
        return "model"
    if list(pc_tokens) != list(android_tokens):
        return "decoder"
    return "none"


def first_diverging_layer(
    pc_layers: Mapping[str, object], android_layers: Mapping[str, object]
) -> str | None:
    """Return the earliest non-identical layer, never hiding a missing layer."""
    for layer in LADDER_LAYERS:
        if layer not in pc_layers or layer not in android_layers:
            return layer
        if not _same_value(pc_layers[layer], android_layers[layer]):
            return layer
    return None


def select_paired_sample_ids(
    pc_sample_ids: Sequence[str],
    android_sample_ids: Sequence[str],
    *,
    limit: int,
) -> list[str]:
    """Select the deterministic 10/100 ladder without permitting set drift."""
    if limit not in {10, 100}:
        raise ValueError("paired oracle limit must be 10 or 100")
    pc = sorted(str(value) for value in pc_sample_ids)
    android = sorted(str(value) for value in android_sample_ids)
    if pc != android or len(pc) != len(set(pc)):
        raise ValueError("PC and Android must provide an exact identical sample set")
    if len(pc) < limit:
        raise ValueError(f"identical sample set has {len(pc)} records, need {limit}")
    return pc[:limit]


def _edit_distance(reference: Sequence[object], hypothesis: Sequence[object]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for reference_index, reference_token in enumerate(reference, start=1):
        current = [reference_index]
        for hypothesis_index, hypothesis_token in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[hypothesis_index] + 1,
                    previous[hypothesis_index - 1]
                    + (reference_token != hypothesis_token),
                )
            )
        previous = current
    return previous[-1]


def _tokens(value: object) -> list[object]:
    if isinstance(value, str):
        return value.split()
    if isinstance(value, Sequence):
        return list(value)
    raise ValueError("reference and predictions must be token sequences or strings")


def paired_report(
    records: Sequence[Mapping[str, object]], *, limit: int,
    trusted_run_contract_path: Path,
    pc_oracle_root: Path,
    android_oracle_root: Path,
) -> dict[str, object]:
    """Build a corpus report for exact PC/Android samples and four isolated routes."""
    if limit not in {10, 100}:
        raise ValueError("paired oracle limit must be 10 or 100")
    if len(records) != limit:
        raise ValueError(f"paired oracle report requires exactly {limit} samples")
    sample_ids: list[str] = []
    samples: list[dict[str, object]] = []
    errors = {key: 0 for key in REPORT_PATHS}
    reference_words = 0
    for record in records:
        trusted = _trusted_context(record, trusted_run_contract_path, pc_oracle_root, android_oracle_root)
        required = ["sample_id", "pc_sample_id", "android_sample_id", "run_id", "predictions"]
        missing = [field for field in required if field not in record]
        if missing:
            raise ValueError("paired record is missing " + ", ".join(missing))
        sample_id = str(record["sample_id"])
        pc_sample_id = str(record["pc_sample_id"])
        android_sample_id = str(record["android_sample_id"])
        if pc_sample_id != sample_id or android_sample_id != sample_id:
            raise ValueError("PC and Android records must use an exact identical sample set")
        if sample_id in sample_ids:
            raise ValueError(f"duplicate paired sample_id: {sample_id}")
        sample_ids.append(sample_id)
        reference = _tokens(record.get("reference_tokens", record.get("reference", [])))
        if not reference:
            raise ValueError(f"sample {sample_id} has an empty reference")
        predictions = record["predictions"]
        if not isinstance(predictions, Mapping):
            raise ValueError(f"sample {sample_id} is missing predictions")
        pc_layers = {}
        android_layers = {}
        run_id, manifests, contract = trusted
        record_run = record.get("run_id")
        if record_run != run_id:
            raise ValueError("record run_id is not the trusted run_id")
        pc_layers = {layer: (manifests["pc"]["layers"][layer]["joint"]["sha256"] if layer == "L3" else manifests["pc"]["layers"][layer]["sha256"]) for layer in LADDER_LAYERS}
        android_layers = {layer: (manifests["android"]["layers"][layer]["joint"]["sha256"] if layer == "L3" else manifests["android"]["layers"][layer]["sha256"]) for layer in LADDER_LAYERS}
        pc_model_hash = android_model_hash = str(contract.get("ptl_sha256", ""))
        decoder_hash = hashlib.sha256(_canonical_json({k: v for k, v in contract.items() if k.startswith("decoder_")})).hexdigest()
        pc_decoder_hash = android_decoder_hash = decoder_hash
        identity_hashes = (record["run_id"], pc_model_hash, android_model_hash, pc_decoder_hash, android_decoder_hash)
        if any(not isinstance(value, str) or _SHA256.fullmatch(value) is None for value in identity_hashes):
            raise ValueError("run/model/decoder identities must be SHA-256 digests")
        loaded_routes: dict[str, dict[str, object]] = {}
        for key in REPORT_PATHS:
            if key not in predictions or not isinstance(predictions[key], Mapping):
                raise ValueError(f"sample {sample_id} is missing prediction evidence {key}")
            evidence = load_prediction_evidence(predictions[key])
            if evidence["route"] != key:
                raise ValueError(f"sample {sample_id} route field mismatch: {key}")
            loaded_routes[key] = evidence
            owner = "pc" if ROUTE_PROVENANCE[key][1] == "pc" else "android"
            entry = manifests[owner]["layers"]["L3"]["joint"]
            if Path(evidence["l3_path"]).resolve() != Path(entry["path"]).resolve():
                raise ValueError(f"sample {sample_id} route {key} L3 path is not trusted")
            if evidence["l3_sha256"] != entry["sha256"]:
                raise ValueError(f"sample {sample_id} route {key} L3 hash is not trusted")
            source_label, source_owner, execution_owner = ROUTE_PROVENANCE[key]
            source_layer = "L2" if source_label == "endpoint" else "L3"
            source_hashes = pc_layers if source_owner == "pc" else android_layers
            if evidence["run_id"] != record["run_id"] or evidence["sample_id"] != sample_id:
                raise ValueError(f"sample {sample_id} route {key} identity mismatch")
            if evidence["l3_sha256"] != source_hashes[source_layer]:
                raise ValueError(f"sample {sample_id} route {key} L3 hash mismatch")
            expected_model = pc_model_hash if execution_owner == "pc" else android_model_hash
            expected_decoder = pc_decoder_hash if execution_owner == "pc" else android_decoder_hash
            if evidence["model_sha256"] != expected_model:
                raise ValueError(f"sample {sample_id} route {key} model hash mismatch")
            if evidence["decoder_config_sha256"] != expected_decoder:
                raise ValueError(f"sample {sample_id} route {key} decoder hash mismatch")
            errors[key] += _edit_distance(reference, evidence["tokens"])
        gap_class = classify_gap(
            loaded_routes["pc_l3_pc_model_decoder"]["logits"],
            loaded_routes["pc_l3_android_model_decoder"]["logits"],
            loaded_routes["pc_l3_pc_model_decoder"]["tokens"],
            loaded_routes["pc_l3_android_model_decoder"]["tokens"],
        )
        reference_words += len(reference)
        samples.append(
            {
                "sample_id": sample_id,
                "first_diverging_layer": first_diverging_layer(
                    pc_layers, android_layers
                ),
                "gap_class": gap_class,
            }
        )
    return {
        "schema_version": 1,
        "limit": len(sample_ids),
        "complete": True,
        "passed": True,
        "sample_ids_identical": True,
        "sample_ids": sample_ids,
        "total_samples": len(sample_ids),
        "wer": {
            label: errors[key] / reference_words for key, label in REPORT_PATHS.items()
        },
        "samples": samples,
    }


def validate_canary_report_file(
    path: Path,
    *,
    sample_ids: Sequence[str],
    run_contract_hash: str,
    trusted_run_contract_path: Path,
    pc_oracle_root: Path,
    android_oracle_root: Path,
) -> None:
    """Load and validate an actual canonical 10-sample report on disk."""
    report_path = Path(path)
    try:
        raw = report_path.read_bytes()
        report = json.loads(raw)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("canary report cannot be read as canonical JSON") from error
    if not isinstance(report, Mapping) or report.get("schema_version") != 1:
        raise ValueError("canary report schema is invalid")
    claimed_hash = report.get("report_sha256")
    unsigned = dict(report)
    unsigned.pop("report_sha256", None)
    if not isinstance(claimed_hash, str) or hashlib.sha256(_canonical_json(unsigned)).hexdigest() != claimed_hash:
        raise ValueError("canary report content hash mismatch")
    if report.get("limit") != 10 or report.get("complete") is not True or report.get("passed") is not True:
        raise ValueError("canary report must be a complete passed 10-sample report")
    ids = report.get("sample_ids")
    if not isinstance(ids, list) or len(ids) != 10 or len(set(ids)) != 10:
        raise ValueError("canary report must contain exactly 10 unique sample IDs")
    if list(ids) != list(sample_ids[:10]):
        raise ValueError("canary sample IDs must be the fixed 10-sample prefix")
    if report.get("run_contract_hash") != run_contract_hash:
        raise ValueError("canary run contract does not match the 100-sample run")
    evidence_records = report.get("records")
    if not isinstance(evidence_records, list):
        raise ValueError("canary report must embed evidence records")
    recomputed = paired_report(
        evidence_records, limit=10,
        trusted_run_contract_path=trusted_run_contract_path,
        pc_oracle_root=pc_oracle_root,
        android_oracle_root=android_oracle_root,
    )
    for field in ("sample_ids", "sample_ids_identical", "total_samples", "wer", "samples"):
        if report.get(field) != recomputed.get(field):
            raise ValueError(f"canary report does not match recomputed {field}")


def validate_canary_report(
    canary: Mapping[str, object] | None,
    *,
    sample_ids: Sequence[str],
    run_contract_hash: str,
) -> None:
    """Require a passing, same-contract 10-sample prefix before a 100-sample run."""
    if len(sample_ids) != 100:
        return
    if not isinstance(canary, Mapping) or canary.get("passed") is not True:
        raise ValueError("100-sample run requires a passed 10-sample canary report")
    if canary.get("run_contract_hash") != run_contract_hash:
        raise ValueError("canary run contract does not match the 100-sample run")
    if list(canary.get("sample_ids", [])) != list(sample_ids[:10]):
        raise ValueError("canary sample IDs must be the fixed 10-sample prefix")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, choices=(10, 100), required=True)
    parser.add_argument("--canary-report", type=Path)
    parser.add_argument("--run-contract-hash")
    parser.add_argument("--trusted-run-contract", type=Path, required=True)
    parser.add_argument("--pc-oracle-root", type=Path, required=True)
    parser.add_argument("--android-oracle-root", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    payload = json.loads(args.records.read_text(encoding="utf-8"))
    records = payload["records"] if isinstance(payload, Mapping) else payload
    if not isinstance(records, list):
        raise ValueError("records JSON must be a list or contain a records list")
    pc_ids = [str(record.get("pc_sample_id", record["sample_id"])) for record in records]
    android_ids = [
        str(record.get("android_sample_id", record["sample_id"])) for record in records
    ]
    selected_ids = set(
        select_paired_sample_ids(pc_ids, android_ids, limit=args.limit)
    )
    selected = [record for record in records if str(record["sample_id"]) in selected_ids]
    selected.sort(key=lambda record: str(record["sample_id"]))
    if len(selected) != args.limit or len({str(record["sample_id"]) for record in selected}) != args.limit:
        raise ValueError(f"report requires exactly {args.limit} unique records")
    if args.limit == 100:
        if args.canary_report is None or args.run_contract_hash is None:
            raise ValueError("100-sample run requires --canary-report and --run-contract-hash")
        validate_canary_report_file(
            args.canary_report,
            sample_ids=[str(record["sample_id"]) for record in selected],
            run_contract_hash=args.run_contract_hash,
            trusted_run_contract_path=args.trusted_run_contract,
            pc_oracle_root=args.pc_oracle_root,
            android_oracle_root=args.android_oracle_root,
        )
    report = paired_report(
        selected, limit=args.limit,
        trusted_run_contract_path=args.trusted_run_contract,
        pc_oracle_root=args.pc_oracle_root,
        android_oracle_root=args.android_oracle_root,
    )
    if args.limit == 10:
        if args.run_contract_hash is None:
            raise ValueError("10-sample canary requires --run-contract-hash")
        report["run_contract_hash"] = args.run_contract_hash
        report["records"] = selected
        report["report_sha256"] = _sha256_bytes(_canonical_json(report))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(_canonical_json(report) + b"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
