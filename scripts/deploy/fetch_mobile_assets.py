#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Verify or fetch bundled mobile ONNX assets against their immutable manifests.

Uses only the Python standard library so it works in minimal CI and developer
environments without installing PyTorch or ONNX Runtime first.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSETS_DIR = PROJECT_ROOT / "android" / "app" / "src" / "main" / "assets"
DEFAULT_HF_BASE_URL = "https://huggingface.co/gfddmw1/Lightweight-SRT-CSL-ONNX/resolve/main"


@dataclass(frozen=True)
class AssetSpec:
    name: str
    expected_bytes: int | None
    expected_sha256: str | None
    manifest_name: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text_line_endings_compatible(path: Path, expected_sha256: str) -> bool:
    """Allow LF/CRLF line-ending normalization for JSON text assets checked out across OSes."""
    raw = path.read_bytes()
    expected = expected_sha256.lower()
    if hashlib.sha256(raw).hexdigest() == expected:
        return True
    lf = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(lf).hexdigest() == expected:
        return True
    crlf = lf.replace(b"\n", b"\r\n")
    return hashlib.sha256(crlf).hexdigest() == expected


def load_asset_specs(assets_dir: Path = DEFAULT_ASSETS_DIR) -> list[AssetSpec]:
    """Read expected ONNX & vocab filenames, byte lengths, and SHA-256 digests from manifests."""
    specs: list[AssetSpec] = []

    acoustic_manifest_name = "csl_daily_holistic77_conformer3_d7v2_int8_qdq.onnx.manifest.json"
    acoustic_manifest = assets_dir / acoustic_manifest_name
    if acoustic_manifest.is_file():
        data = json.loads(acoustic_manifest.read_text(encoding="utf-8"))
        specs.append(
            AssetSpec(
                name=str(data["model_asset"]),
                expected_bytes=int(data["model_bytes"]) if data.get("model_bytes") is not None else None,
                expected_sha256=str(data["model_sha256"]).lower() if data.get("model_sha256") else None,
                manifest_name=acoustic_manifest_name,
            )
        )

    lm_manifest_name = "gloss_lm_onnx_manifest.json"
    lm_manifest = assets_dir / lm_manifest_name
    if lm_manifest.is_file():
        data = json.loads(lm_manifest.read_text(encoding="utf-8"))
        specs.append(
            AssetSpec(
                name=str(data["int8_asset"]),
                expected_bytes=int(data["int8_bytes"]) if data.get("int8_bytes") is not None else None,
                expected_sha256=str(data["int8_sha256"]).lower() if data.get("int8_sha256") else None,
                manifest_name=lm_manifest_name,
            )
        )

    t5_manifest_name = "gloss_sentence_onnx_manifest.json"
    t5_manifest = assets_dir / t5_manifest_name
    if t5_manifest.is_file():
        data = json.loads(t5_manifest.read_text(encoding="utf-8"))
        specs.append(
            AssetSpec(
                name=str(data["encoder_asset"]),
                expected_bytes=int(data["encoder_bytes"]) if data.get("encoder_bytes") is not None else None,
                expected_sha256=str(data["encoder_sha256"]).lower() if data.get("encoder_sha256") else None,
                manifest_name=t5_manifest_name,
            )
        )
        specs.append(
            AssetSpec(
                name=str(data["decoder_asset"]),
                expected_bytes=int(data["decoder_bytes"]) if data.get("decoder_bytes") is not None else None,
                expected_sha256=str(data["decoder_sha256"]).lower() if data.get("decoder_sha256") else None,
                manifest_name=t5_manifest_name,
            )
        )
        if data.get("vocabulary_sha256"):
            specs.append(
                AssetSpec(
                    name="gloss_sentence_vocab.json",
                    expected_bytes=None,
                    expected_sha256=str(data["vocabulary_sha256"]).lower(),
                    manifest_name=t5_manifest_name,
                )
            )

    return specs


def verify_asset(assets_dir: Path, spec: AssetSpec) -> tuple[bool, str]:
    target = assets_dir / spec.name
    if not target.is_file():
        return False, "missing"
    actual_bytes = target.stat().st_size
    if spec.expected_bytes is not None and actual_bytes != spec.expected_bytes:
        return False, f"size_mismatch(expected={spec.expected_bytes}, actual={actual_bytes})"
    if spec.expected_sha256 is not None:
        if target.suffix.lower() == ".json":
            if not _sha256_text_line_endings_compatible(target, spec.expected_sha256):
                actual_sha = sha256_file(target)
                return False, f"sha256_mismatch(expected={spec.expected_sha256[:12]}..., actual={actual_sha[:12]}...)"
        else:
            actual_sha = sha256_file(target)
            if actual_sha.lower() != spec.expected_sha256.lower():
                return False, f"sha256_mismatch(expected={spec.expected_sha256[:12]}..., actual={actual_sha[:12]}...)"
    return True, f"ok({actual_bytes} bytes)"


def check_manifest_portability(assets_dir: Path) -> list[str]:
    """Ensure bundled JSON manifests never leak host-specific absolute filesystem paths."""
    violations: list[str] = []
    for manifest in sorted(assets_dir.glob("*manifest*.json")):
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for key in ("source_checkpoint", "checkpoint_path", "model_path"):
            val = data.get(key)
            if isinstance(val, str) and (":\\" in val or val.startswith("/")):
                violations.append(f"{manifest.name}:{key}={val}")
    return violations


def download_asset(assets_dir: Path, spec: AssetSpec, base_url: str) -> None:
    assets_dir.mkdir(parents=True, exist_ok=True)
    url = f"{base_url.rstrip('/')}/{spec.name}"
    target = assets_dir / spec.name
    tmp = assets_dir / f"{spec.name}.download.tmp"
    print(f"[fetch] downloading {spec.name} from {url} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Lightweight-SRT-AssetFetcher/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as response, tmp.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        ok, reason = verify_asset(assets_dir, AssetSpec(tmp.name, spec.expected_bytes, spec.expected_sha256, spec.manifest_name))
        if not ok:
            raise RuntimeError(f"Downloaded asset failed verification ({spec.name}): {reason}")
        tmp.replace(target)
        print(f"[fetch] verified {spec.name}", flush=True)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def run_check(
    assets_dir: Path = DEFAULT_ASSETS_DIR,
    *,
    download: bool = False,
    base_url: str = DEFAULT_HF_BASE_URL,
    specs: Iterable[AssetSpec] | None = None,
) -> int:
    resolved_specs = list(specs) if specs is not None else load_asset_specs(assets_dir)
    if not resolved_specs:
        print(f"[error] no manifests found in {assets_dir}", file=sys.stderr)
        return 1

    portability_issues = check_manifest_portability(assets_dir)
    for issue in portability_issues:
        print(f"[error] non-portable manifest path: {issue}", file=sys.stderr)

    failures = 0
    for spec in resolved_specs:
        ok, status = verify_asset(assets_dir, spec)
        if not ok and download:
            try:
                download_asset(assets_dir, spec, base_url)
                ok, status = verify_asset(assets_dir, spec)
            except Exception as exc:
                ok = False
                status = f"download_failed({exc})"
        marker = "OK" if ok else "FAIL"
        print(f"[{marker}] {spec.name}: {status} (manifest={spec.manifest_name})")
        if not ok:
            failures += 1

    return 0 if failures == 0 and not portability_issues else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    parser.add_argument("--base-url", type=str, default=DEFAULT_HF_BASE_URL)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing or mismatched assets from Hugging Face mirror.",
    )
    args = parser.parse_args(argv)
    return run_check(args.assets_dir, download=args.download, base_url=args.base_url)


if __name__ == "__main__":
    raise SystemExit(main())
