import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.common import sequence_kd_cache as seq_cache
from src.common import teacher_cache
from scripts.feature_extraction.build_omni_teacher_cache import (
    align_sequence_2d,
    build_omni_teacher_cache,
    fuse_multi_teacher_features,
    fuse_multi_teacher_frame_logprobs,
    fuse_omni_sample_logprobs,
    fuse_pure_skeleton_logprobs,
    normalize_pure_skeleton_features,
    temporal_shift_lse_logprobs,
    temporal_smooth3_lse_logprobs,
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def test_fuse_multi_teacher_frame_logprobs_aligns_off_by_one_and_normalizes():
    rng = np.random.default_rng(42)
    d6_logits = rng.standard_normal((25, 2005)).astype(np.float32)
    mska_logits = rng.standard_normal((25, 2005)).astype(np.float32)
    sfs_logits = rng.standard_normal((26, 2005)).astype(np.float32)

    # Also test masked special tokens like real MSKA/SlowFastSign (-10000.0)
    mska_logits[:, :4] = -10000.0
    sfs_logits[:, :4] = -10000.0

    fused = fuse_multi_teacher_frame_logprobs(
        target_len=25,
        sources=[
            (d6_logits, 1.0, 0.40),
            (mska_logits, 1.5, 0.30),
            (sfs_logits, 1.5, 0.30),
        ],
    )
    assert fused.shape == (25, 2005)
    assert fused.dtype == np.float32
    assert np.isfinite(fused).all()
    assert np.isfinite(fused.astype(np.float16)).all()
    probs = torch.from_numpy(fused).float().exp().sum(dim=-1)
    assert torch.allclose(probs, torch.ones(25), atol=1e-4)

    # Direct alignment helper sanity check
    aligned = align_sequence_2d(sfs_logits, 25)
    assert aligned.shape == (25, 2005)
    assert np.isfinite(aligned).all()

    # Cross-modal temporal spike alignment + blank calibration preserves normalized log-probs
    omni = fuse_omni_sample_logprobs(25, d6_logits, mska_logits, sfs_logits)
    assert omni.shape == (25, 2005)
    assert np.isfinite(omni).all()
    assert np.isfinite(omni.astype(np.float16)).all()
    omni_probs = torch.from_numpy(omni).float().exp().sum(dim=-1)
    assert torch.allclose(omni_probs, torch.ones(25), atol=1e-4)

    lp_sample = torch.log_softmax(torch.from_numpy(d6_logits), dim=-1).numpy()
    shifted = temporal_shift_lse_logprobs(lp_sample, shift=0.5)
    smoothed = temporal_smooth3_lse_logprobs(lp_sample, side_weight=0.15)
    assert torch.allclose(torch.from_numpy(shifted).exp().sum(dim=-1), torch.ones(25), atol=1e-4)
    assert torch.allclose(torch.from_numpy(smoothed).exp().sum(dim=-1), torch.ones(25), atol=1e-4)


def test_fuse_multi_teacher_features_l2_normalizes_and_concatenates_1536():
    rng = np.random.default_rng(123)
    mska_feat = (rng.standard_normal((25, 512)) * 5.0).astype(np.float32)
    sfs_feat = (rng.standard_normal((26, 1024)) * 0.2).astype(np.float16)

    fused = fuse_multi_teacher_features(
        target_len=25,
        mska_feat=mska_feat,
        sfs_feat=sfs_feat,
    )
    assert fused.shape == (25, 1536)
    assert fused.dtype == np.float16
    assert np.isfinite(fused).all()

    fused_f32 = torch.from_numpy(fused.astype(np.float32))
    first_norms = fused_f32[:, :512].norm(dim=-1)
    last_norms = fused_f32[:, 512:].norm(dim=-1)
    assert torch.allclose(first_norms, torch.ones(25), atol=1e-2)
    assert torch.allclose(last_norms, torch.ones(25), atol=1e-2)


def _build_tiny_omni_caches(tmp_path: Path):
    index_path = tmp_path / "global_index.json"
    vocab_path = tmp_path / "gloss_vocab.json"
    index_payload = {
        "train1": {"subset": "train", "gloss_ids": [4, 5]},
        "train2": {"subset": "train", "gloss_ids": [5]},
        "dev1": {"subset": "dev", "gloss_ids": [4]},
        "test1": {"subset": "test", "gloss_ids": [5]},
    }
    vocab_payload = {"vocab": {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3, "a": 4, "b": 5}}
    _write_json(index_path, index_payload)
    _write_json(vocab_path, vocab_payload)

    # Create upstream files (MSKA manifest, SFS manifest, and 6 D6 checkpoints)
    upstream_dir = tmp_path / "upstream"
    upstream_dir.mkdir()
    upstream_sources = []
    for name in (
        "mska_fused_manifest.json",
        "slowfastsign_manifest.json",
        "d6_d2v2.pt",
        "d6_d5_soup.pt",
        "d6_stage_c.pt",
        "d6_d3.pt",
        "d6_e2.pt",
        "d6_e0.pt",
    ):
        p = upstream_dir / name
        p.write_bytes(f"payload-{name}".encode("utf-8"))
        upstream_sources.append(
            {
                "name": p.stem,
                "kind": "teacher_cache_manifest" if name.endswith(".json") else "d6_student_checkpoint",
                "path": str(p),
                "sha256": teacher_cache.sha256_file(p),
            }
        )

    cache_root = tmp_path / "omni_cache"
    (cache_root / "logits").mkdir(parents=True)
    (cache_root / "features").mkdir(parents=True)
    for sid in ("train1", "train2", "dev1"):
        np.save(cache_root / "logits" / f"{sid}.npy", np.zeros((6, 2005), dtype=np.float16))
        np.save(cache_root / "features" / f"{sid}.npy", np.zeros((6, 1536), dtype=np.float16))

    manifest = {
        "schema_version": 2,
        "status": "complete",
        "subset": "train_dev",
        "output_branch": "omni-d6-mska-sfs-logprob-and-l2feat1536",
        "teacher": {
            "family": "omni-ensemble-kd",
            "gloss_vocab": {"path": str(vocab_path), "sha256": teacher_cache.sha256_file(vocab_path)},
            "upstream_sources": upstream_sources,
        },
        "dataset": {
            "name": "CSL-Daily",
            "global_index": {"path": str(index_path), "sha256": teacher_cache.sha256_file(index_path)},
            "split_counts": {"train": 2, "dev": 1, "test": 0},
            "total_count": 3,
            "test_split_excluded": True,
        },
        "output": {
            "num_classes": 2005,
            "blank_id": 2004,
            "feature_dim": 1536,
            "logits_layout": "student-already-mapped",
        },
        "sample_count": 3,
        "sample_ids": ["train1", "train2", "dev1"],
    }
    manifest_path = cache_root / "manifest.json"
    _write_json(manifest_path, manifest)

    gate = {
        "gate_type": "full-dev-quality",
        "manifest_sha256": teacher_cache.manifest_sha256(manifest_path),
        "passed": True,
        "training_eligible": True,
        "cache_subset": "train_dev",
        "teacher_family": "omni-ensemble-kd",
        "checks": {
            "beam_wer": True,
            "exact_time_alignment": True,
            "test_split_excluded": True,
        },
        "metrics": {
            "dev_sample_count": 1,
            "train_sample_count": 2,
            "test_sample_count": 0,
            "beam_wer": 23.5,
            "exact_time_alignment": True,
            "time_alignment_mismatches": 0,
        },
    }
    gate_path = cache_root / "quality_gate.json"
    _write_json(gate_path, gate)

    # Sequence KD cache v2
    seq_dir = tmp_path / "omni_seq"
    sources_dir = seq_dir / "sources"
    sources_dir.mkdir(parents=True)
    pinned_manifest = sources_dir / "teacher_manifest.json"
    pinned_gate = sources_dir / "teacher_quality_gate.json"
    pinned_manifest.write_bytes(manifest_path.read_bytes())
    pinned_gate.write_bytes(gate_path.read_bytes())

    pinned_sources = {
        "teacher_manifest": {
            "path": "sources/teacher_manifest.json",
            "sha256": teacher_cache.sha256_file(pinned_manifest),
        },
        "teacher_quality_gate": {
            "path": "sources/teacher_quality_gate.json",
            "sha256": teacher_cache.sha256_file(pinned_gate),
        },
    }
    for extra in ("builder", "sequence_cache_code", "decoder", "teacher_cache_code"):
        f = sources_dir / f"{extra}.py"
        f.write_text(f"# {extra}\n", encoding="utf-8")
        pinned_sources[extra] = {
            "path": f"sources/{extra}.py",
            "sha256": teacher_cache.sha256_file(f),
        }

    seq_payload = {
        "schema_version": 2,
        "status": "complete",
        "subset": "train",
        "partial": False,
        "training_eligible": True,
        "identity": {
            "teacher_family": "omni-ensemble-kd",
            "index_sha256": teacher_cache.sha256_file(index_path),
            "vocab_sha256": teacher_cache.sha256_file(vocab_path),
            "teacher_manifest_sha256": pinned_sources["teacher_manifest"]["sha256"],
            "teacher_quality_gate_sha256": pinned_sources["teacher_quality_gate"]["sha256"],
            "num_classes": 2005,
            "blank_id": 2004,
            "logits_layout": "student-already-mapped",
            "sources": pinned_sources,
        },
        "records": {
            "train1": {
                "hypotheses": [[4, 5], [4]],
                "teacher_log_probs": [-1.2, -2.5],
                "reference_ids": [4, 5],
            },
            "train2": {
                "hypotheses": [[5]],
                "teacher_log_probs": [-0.4],
                "reference_ids": [5],
            },
        },
    }
    seq_path = seq_dir / "sequence_cache.json"
    _write_json(seq_path, seq_payload)

    return {
        "cache_root": cache_root,
        "manifest_path": manifest_path,
        "gate_path": gate_path,
        "seq_path": seq_path,
        "index_path": index_path,
        "vocab_path": vocab_path,
        "upstream_dir": upstream_dir,
    }


def test_validate_cache_for_training_and_sequence_cache_v2_accept_omni_and_reject_test_leakage(
    tmp_path: Path,
):
    ctx = _build_tiny_omni_caches(tmp_path)

    # 1. Valid omni-ensemble-kd cache passes validate_cache_for_training
    validated = teacher_cache.validate_cache_for_training(
        ctx["cache_root"],
        ["train1", "train2"],
        require_features=True,
        require_logits=True,
    )
    assert validated["manifest"]["teacher"]["family"] == "omni-ensemble-kd"
    assert validated["manifest"]["subset"] == "train_dev"

    # 2. Valid schema_version=2 sequence cache passes load_sequence_kd_cache
    loaded_seq = seq_cache.load_sequence_kd_cache(
        ctx["seq_path"],
        ctx["index_path"],
        ctx["vocab_path"],
        require_complete=True,
        require_canonical=False,
    )
    assert loaded_seq["schema_version"] == 2
    assert set(loaded_seq["records"]) == {"train1", "train2"}

    # 3. Sneaking a test sample ID into sequence_cache.json raises RuntimeError
    bad_seq = json.loads(ctx["seq_path"].read_text(encoding="utf-8"))
    bad_seq["records"]["test1"] = {
        "hypotheses": [[5]],
        "teacher_log_probs": [-0.3],
        "reference_ids": [5],
    }
    bad_seq_path = ctx["seq_path"].parent / "bad_seq.json"
    _write_json(bad_seq_path, bad_seq)
    with pytest.raises(RuntimeError, match="Dev/Test/unknown"):
        seq_cache.load_sequence_kd_cache(
            bad_seq_path,
            ctx["index_path"],
            ctx["vocab_path"],
            require_complete=True,
            require_canonical=False,
        )

    # 4. Sneaking a test sample ID into omni teacher cache manifest raises RuntimeError
    manifest = json.loads(ctx["manifest_path"].read_text(encoding="utf-8"))
    manifest["sample_ids"].append("test1")
    np.save(ctx["cache_root"] / "logits" / "test1.npy", np.zeros((6, 2005), dtype=np.float16))
    np.save(ctx["cache_root"] / "features" / "test1.npy", np.zeros((6, 1536), dtype=np.float16))
    _write_json(ctx["manifest_path"], manifest)
    gate = json.loads(ctx["gate_path"].read_text(encoding="utf-8"))
    gate["manifest_sha256"] = teacher_cache.manifest_sha256(ctx["manifest_path"])
    _write_json(ctx["gate_path"], gate)
    with pytest.raises(RuntimeError, match="test"):
        teacher_cache.validate_cache_for_training(
            ctx["cache_root"],
            ["train1", "train2"],
            require_features=True,
            require_logits=True,
        )

    # Restore valid manifest/gate, then tamper an upstream checkpoint SHA256
    manifest["sample_ids"].remove("test1")
    _write_json(ctx["manifest_path"], manifest)
    gate["manifest_sha256"] = teacher_cache.manifest_sha256(ctx["manifest_path"])
    _write_json(ctx["gate_path"], gate)

    (ctx["upstream_dir"] / "d6_d5_soup.pt").write_bytes(b"tampered-weights")
    with pytest.raises(RuntimeError, match="upstream source SHA256"):
        teacher_cache.validate_cache_for_training(
            ctx["cache_root"],
            ["train1", "train2"],
            require_features=True,
            require_logits=True,
        )


def test_fuse_pure_skeleton_logprobs_and_features_zero_blank_bias_and_512d():
    rng = np.random.default_rng(77)
    d6_logits = rng.standard_normal((25, 2005)).astype(np.float32)
    mska_logits = rng.standard_normal((26, 2005)).astype(np.float32)
    mska_logits[:, :4] = -10000.0

    fused = fuse_pure_skeleton_logprobs(
        25,
        d6_logits,
        mska_logits,
        w_d6=0.35,
        w_mska=0.65,
        t_mska=1.5,
    )
    assert fused.shape == (25, 2005)
    assert fused.dtype == np.float32
    assert np.isfinite(fused).all()
    assert np.isfinite(fused.astype(np.float16)).all()
    probs = torch.from_numpy(fused).float().exp().sum(dim=-1)
    assert torch.allclose(probs, torch.ones(25), atol=1e-4)

    # Exact ProbMix mathematical check: log(0.35 * p_d6 + 0.65 * p_mska(T=1.5)), zero blank bias
    d6_lp = torch.log_softmax(torch.from_numpy(d6_logits), dim=-1)
    mska_aligned = torch.from_numpy(align_sequence_2d(mska_logits, 25))
    mska_lp = torch.log_softmax(mska_aligned / 1.5, dim=-1)
    expected = torch.log_softmax(
        torch.logaddexp(d6_lp + float(np.log(0.35)), mska_lp + float(np.log(0.65))),
        dim=-1,
    ).numpy()
    assert np.allclose(fused, expected, atol=1e-5)

    # Verify ProbMix preserves offset (+-1 frame) non-blank CTC spikes from BOTH teachers
    d6_spike = np.full((10, 2005), -15.0, dtype=np.float32)
    mska_spike = np.full((10, 2005), -15.0, dtype=np.float32)
    d6_spike[:, 2004] = 5.0
    mska_spike[:, 2004] = 5.0
    # D6 fires gloss 10 at t=4; MSKA fires gloss 10 at t=5
    d6_spike[4, 2004] = -5.0
    d6_spike[4, 10] = 5.0
    mska_spike[5, 2004] = -5.0
    mska_spike[5, 10] = 5.0

    probmix_lp = fuse_pure_skeleton_logprobs(10, d6_spike, mska_spike, w_d6=0.35, w_mska=0.65, t_mska=1.0)
    probmix_p = np.exp(probmix_lp)
    assert np.allclose(probmix_p.sum(axis=-1), 1.0, atol=1e-4)
    assert probmix_p[4, 10] == pytest.approx(0.35, abs=0.02)
    assert probmix_p[5, 10] == pytest.approx(0.65, abs=0.02)
    # Contrast with geometric mean which collapses both spikes toward blank
    geom_p = np.exp(
        fuse_multi_teacher_frame_logprobs(
            10, [(d6_spike, 1.0, 0.35), (mska_spike, 1.0, 0.65)]
        )
    )
    assert probmix_p[4, 10] > geom_p[4, 10] * 10.0
    assert probmix_p[5, 10] > geom_p[5, 10] * 1.5

    # Pure-skeleton 512d MSKA features (L2-normalized FP16, zero RGB)
    mska_feat = (rng.standard_normal((26, 512)) * 3.5).astype(np.float32)
    norm_feat = normalize_pure_skeleton_features(25, mska_feat)
    assert norm_feat.shape == (25, 512)
    assert norm_feat.dtype == np.float16
    assert np.isfinite(norm_feat).all()
    norms = torch.from_numpy(norm_feat.astype(np.float32)).norm(dim=-1)
    assert torch.allclose(norms, torch.ones(25), atol=1e-2)

    with pytest.raises(ValueError, match="512-dim"):
        normalize_pure_skeleton_features(25, rng.standard_normal((25, 1024)).astype(np.float32))


def test_pure_skeleton_mode_contract_and_invalid_mode_rejection(tmp_path: Path):
    with pytest.raises(ValueError, match="Unsupported mode"):
        build_omni_teacher_cache(
            output_cache_root=tmp_path / "bad_cache",
            output_seq_dir=tmp_path / "bad_seq",
            mode="rgb_only",
        )

    # Build a tiny pure-skeleton 512d cache (7 upstream sources = MSKA + 6 D6, zero SlowFastSign)
    ctx = _build_tiny_omni_caches(tmp_path)
    for sid in ("train1", "train2", "dev1"):
        np.save(ctx["cache_root"] / "features" / f"{sid}.npy", np.zeros((6, 512), dtype=np.float16))
    manifest = json.loads(ctx["manifest_path"].read_text(encoding="utf-8"))
    manifest["output_branch"] = "pure-skeleton-d6-mska-fused"
    manifest["output"]["feature_dim"] = 512
    manifest["teacher"]["mode"] = "pure_skeleton"
    manifest["teacher"]["upstream_sources"] = [
        src for src in manifest["teacher"]["upstream_sources"] if "slowfastsign" not in src["name"]
    ]
    assert len(manifest["teacher"]["upstream_sources"]) == 7
    _write_json(ctx["manifest_path"], manifest)

    gate = json.loads(ctx["gate_path"].read_text(encoding="utf-8"))
    gate["manifest_sha256"] = teacher_cache.manifest_sha256(ctx["manifest_path"])
    gate["teacher_mode"] = "pure_skeleton"
    gate["metrics"]["beam_wer"] = 27.8
    _write_json(ctx["gate_path"], gate)

    validated = teacher_cache.validate_cache_for_training(
        ctx["cache_root"],
        ["train1", "train2"],
        require_features=True,
        require_logits=True,
    )
    assert validated["manifest"]["output_branch"] == "pure-skeleton-d6-mska-fused"
    assert validated["manifest"]["output"]["feature_dim"] == 512
    assert len(validated["manifest"]["teacher"]["upstream_sources"]) == 7
