#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Unit tests for Stage D7 training queue, 2-stage nested OOF, ONNX exporter, and frozen test runner."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest


def _parse_flag_map(cmd: list[str]) -> dict[str, str | bool]:
    """Convert a CLI token list into a flag->value mapping for assertions."""
    flags: dict[str, str | bool] = {}
    i = 0
    while i < len(cmd):
        tok = cmd[i]
        if tok.startswith("--"):
            if i + 1 < len(cmd) and not cmd[i + 1].startswith("--"):
                flags[tok] = cmd[i + 1]
                i += 2
            else:
                flags[tok] = True
                i += 1
        else:
            i += 1
    return flags


def test_build_stage_d7_cmd_cli_contract_and_no_forbidden_flags(tmp_path: Path):
    from scripts.train.run_stage_d7_queue import build_stage_d7_cmd

    work_dir = tmp_path / "d7_work"
    cmd = build_stage_d7_cmd(work_dir)
    flags = _parse_flag_map(cmd)

    # Architecture & layout
    assert flags["--skeleton_layout"] == "holistic77"
    assert str(flags["--skeleton_dir"]).replace("\\", "/").endswith("processed/csl_daily/skeletons77")
    assert flags["--encoder_arch"] == "stgcn"
    assert flags["--holistic_parts"] == "hands"
    assert flags["--holistic_context_head"] == "geom_asym_gated"
    assert flags["--holistic_context_dropout"] == "0.20"
    assert flags["--sequence_head"] == "conformer_v2"
    assert flags["--seq_hidden"] == "256"
    assert flags["--seq_layers"] == "3"
    assert flags["--seq_dropout"] == "0.25"
    assert flags["--encoder_dropout"] == "0.12"

    # Optimizer & laptop low-RAM / VRAM discipline
    assert flags["--optimizer"] == "adamw"
    assert flags["--lr"] == "5e-4"
    assert flags["--encoder_lr_scale"] == "0.2"
    assert flags["--anchor_lr_scale"] == "0.5"
    assert flags["--adapter_lr_scale"] == "0.4"
    assert flags["--sequence_head_lr_scale"] == "2.0"
    assert flags["--weight_decay"] == "1.5e-2"
    assert flags["--batch_size"] == "2"
    assert flags["--accumulation_steps"] == "16"
    assert flags["--num_workers"] == "0"
    assert flags["--cache_limit"] == "0"
    assert flags["--torch_threads"] == "1"
    assert flags["--cuda_memory_fraction"] == "0.75"
    assert flags["--fp16"] is True
    assert flags["--amp_init_scale"] == "1024.0"
    assert flags["--require_cuda"] is True

    # Multi-task & Omni-Teacher KD flags
    assert flags["--ctc_normalization"] == "token"
    assert flags["--lr_scheduler"] == "cosine"
    assert flags["--warmup_epochs"] == "2"
    assert flags["--min_lr"] == "1e-6"
    assert flags["--ema_decay"] == "0.998"
    assert flags["--ema_bn_decay"] == "0.99"
    assert flags["--conv_ctc_weight"] == "1.0"
    assert flags["--va_weight"] == "0.15"
    assert flags["--va_final_weight"] == "0.02"
    assert flags["--va_temperature"] == "8.0"
    assert flags["--aux_aed_weight"] == "0.20"
    assert flags["--aux_aed_layers"] == "2"
    assert flags["--aux_aed_label_smoothing"] == "0.1"
    assert flags["--aux_aed_r2l_weight"] == "0.3"
    assert flags["--local_gloss_weight"] == "0.08"
    assert flags["--local_gloss_min_confidence"] == "0.3"
    assert flags["--local_gloss_freq_power"] == "0.35"
    assert flags["--concat_augment_probability"] == "0.20"
    assert flags["--concat_bridge_frames"] == "4"
    assert flags["--concat_max_frames"] == "320"
    assert flags["--kd_type"] == "ctc_sequence"
    assert str(flags["--sequence_kd_cache"]).replace("\\", "/").endswith(
        "processed/csl_daily/omni_sequence_train_d7/sequence_cache.json"
    )
    assert flags["--fused_kd_weight"] == "0.35"
    assert str(flags["--feat_kd_cache_root"]).replace("\\", "/").endswith(
        "processed/csl_daily/omni_teacher_d7_fp16"
    )
    assert flags["--feat_kd_weight"] == "0.45"
    assert flags["--teacher_feature_dim"] == "1536"
    assert flags["--hybrid_window_kd_weight"] == "0.25"
    assert flags["--kd_window_radius"] == "1"
    assert flags["--kd_blank_frame_weight"] == "0.05"
    assert flags["--kd_temperature"] == "2.0"

    # Training budget & initialization
    assert flags["--epochs"] == "26"
    assert flags["--early_stopping_patience"] == "6"
    assert flags["--early_stopping_start_epoch"] == "14"
    assert str(flags["--load_hand42_model_checkpoint"]).replace("\\", "/").endswith(
        "work_dir/CSL/local_gloss_20261113/local/best_model_by_dev_wer.pt"
    )
    assert "--resume_checkpoint" not in flags

    # CRITICAL Task-5 compatibility: forbidden flags must NEVER be present with ctc_sequence
    for forbidden in (
        "--teacher_cache_root",
        "--fused_teacher_cache_root",
        "--hand_teacher_cache_root",
        "--kd_weight",
        "--hand_kd_weight",
        "--aux_ctc_weight",
        "--ce_weight",
    ):
        assert forbidden not in flags, f"Forbidden flag {forbidden} found in Stage D7 command"

    # Smoke mode overrides
    smoke_flags = _parse_flag_map(build_stage_d7_cmd(work_dir, smoke=True))
    assert smoke_flags["--epochs"] == "1"
    assert smoke_flags["--max_train_batches"] == "32"
    assert smoke_flags["--warmup_epochs"] == "0"
    assert "--early_stopping_patience" not in smoke_flags

    # Resume mode replaces hand42 init with resume_checkpoint
    ckpt = tmp_path / "epoch_5_loss_1.2345.pt"
    resume_flags = _parse_flag_map(build_stage_d7_cmd(work_dir, resume_ckpt=ckpt))
    assert resume_flags["--resume_checkpoint"] == str(ckpt)
    assert "--load_hand42_model_checkpoint" not in resume_flags


def test_two_stage_nested_oof_is_zero_leakage_and_deterministic():
    from scripts.train.run_stage_d7_queue import run_two_stage_nested_oof_from_pool

    n = 20
    refs = [[10, 11, 12, 13] for _ in range(n)]

    # Build a 2-entry pool where:
    # - Entry 0 (T=1.7, b=-0.40) wins pure acoustic on fold0 (even), loses on fold1 (odd).
    # - Entry 1 (T=1.9, b=-0.25) wins pure acoustic on fold1 (odd), loses on fold0 (even).
    # Within each entry, candidate 0 is pure acoustic top-1 (2 errors on its winning fold, 4 on the other),
    # while candidate 1 has HIGHER LM score and 0 errors ONLY when selected via lm_weight=0.15!
    # Also craft a decoy candidate 2 on the NON-winning entry to verify Stage 2 stays strictly locked
    # to each fold's Stage 1 (T*, b*) rather than re-picking (T, b).
    def _make_entry(temp: float, bias: float, good_even: bool) -> dict:
        nbests = []
        nbest_scores = []
        nbest_lens = []
        edit_mats = []
        lm_scores = []
        cand_ref_errs = []
        for i in range(n):
            is_even = (i % 2 == 0)
            wins_fold = is_even if good_even else (not is_even)
            # Candidate 0: top-1 pure acoustic
            # Candidate 1: better with positive lm_weight
            if wins_fold:
                c0_toks = [10, 11, 99, 98]  # 2 errors
                c1_toks = [10, 11, 12, 13]  # 0 errors
                c0_err, c1_err = 2, 0
            else:
                c0_toks = [90, 91, 92, 93]  # 4 errors
                c1_toks = [10, 91, 92, 93]  # 3 errors
                c0_err, c1_err = 4, 3

            nb = [
                {"tokens": c0_toks, "score": -1.0},
                {"tokens": c1_toks, "score": -1.5},
            ]
            # LM strongly favors c1 (-2.0) over c0 (-12.0): diff=+10.0, so at lmw=0.10 -> +1.0 > 0.5 acoustic gap
            lms = [-12.0, -2.0]
            # Edit distance matrix between c0 and c1
            dist = sum(a != b for a, b in zip(c0_toks, c1_toks))
            emat = [[0, dist], [dist, 0]]

            nbests.append(nb)
            nbest_scores.append([-1.0, -1.5])
            nbest_lens.append([4, 4])
            edit_mats.append(emat)
            lm_scores.append(lms)
            cand_ref_errs.append([c0_err, c1_err])

        return {
            "temperature": temp,
            "blank_bias": bias,
            "nbests": nbests,
            "nbest_scores": nbest_scores,
            "nbest_lens": nbest_lens,
            "edit_mats": edit_mats,
            "lm_scores": lm_scores,
            "cand_ref_errs": cand_ref_errs,
        }

    pool = [
        _make_entry(1.7, -0.40, good_even=True),
        _make_entry(1.9, -0.25, good_even=False),
    ]

    res1 = run_two_stage_nested_oof_from_pool(
        pool,
        refs,
        lm_weights=(0.0, 0.05, 0.10, 0.15),
        word_bonuses=(0.0, 0.2),
        posterior_scales=(0.0, 0.5),
    )
    res2 = run_two_stage_nested_oof_from_pool(
        pool,
        refs,
        lm_weights=(0.0, 0.05, 0.10, 0.15),
        word_bonuses=(0.0, 0.2),
        posterior_scales=(0.0, 0.5),
    )

    # Determinism
    assert res1 == res2

    # Stage 1 (Tier A): fold0 selects entry 0 (1.7, -0.40) -> evaluates on fold1 (10 * 4 = 40 errs)
    #                   fold1 selects entry 1 (1.9, -0.25) -> evaluates on fold0 (10 * 4 = 40 errs)
    t_a = res1["tier_a_pure_acoustic"]
    assert t_a["fold0_fit_for_fold1"]["temperature"] == 1.7
    assert t_a["fold0_fit_for_fold1"]["blank_bias"] == -0.40
    assert t_a["fold1_fit_for_fold0"]["temperature"] == 1.9
    assert t_a["fold1_fit_for_fold0"]["blank_bias"] == -0.25
    assert t_a["oof_errors"] == 80  # Strictly out-of-fold (zero leakage: in-fold would have been 40!)

    # Stage 2 (Tier B & C): strictly locked to Stage 1's (T*, b*) per fold!
    for tier_key in ("tier_b_pocket_lm_map", "tier_c_pocket_lm_mbr"):
        tier = res1[tier_key]
        assert tier["fold0_fit_for_fold1"]["temperature"] == 1.7
        assert tier["fold0_fit_for_fold1"]["blank_bias"] == -0.40
        assert tier["fold1_fit_for_fold0"]["temperature"] == 1.9
        assert tier["fold1_fit_for_fold0"]["blank_bias"] == -0.25
        # With LM favoring c1, out-of-fold errors drop from 4/sent to 3/sent => 60 errs total
        assert tier["oof_errors"] == 60
        assert tier["oof_errors"] == (
            tier["fold0_fit_for_fold1"]["eval_errors"] + tier["fold1_fit_for_fold0"]["eval_errors"]
        )

    # Consensus frozen configs populated cleanly
    assert res1["frozen_acoustic_config"]["temperature"] == pytest.approx(1.8)
    assert res1["frozen_acoustic_config"]["blank_bias"] == pytest.approx(-0.325)
    assert res1["frozen_pocket_lm_config"]["lm_weight"] > 0.0


def test_frozen_test_runner_refuses_without_confirmation_or_existing_output_dir(tmp_path: Path):
    from scripts.evaluation.run_stage_d7_frozen_test import validate_frozen_test_guards

    oof_path = tmp_path / "nested_oof_summary.json"
    fake_ckpt = tmp_path / "d7_soup.pt"
    fake_lm = tmp_path / "gloss_lm_fp16.onnx"
    fake_lm_manifest = tmp_path / "gloss_lm_onnx_manifest.json"
    fake_ckpt.write_bytes(b"ckpt")
    fake_lm.write_bytes(b"onnx")
    fake_lm_manifest.write_text(json.dumps({"bos_id": 2005, "eos_id": 2006, "pad_id": 0, "max_len": 128}), encoding="utf-8")
    oof_path.write_text(
        json.dumps(
            {
                "winning_checkpoint": str(fake_ckpt),
                "frozen_acoustic_config": {
                    "temperature": 1.8,
                    "blank_bias": -0.35,
                    "beam_width": 16,
                    "token_top_k": 12,
                },
                "frozen_pocket_lm_config": {
                    "temperature": 1.8,
                    "blank_bias": -0.35,
                    "beam_width": 16,
                    "nbest_size": 16,
                    "token_top_k": 12,
                    "lm_weight": 0.10,
                    "word_bonus": 0.2,
                    "posterior_scale": 0.5,
                },
            }
        ),
        encoding="utf-8",
    )

    fresh_out = tmp_path / "blind_test_out"

    # 1. Refuses without --confirm-single-blind-test
    with pytest.raises(RuntimeError, match="confirm-single-blind-test"):
        validate_frozen_test_guards(
            confirm_single_blind_test=False,
            oof_summary_path=oof_path,
            output_dir=fresh_out,
            d7_checkpoint=fake_ckpt,
            lm_onnx=fake_lm,
            lm_manifest=fake_lm_manifest,
        )

    # 2. Refuses if output_dir already exists (prevents repeated test tuning!)
    existing_out = tmp_path / "already_exists"
    existing_out.mkdir()
    with pytest.raises(FileExistsError, match="existing"):
        validate_frozen_test_guards(
            confirm_single_blind_test=True,
            oof_summary_path=oof_path,
            output_dir=existing_out,
            d7_checkpoint=fake_ckpt,
            lm_onnx=fake_lm,
            lm_manifest=fake_lm_manifest,
        )

    # 3. Refuses if oof_summary does not exist
    with pytest.raises(FileNotFoundError, match="oof"):
        validate_frozen_test_guards(
            confirm_single_blind_test=True,
            oof_summary_path=tmp_path / "missing_oof.json",
            output_dir=fresh_out,
            d7_checkpoint=fake_ckpt,
            lm_onnx=fake_lm,
            lm_manifest=fake_lm_manifest,
        )

    # 4. CLI main() also fails closed without --confirm-single-blind-test or on existing output_dir
    from scripts.evaluation.run_stage_d7_frozen_test import main as frozen_test_main

    with pytest.raises(RuntimeError, match="confirm-single-blind-test"):
        frozen_test_main(
            [
                "--oof-summary", str(oof_path),
                "--output-dir", str(fresh_out),
                "--d7-checkpoint", str(fake_ckpt),
                "--lm-onnx", str(fake_lm),
                "--lm-manifest", str(fake_lm_manifest),
            ]
        )

    with pytest.raises(FileExistsError, match="existing"):
        frozen_test_main(
            [
                "--confirm-single-blind-test",
                "--oof-summary", str(oof_path),
                "--output-dir", str(existing_out),
                "--d7-checkpoint", str(fake_ckpt),
                "--lm-onnx", str(fake_lm),
                "--lm-manifest", str(fake_lm_manifest),
            ]
        )

    # 5. Passes when all guardrails are satisfied
    oof_data, resolved_ckpt = validate_frozen_test_guards(
        confirm_single_blind_test=True,
        oof_summary_path=oof_path,
        output_dir=fresh_out,
        d7_checkpoint=None,
        lm_onnx=fake_lm,
        lm_manifest=fake_lm_manifest,
    )
    assert resolved_ckpt == fake_ckpt.resolve()
    assert oof_data["frozen_acoustic_config"]["temperature"] == 1.8


def test_export_d5_onnx_parameterized_signature_and_soup_cmd(tmp_path: Path):
    from scripts.deploy.export_onnx_models import export_d5_onnx
    from scripts.train.run_stage_d7_queue import build_stage_d7_soup_cmd

    sig = inspect.signature(export_d5_onnx)
    assert list(sig.parameters.keys()) == [
        "out_dir",
        "checkpoint_path",
        "model_stem",
        "expected_checkpoint_sha256",
        "decoder_cfg",
    ]
    assert sig.parameters["checkpoint_path"].default is None
    assert sig.parameters["model_stem"].default == "csl_daily_holistic77_conformer3_v2"
    assert sig.parameters["expected_checkpoint_sha256"].default is None
    assert sig.parameters["decoder_cfg"].default is None

    soup_cmd = build_stage_d7_soup_cmd(tmp_path / "d7_dir", tmp_path / "soup_dir")
    soup_flags = _parse_flag_map(soup_cmd)
    assert soup_flags["--top-k"] == "5"
    assert soup_flags["--min-epoch"] == "10"
    assert soup_flags["--bn-mode"] == "ema_bn"

