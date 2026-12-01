from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.student_model.bn_recalibration import (
    parameter_state_sha256,
    recalibrate_batchnorm_stats,
)
from src.student_model.tools.trajectory_soup import (
    blend_trajectory_state_dicts,
    discover_top_trajectory_epochs,
    extract_eval_state_dict,
    verify_same_trajectory,
)
from scripts.evaluation.run_trajectory_soup import (
    build_candidate_soup_recipes,
    evaluate_cached_dev_logits,
)


class TinyBNNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(4, 4, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm1d(4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class TinyStudentBNModel(nn.Module):
    supports_output_lengths = True

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(3, 4, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(4)
        self.drop = nn.Dropout(p=0.4)
        self.head = nn.Linear(4, 8)

    def forward(
        self,
        joints: torch.Tensor,
        bones: torch.Tensor,
        motion: torch.Tensor,
        output_lengths: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # joints arrives from prepare_evaluation_input as [B, 3, T, V, M]
        x = joints.mean(dim=(-1, -2))  # [B, 3, T]
        x = self.bn(self.conv(x))
        x = self.drop(x)
        return {"ctc_logits": self.head(x.permute(0, 2, 1))}


def _base_metadata(**overrides) -> dict:
    meta = {
        "seed": 123,
        "skeleton_layout": "holistic77",
        "encoder_arch": "stgcn",
        "sequence_head": "transformer",
        "seq_layers": 3,
        "holistic_context_head": "geom_asym",
        "load_hand42_model_checkpoint": "work_dir/CSL/local_gloss_20261113/local/best_model_by_dev_wer.pt",
        "load_model_checkpoint": None,
    }
    meta.update(overrides)
    return meta


def test_verify_same_trajectory_accepts_matching_lineage_and_rejects_mismatches() -> None:
    ck_ep12 = {"epoch": 12, "run_metadata": _base_metadata()}
    ck_ep14 = {"epoch": 14, "run_metadata": _base_metadata()}
    verify_same_trajectory([ck_ep12, ck_ep14])

    with pytest.raises(ValueError):
        verify_same_trajectory([ck_ep12])

    with pytest.raises(ValueError, match="same training trajectory"):
        verify_same_trajectory([ck_ep12, {"epoch": 14, "run_metadata": {}}])

    with pytest.raises(ValueError, match="same training trajectory"):
        verify_same_trajectory([ck_ep12, {"epoch": 14}])

    # Different seed
    with pytest.raises(ValueError, match="same training trajectory"):
        verify_same_trajectory([ck_ep12, {"run_metadata": _base_metadata(seed=42)}])

    # Different sequence_head
    with pytest.raises(ValueError, match="same training trajectory"):
        verify_same_trajectory([ck_ep12, {"run_metadata": _base_metadata(sequence_head="bilstm")}])

    # Different load_hand42_model_checkpoint lineage
    with pytest.raises(ValueError, match="same training trajectory"):
        verify_same_trajectory(
            [
                ck_ep12,
                {
                    "run_metadata": _base_metadata(
                        load_hand42_model_checkpoint="work_dir/CSL/e2_bilstm/best_model_by_dev_wer.pt"
                    )
                },
            ]
        )

    # Different load_model_checkpoint lineage
    with pytest.raises(ValueError, match="same training trajectory"):
        verify_same_trajectory(
            [
                ck_ep12,
                {"run_metadata": _base_metadata(load_model_checkpoint="work_dir/CSL/other/best.pt")},
            ]
        )


def test_extract_eval_state_dict_prefers_ema_and_strips_module_prefix() -> None:
    ckpt_with_ema = {
        "model_state_dict": {"module.conv.weight": torch.tensor([1.0, 2.0])},
        "ema_state_dict": {
            "decay": 0.998,
            "module_state_dict": {"module.conv.weight": torch.tensor([5.0, 6.0])},
        },
    }
    got = extract_eval_state_dict(ckpt_with_ema)
    assert list(got.keys()) == ["conv.weight"]
    assert torch.equal(got["conv.weight"], torch.tensor([5.0, 6.0]))

    ckpt_no_ema = {"model_state_dict": {"module.conv.weight": torch.tensor([3.0, 4.0])}}
    got_fallback = extract_eval_state_dict(ckpt_no_ema)
    assert torch.equal(got_fallback["conv.weight"], torch.tensor([3.0, 4.0]))


def test_blend_trajectory_state_dicts_averages_fp64_and_preserves_int_buffers() -> None:
    m1, m2 = TinyBNNet(), TinyBNNet()
    with torch.no_grad():
        for p in m1.parameters():
            p.fill_(1.0)
        for p in m2.parameters():
            p.fill_(3.0)
        m1.bn.num_batches_tracked.fill_(120)
        m2.bn.num_batches_tracked.fill_(180)

    blended = blend_trajectory_state_dicts(
        [m1.state_dict(), m2.state_dict()],
        weights=[0.25, 0.75],
    )
    assert torch.allclose(blended["conv.weight"], torch.full_like(blended["conv.weight"], 2.5))
    assert blended["bn.num_batches_tracked"].dtype == torch.int64
    assert int(blended["bn.num_batches_tracked"].item()) in (120, 180)

    # Verify rank-weighted [5, 4, 3, 2, 1] normalization and FP64 precision
    sds = []
    for idx in range(5):
        val = 1000.0 + float(idx) * 1e-4
        sds.append({"w": torch.tensor([val], dtype=torch.float32), "step": torch.tensor(idx + 1, dtype=torch.int64)})
    rank_weights = [5.0, 4.0, 3.0, 2.0, 1.0]
    got_rank = blend_trajectory_state_dicts(sds, weights=rank_weights)
    expected_fp64 = sum(w * float(sd["w"].item()) for w, sd in zip(rank_weights, sds)) / sum(rank_weights)
    assert got_rank["w"].dtype == torch.float32
    assert torch.allclose(got_rank["w"], torch.tensor([expected_fp64], dtype=torch.float32), atol=1e-7)
    assert got_rank["step"].dtype == torch.int64


def test_discover_top_trajectory_epochs_filters_min_epoch_and_tie_breaks_by_higher_epoch(tmp_path: Path) -> None:
    # Epoch 5 has very low WER (34.0) but is < min_epoch=8 -> must be excluded
    epoch_specs = [
        (5, 2.9000, 34.00),
        (8, 2.4235, 36.82),
        (10, 2.1115, 36.08),
        (11, 1.9635, 36.15),
        (12, 1.8581, 35.91),
        (13, 1.7609, 36.00),
        (14, 1.6541, 35.90),
        (16, 1.5009, 35.91),  # Ties with epoch 12 -> epoch 16 must rank ahead of epoch 12
    ]
    for ep, loss, wer in epoch_specs:
        (tmp_path / f"epoch_{ep}_loss_{loss:.4f}.pt").write_bytes(b"stub")
        (tmp_path / f"dev_metrics_epoch_{ep}.json").write_text(
            json.dumps({"epoch": ep, "ctc": {"wer": wer}}),
            encoding="utf-8",
        )
    # Orphan checkpoint without metrics and orphan metrics without checkpoint -> ignored
    (tmp_path / "epoch_15_loss_1.5786.pt").write_bytes(b"stub")
    (tmp_path / "dev_metrics_epoch_17.json").write_text(
        json.dumps({"epoch": 17, "ctc": {"wer": 35.50}}),
        encoding="utf-8",
    )

    top5 = discover_top_trajectory_epochs(tmp_path, top_k=5, min_epoch=8)
    assert [r["epoch"] for r in top5] == [14, 16, 12, 13, 10]
    assert [r["dev_wer"] for r in top5] == [35.90, 35.91, 35.91, 36.00, 36.08]
    assert all(isinstance(r["ckpt_path"], Path) and r["ckpt_path"].is_file() for r in top5)


def test_end_to_end_tiny_soup_with_bn_recalibration_preserves_params_and_refreshes_bn() -> None:
    m_a = TinyStudentBNModel().eval()
    m_b = TinyStudentBNModel().eval()
    with torch.no_grad():
        m_a.conv.weight.copy_(torch.eye(4, 3).unsqueeze(-1) * 1.0)
        m_b.conv.weight.copy_(torch.eye(4, 3).unsqueeze(-1) * 3.0)
        m_a.bn.weight.fill_(1.0)
        m_b.bn.weight.fill_(1.0)
        m_a.bn.bias.zero_()
        m_b.bn.bias.zero_()
        # Deliberately stale / drifted BN running stats prior to soup recalibration
        m_a.bn.running_mean.fill_(-50.0)
        m_b.bn.running_mean.fill_(120.0)
        m_a.bn.running_var.fill_(9.0)
        m_b.bn.running_var.fill_(25.0)

    ck_a = {
        "epoch": 12,
        "model_state_dict": m_a.state_dict(),
        "ema_state_dict": {"decay": 0.998, "module_state_dict": m_a.state_dict()},
        "run_metadata": _base_metadata(skeleton_layout="hand42"),
    }
    ck_b = {
        "epoch": 14,
        "model_state_dict": m_b.state_dict(),
        "ema_state_dict": {"decay": 0.998, "module_state_dict": m_b.state_dict()},
        "run_metadata": _base_metadata(skeleton_layout="hand42"),
    }

    verify_same_trajectory([ck_a, ck_b])
    blended_sd = blend_trajectory_state_dicts(
        [extract_eval_state_dict(ck_a), extract_eval_state_dict(ck_b)],
        weights=[0.5, 0.5],
    )

    soup_model = TinyStudentBNModel().eval()
    soup_model.load_state_dict(blended_sd, strict=True)
    # Blended conv weight is 2.0 * I_{4x3}; stale blended running_mean is 35.0
    assert torch.allclose(soup_model.bn.running_mean, torch.full((4,), 35.0))
    sha_before = parameter_state_sha256(soup_model)

    # Unpadded batch_size=1 clean clips: joints values 1.0 (8 frames) and 3.0 (8 frames)
    # Blended conv maps channel c in {0,1,2} -> 2.0 * joints[c], channel 3 -> 0.0
    # Across equal-length clips with joints=1.0 and joints=3.0, conv outputs are 2.0 and 6.0 -> mean 4.0 for c=0..2, 0.0 for c=3
    clip1 = torch.full((1, 3, 8, 42, 1), 1.0)
    clip2 = torch.full((1, 3, 8, 42, 1), 3.0)
    clean_loader = [
        {
            "joints": clip1,
            "bones": clip1,
            "motion": clip1,
            "input_lengths": torch.tensor([8]),
            "gloss_ids": torch.tensor([[4]]),
            "gloss_lengths": torch.tensor([1]),
        },
        {
            "joints": clip2,
            "bones": clip2,
            "motion": clip2,
            "input_lengths": torch.tensor([8]),
            "gloss_ids": torch.tensor([[5]]),
            "gloss_lengths": torch.tensor([1]),
        },
    ]

    bn_report = recalibrate_batchnorm_stats(
        soup_model,
        clean_loader,
        torch.device("cpu"),
        skeleton_layout="hand42",
    )
    assert bn_report["num_samples"] == 2
    assert parameter_state_sha256(soup_model) == sha_before
    assert not soup_model.training
    assert not soup_model.bn.training
    assert torch.allclose(soup_model.bn.running_mean, torch.tensor([4.0, 4.0, 4.0, 0.0]), atol=1e-5)
    assert torch.isfinite(soup_model.bn.running_var).all()


def test_build_candidate_soup_recipes_and_strict_2fold_oof() -> None:
    top5 = [{"epoch": ep, "ckpt_path": Path(f"ep_{ep}.pt"), "dev_wer": 35.9 + i * 0.05} for i, ep in enumerate([14, 12, 16, 13, 10])]
    recipes = build_candidate_soup_recipes(top5)
    assert [r["name"] for r in recipes] == [
        "top2_uniform",
        "top3_uniform",
        "top5_uniform",
        "top5_rank_weighted",
    ]
    assert recipes[3]["weights"] == [5.0, 4.0, 3.0, 2.0, 1.0]
    assert [r["epoch"] for r in recipes[0]["records"]] == [14, 12]

    # Synthetic 4-sentence cached Dev logits with blank_id=2004 (2005 classes)
    cached_dev = []
    for idx, tok in enumerate([5, 6, 7, 8]):
        logits = torch.full((4, 2005), -10.0, dtype=torch.float32)
        logits[0, tok] = 6.0
        logits[1, 2004] = 6.0
        logits[2, tok + 1] = 3.2
        logits[2, 2004] = 3.35  # Near decision boundary controlled by blank_bias
        logits[3, 2004] = 6.0
        cached_dev.append(
            {
                "vid": f"S{idx:04d}",
                "logits": logits,
                "ref_ids": [tok, tok + 1],
                "input_len": 16,
            }
        )
    id_to_gloss = {i: f"G{i}" for i in range(2005)}
    res = evaluate_cached_dev_logits(
        cached_dev,
        id_to_gloss,
        beam_width=4,
        token_top_k=6,
        allowed_token_ids={4, 5, 6, 7, 8, 9, 10},
    )
    assert res["oof_2fold"]["summary"]["num_sentences"] == 4
    assert len(res["calibration_grid_12pt"]) == 12
    # Negative blank_bias (-0.30) suppresses blank at frame 2 so [tok, tok+1] is emitted cleanly -> 0% WER
    assert res["fixed_1p8_m0p3"]["summary"]["errors"] == 0
    assert res["oof_2fold"]["summary"]["errors"] == 0

