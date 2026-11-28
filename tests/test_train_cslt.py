from argparse import Namespace

import pytest
import torch
import torch.nn as nn

from src.student_model.train_cslt import (
    DevWEREarlyStopping,
    build_arg_parser,
    build_optimizer,
    capture_parameter_reference,
    collect_holistic_gate_diagnostics,
    evaluate_holistic_part_ablations,
    iter_hand42_anchor_parameters,
    kd_weight_for_epoch,
    prepare_input,
    relative_parameter_drift,
    select_primary_dev_metrics,
    set_hand42_anchor_trainable,
    set_holistic_part_mode,
    validate_args,
)


class TinyPartStream(nn.Module):
    def __init__(self):
        super().__init__()
        self.hand_net = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
        self.body_net = nn.Linear(2, 2)
        self.face_net = nn.Linear(2, 2)
        self.residual_gates = nn.Parameter(torch.zeros(2))


class TinyHolisticModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.joint_net = TinyPartStream()
        self.encoder.bone_net = TinyPartStream()
        self.encoder.motion_net = TinyPartStream()
        self.temporal_adapter = nn.Sequential(
            nn.Linear(2, 2),
            nn.BatchNorm1d(2),
        )
        self.ctc_head = nn.Linear(2, 3)


def base_args(**overrides):
    values = {
        "kd_weight": 0.0,
        "fused_kd_weight": None,
        "hand_kd_weight": 0.0,
        "kd_final_weight": None,
        "hand_kd_final_weight": None,
        "kd_temperature": 2.0,
        "kd_window_radius": 2,
        "kd_blank_frame_weight": 0.1,
        "kd_gloss_min_confidence": 0.1,
        "teacher_cache_root": None,
        "fused_teacher_cache_root": None,
        "hand_teacher_cache_root": None,
        "ce_weight": 0.0,
        "accumulation_steps": 8,
        "batch_size": 4,
        "epochs": 3,
        "lr": 1e-4,
        "encoder_lr_scale": 1.0,
        "weight_decay": 0.0,
        "eval_interval": 0,
        "eval_batch_size": 8,
        "eval_beam_width": 10,
        "eval_beam_token_top_k": 12,
        "eval_ctc_temperature": 1.9,
        "eval_ctc_blank_bias": -0.12,
        "lr_scheduler": "none",
        "early_stopping_patience": 0,
        "skeleton_layout": "hand42",
        "holistic_parts": "all",
        "evaluate_part_ablations": False,
        "hand42_skeleton_dir": None,
        "load_hand42_model_checkpoint": None,
        "anchor_freeze_epochs": 0,
        "anchor_lr_scale": 1.0,
        "temporal_adapter_dropout": 0.1,
        "temporal_adapter_bottleneck": 256,
    }
    values.update(overrides)
    return Namespace(**values)


def test_cli_exposes_native_and_alignment_tolerant_kd():
    parser = build_arg_parser()
    action = next(action for action in parser._actions if action.dest == "kd_type")
    assert action.choices == ("native_frame", "ctc_window", "ctc_gloss", "ctc_selective", "ctc_sequence")


def test_kd_requires_validated_teacher_cache():
    with pytest.raises(ValueError, match="teacher_cache_root"):
        validate_args(base_args(kd_weight=0.5))


def test_ctc_only_configuration_is_valid():
    validate_args(base_args())


def test_dual_teacher_configuration_accepts_fused_and_hand_caches():
    validate_args(
        base_args(
            fused_kd_weight=0.4,
            hand_kd_weight=0.2,
            fused_teacher_cache_root="fused",
            hand_teacher_cache_root="hand",
        )
    )


def test_hand_kd_requires_hand_teacher_cache():
    with pytest.raises(ValueError, match="hand_teacher_cache_root"):
        validate_args(base_args(hand_kd_weight=0.2))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"kd_window_radius": -1}, "kd_window_radius"),
        ({"kd_blank_frame_weight": -0.1}, "kd_blank_frame_weight"),
        ({"kd_blank_frame_weight": 1.1}, "kd_blank_frame_weight"),
        ({"anchor_lr_scale": 0.0}, "anchor_lr_scale"),
        ({"kd_gloss_min_confidence": -0.1}, "kd_gloss_min_confidence"),
        ({"kd_gloss_min_confidence": float('nan')}, "kd_gloss_min_confidence"),
    ],
)
def test_alignment_and_anchor_controls_are_validated(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate_args(base_args(**overrides))


def test_anchor_freeze_requires_holistic_transfer_checkpoint():
    with pytest.raises(ValueError, match="holistic77"):
        validate_args(base_args(anchor_freeze_epochs=2))
    with pytest.raises(ValueError, match="load_hand42_model_checkpoint"):
        validate_args(
            base_args(
                skeleton_layout="holistic77",
                anchor_freeze_epochs=2,
            )
        )

    validate_args(
        base_args(
            skeleton_layout="holistic77",
            anchor_freeze_epochs=2,
            load_hand42_model_checkpoint="anchor.pt",
        )
    )


def test_part_ablation_evaluation_requires_a_dev_interval():
    with pytest.raises(ValueError, match="eval_interval"):
        validate_args(
            base_args(
                skeleton_layout="holistic77",
                evaluate_part_ablations=True,
            )
        )

    validate_args(
        base_args(
            skeleton_layout="holistic77",
            evaluate_part_ablations=True,
            eval_interval=1,
        )
    )


def test_kd_schedule_supports_warmup_and_decay():
    assert kd_weight_for_epoch(0.5, 1, 6, warmup_epochs=2) == pytest.approx(0.25)
    assert kd_weight_for_epoch(0.5, 2, 6, warmup_epochs=2) == pytest.approx(0.5)
    assert kd_weight_for_epoch(
        0.5,
        6,
        6,
        decay_start_epoch=4,
        final_weight=0.0,
    ) == pytest.approx(0.0)


def test_hand42_anchor_freeze_preserves_auxiliary_training_path():
    model = TinyHolisticModel().train()

    count = set_hand42_anchor_trainable(model, False)
    anchor = dict(iter_hand42_anchor_parameters(model))

    assert count == len(anchor) > 0
    assert all(not parameter.requires_grad for parameter in anchor.values())
    assert model.encoder.joint_net.body_net.weight.requires_grad
    assert model.encoder.joint_net.face_net.weight.requires_grad
    assert model.encoder.joint_net.residual_gates.requires_grad
    assert not model.encoder.joint_net.hand_net[1].training
    assert not model.temporal_adapter[1].training

    set_hand42_anchor_trainable(model, True)
    assert all(parameter.requires_grad for parameter in anchor.values())
    assert model.encoder.joint_net.hand_net[1].training
    assert model.temporal_adapter[1].training


def test_holistic_optimizer_isolates_anchor_at_reduced_learning_rate():
    model = TinyHolisticModel()

    optimizer = build_optimizer(
        model,
        "adamw",
        lr=1e-3,
        encoder_lr_scale=0.5,
        weight_decay=1e-4,
        anchor_lr_scale=0.1,
    )

    groups = {group["name"]: group for group in optimizer.param_groups}
    assert set(groups) == {"anchor_encoder", "anchor_head", "auxiliary"}
    assert groups["anchor_encoder"]["lr"] == pytest.approx(5e-5)
    assert groups["anchor_head"]["lr"] == pytest.approx(1e-4)
    assert groups["auxiliary"]["lr"] == pytest.approx(5e-4)
    anchor_ids = {
        id(parameter) for _, parameter in iter_hand42_anchor_parameters(model)
    }
    optimizer_anchor_ids = {
        id(parameter)
        for name in ("anchor_encoder", "anchor_head")
        for parameter in groups[name]["params"]
    }
    assert optimizer_anchor_ids == anchor_ids


def test_relative_parameter_drift_uses_a_fixed_anchor_snapshot():
    model = TinyHolisticModel()
    reference = capture_parameter_reference(
        iter_hand42_anchor_parameters(model)
    )
    assert relative_parameter_drift(
        iter_hand42_anchor_parameters(model), reference
    ) == pytest.approx(0.0)

    with torch.no_grad():
        next(iter(iter_hand42_anchor_parameters(model)))[1].add_(1.0)

    assert relative_parameter_drift(
        iter_hand42_anchor_parameters(model), reference
    ) > 0.0


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("hands", (0.0, 0.0)),
        ("hands_body", (1.0, 0.0)),
        ("hands_face", (0.0, 1.0)),
        ("all", (1.0, 1.0)),
    ],
)
def test_holistic_part_modes_control_all_streams(mode, expected):
    model = TinyHolisticModel()

    count = set_holistic_part_mode(model, mode)

    assert count == 3
    for stream_name in ("joint_net", "bone_net", "motion_net"):
        stream = getattr(model.encoder, stream_name)
        assert (stream.body_scale, stream.face_scale) == expected


def test_holistic_gate_diagnostics_report_effective_part_weights():
    model = TinyHolisticModel()
    set_holistic_part_mode(model, "hands_body")
    with torch.no_grad():
        model.encoder.joint_net.residual_gates.copy_(
            torch.tensor([0.4, -0.3])
        )

    diagnostics = collect_holistic_gate_diagnostics(model)

    assert set(diagnostics) == {"joint", "bone", "motion"}
    joint = diagnostics["joint"]
    assert joint["raw"] == pytest.approx([0.4, -0.3])
    assert joint["scales"] == {"body": 1.0, "face": 0.0}
    assert joint["effective"]["body"] == pytest.approx(
        torch.tanh(torch.tensor(0.4)).item()
    )
    assert joint["effective"]["face"] == pytest.approx(0.0)


def test_part_ablation_evaluation_restores_configured_primary_mode():
    model = TinyHolisticModel()
    set_holistic_part_mode(model, "hands_face")

    results = evaluate_holistic_part_ablations(
        model,
        lambda: {
            "scales": collect_holistic_gate_diagnostics(model)["joint"]["scales"]
        },
    )

    assert set(results) == {"hands", "hands_body", "hands_face", "all"}
    assert results["hands"]["scales"] == {"body": 0.0, "face": 0.0}
    assert results["hands_body"]["scales"] == {"body": 1.0, "face": 0.0}
    assert results["hands_face"]["scales"] == {"body": 0.0, "face": 1.0}
    assert results["all"]["scales"] == {"body": 1.0, "face": 1.0}
    restored = collect_holistic_gate_diagnostics(model)["joint"]["scales"]
    assert restored == {"body": 0.0, "face": 1.0}


def test_prepare_input_splits_hand42_into_two_instances():
    batch = {
        "joints": torch.zeros(2, 3, 8, 42, 1),
        "bones": torch.zeros(2, 3, 8, 42, 1),
        "motion": torch.zeros(2, 3, 8, 42, 1),
        "input_lengths": torch.tensor([8, 7]),
        "gloss_ids": torch.ones(2, 2, dtype=torch.long),
        "gloss_lengths": torch.tensor([2, 2]),
        "teacher_logits": torch.zeros(2, 8, 2005),
        "teacher_lengths": torch.tensor([8, 8]),
    }
    joints, bones, motion, *_ = prepare_input(
        batch,
        torch.device("cpu"),
        "hand42",
        load_teacher_logits=True,
    )
    assert joints.shape == bones.shape == motion.shape == (2, 3, 8, 21, 2)


def test_prepare_input_preserves_holistic77_layout():
    batch = {
        "joints": torch.zeros(1, 3, 8, 77, 1),
        "bones": torch.zeros(1, 3, 8, 77, 1),
        "motion": torch.zeros(1, 3, 8, 77, 1),
        "input_lengths": torch.tensor([8]),
        "gloss_ids": torch.ones(1, 2, dtype=torch.long),
        "gloss_lengths": torch.tensor([2]),
        "teacher_logits": torch.zeros(1, 0, 2005),
        "teacher_lengths": torch.tensor([0]),
    }
    joints, bones, motion, *_ = prepare_input(
        batch,
        torch.device("cpu"),
        "holistic77",
    )
    assert joints.shape == bones.shape == motion.shape == (1, 3, 8, 77, 1)


def test_dev_metric_selection_accepts_direct_and_ctc_results():
    direct = {"wer": 41.0, "bleu_4": 30.0, "rouge_l": 60.0}
    assert select_primary_dev_metrics(direct) is direct
    assert select_primary_dev_metrics({"ctc": direct}) is direct


def test_early_stopping_waits_for_configured_patience():
    stopper = DevWEREarlyStopping(patience=2, min_delta=0.1, start_epoch=2)
    assert not stopper.step(40.0, 1)
    assert not stopper.step(40.05, 2)
    assert stopper.step(40.04, 3)
