from argparse import Namespace

import pytest
import torch

from src.student_model.train_cslt import (
    DevWEREarlyStopping,
    build_arg_parser,
    kd_weight_for_epoch,
    prepare_input,
    select_primary_dev_metrics,
    validate_args,
)


def base_args(**overrides):
    values = {
        "kd_weight": 0.0,
        "kd_temperature": 2.0,
        "teacher_cache_root": None,
        "ce_weight": 0.0,
        "accumulation_steps": 8,
        "batch_size": 4,
        "epochs": 3,
        "lr": 1e-4,
        "encoder_lr_scale": 1.0,
        "weight_decay": 0.0,
        "eval_interval": 0,
        "eval_batch_size": 8,
        "lr_scheduler": "none",
        "early_stopping_patience": 0,
        "skeleton_layout": "hand42",
        "hand42_skeleton_dir": None,
        "load_hand42_model_checkpoint": None,
        "temporal_adapter_dropout": 0.1,
        "temporal_adapter_bottleneck": 256,
    }
    values.update(overrides)
    return Namespace(**values)


def test_cli_exposes_only_native_frame_kd():
    parser = build_arg_parser()
    action = next(action for action in parser._actions if action.dest == "kd_type")
    assert action.choices == ("native_frame",)


def test_kd_requires_validated_teacher_cache():
    with pytest.raises(ValueError, match="teacher_cache_root"):
        validate_args(base_args(kd_weight=0.5))


def test_ctc_only_configuration_is_valid():
    validate_args(base_args())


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
