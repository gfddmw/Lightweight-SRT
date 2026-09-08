import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.student_model.distillation.reproducibility import (
    build_input_manifest,
    hash_path,
    make_generator,
    seed_everything,
    seed_worker,
)


def _random_triplet():
    return (
        random.random(),
        float(np.random.random()),
        float(torch.rand(())),
    )


def test_seed_everything_repeats_python_numpy_and_torch():
    first_state = seed_everything(31415, deterministic=True)
    first = [_random_triplet() for _ in range(4)]

    second_state = seed_everything(31415, deterministic=True)
    second = [_random_triplet() for _ in range(4)]

    assert first == second
    assert first_state["seed"] == second_state["seed"] == 31415
    assert second_state["deterministic_algorithms"] is True
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


def test_seed_worker_uses_torch_worker_seed(monkeypatch):
    monkeypatch.setattr(torch, "initial_seed", lambda: 123456789)

    seed_worker(3)
    first = (random.random(), float(np.random.random()))
    seed_worker(99)
    second = (random.random(), float(np.random.random()))

    assert first == second


def test_dataloader_generator_repeats_shuffle_order():
    dataset = TensorDataset(torch.arange(40))

    first = [
        int(item)
        for batch in DataLoader(
            dataset,
            batch_size=5,
            shuffle=True,
            generator=make_generator(2026),
            num_workers=0,
        )
        for item in batch[0]
    ]
    second = [
        int(item)
        for batch in DataLoader(
            dataset,
            batch_size=5,
            shuffle=True,
            generator=make_generator(2026),
            num_workers=0,
        )
        for item in batch[0]
    ]
    different = [
        int(item)
        for batch in DataLoader(
            dataset,
            batch_size=5,
            shuffle=True,
            generator=make_generator(2027),
            num_workers=0,
        )
        for item in batch[0]
    ]

    assert first == second
    assert first != different


def test_full_directory_hash_is_stable_and_content_sensitive(tmp_path):
    root = tmp_path / "inputs"
    root.mkdir()
    (root / "b.bin").write_bytes(b"second")
    (root / "a.bin").write_bytes(b"first")

    first = hash_path(root, mode="full")
    second = hash_path(root, mode="full")

    assert first == second
    assert [entry["relative_path"] for entry in first["files"]] == [
        "a.bin",
        "b.bin",
    ]
    assert all("sha256" in entry for entry in first["files"])

    (root / "a.bin").write_bytes(b"changed")
    changed = hash_path(root, mode="full")
    assert changed["sha256"] != first["sha256"]


def test_input_manifest_records_config_weights_and_feeder_inputs(tmp_path):
    config = tmp_path / "config.yaml"
    weights = tmp_path / "model.pt"
    split = tmp_path / "split.json"
    skeletons = tmp_path / "skeletons"
    skeletons.mkdir()
    config.write_text("seed: 42\n", encoding="utf-8")
    weights.write_bytes(b"weights")
    split.write_text("{}", encoding="utf-8")
    (skeletons / "sample.npy").write_bytes(b"sample")

    args = SimpleNamespace(
        config=str(config),
        weights=str(weights),
        work_dir=str(tmp_path / "run"),
        seed=42,
        deterministic=True,
        deterministic_warn_only=False,
        input_hash_mode="full",
        train_feeder_args={
            "split_json": str(split),
            "data_dir": str(skeletons),
        },
        test_feeder_args={
            "split_json": str(split),
            "data_dir": str(skeletons),
        },
    )

    manifest = build_input_manifest(args, project_root=tmp_path)

    assert manifest["seed"] == 42
    assert manifest["deterministic"]["enabled"] is True
    assert {item["role"] for item in manifest["inputs"]} == {
        "config",
        "weights",
        "split_json",
        "data_dir",
    }
    assert all(item["path_hash"]["exists"] for item in manifest["inputs"])
    json.dumps(manifest)


def test_wlasl_processor_parser_exposes_reproducibility_contract():
    from src.student_model.distillation.processor import Processor

    args = Processor.get_parser().parse_args([])

    assert args.seed == 42
    assert args.deterministic is True
    assert args.deterministic_warn_only is False
    assert args.input_hash_mode == "full"


class _FakeIO:
    def __init__(self):
        self.saved = []

    def save_model(self, model, filename):
        self.saved.append((model, filename))

    def print_log(self, message):
        del message


def test_best_top1_checkpoint_only_updates_on_improvement(tmp_path):
    from src.student_model.distillation.processor import Processor

    processor = Processor.__new__(Processor)
    processor.io = _FakeIO()
    processor.model = object()
    processor.arg = SimpleNamespace(work_dir=str(tmp_path))
    processor.meta_info = {"epoch": 4}
    processor.best_top1 = float("-inf")

    assert processor._maybe_save_best_top1(0.3710) is True
    assert processor._maybe_save_best_top1(0.3690) is False
    assert processor._maybe_save_best_top1(0.3828) is True
    assert [name for _, name in processor.io.saved] == [
        "best_model_by_top1.pt",
        "best_model_by_top1.pt",
    ]

    metrics = json.loads((tmp_path / "best_metrics.json").read_text("utf-8"))
    assert metrics == {
        "epoch": 5,
        "top1": pytest.approx(0.3828),
        "top1_percent": pytest.approx(38.28),
    }


def test_show_topk_returns_numeric_accuracy():
    from src.student_model.distillation.recognition_kd import REC_KD_Processor

    processor = REC_KD_Processor.__new__(REC_KD_Processor)
    processor.io = _FakeIO()
    processor.result = np.asarray([[0.1, 0.9], [0.8, 0.2]])
    processor.label = np.asarray([1, 1])

    assert processor.show_topk(1) == pytest.approx(0.5)


class _EvaluationModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.forward_calls = 0
        self.extract_calls = 0

    def forward(self, **streams):
        self.forward_calls += 1
        batch_size = next(iter(streams.values())).shape[0]
        logits = torch.ones(batch_size, 2)
        return logits, [logits]

    def extract_feature(self, **streams):
        self.extract_calls += 1
        batch_size = next(iter(streams.values())).shape[0]
        logits = torch.ones(batch_size, 2, 1, 1, 1)
        feature = torch.ones(batch_size, 4, 1, 1, 1)
        return logits, feature, [logits]


def test_hint_evaluation_skips_feature_extraction_without_teacher_features():
    from src.student_model.distillation.recognition_kd_multistream_hint import (
        REC_MULTISTREAM_KD_HINT_Processor,
    )

    processor = REC_MULTISTREAM_KD_HINT_Processor.__new__(
        REC_MULTISTREAM_KD_HINT_Processor
    )
    processor.model = _EvaluationModel()
    processor.dev = "cpu"
    streams = {"joints": torch.ones(2, 3, 4, 5, 1)}

    logits, features, branches = processor._forward_for_evaluation(
        streams,
        require_features=False,
    )

    assert logits.shape == (2, 2)
    assert features is None
    assert len(branches) == 1
    assert processor.model.forward_calls == 1
    assert processor.model.extract_calls == 0

    processor._forward_for_evaluation(streams, require_features=True)
    assert processor.model.extract_calls == 1
