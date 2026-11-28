"""Regression coverage for calibrated model selection and epoch-zero retention."""

import json

import pytest
import torch
from torch import nn

from src.student_model import train_cslt as trainer


def test_default_dev_protocol_matches_retained_beam_baseline():
    args = trainer.build_arg_parser().parse_args([])
    assert args.eval_decoder == "beam"
    assert args.eval_beam_width == 10
    assert args.eval_beam_token_top_k == 12
    assert args.eval_ctc_temperature == 1.9
    assert args.eval_ctc_blank_bias == -0.12


@pytest.mark.parametrize("option,value", [
    ("--eval_beam_width", "0"),
    ("--eval_beam_token_top_k", "0"),
    ("--eval_ctc_temperature", "0"),
    ("--eval_ctc_temperature", "nan"),
    ("--eval_ctc_blank_bias", "inf"),
])
def test_invalid_dev_protocol_is_rejected(option, value):
    args = trainer.build_arg_parser().parse_args([option, value])
    with pytest.raises(ValueError, match="eval_"):
        trainer.validate_args(args)


class TinyStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(1, 1)
        self.ctc_head = nn.Linear(1, 2005)

    def forward(self, joints, bones, motion):
        batch = joints.shape[0]
        x = joints.new_ones(batch, 2, 1)
        return {"ctc_logits": self.ctc_head(self.encoder(x))}


class TinyDataset(torch.utils.data.Dataset):
    def __init__(self, **kwargs):
        pass

    def __len__(self):
        return 1

    def __getitem__(self, index):
        return {
            "vid": "sample", "joints": torch.ones(3, 8, 42),
            "bones": torch.ones(3, 8, 42), "motion": torch.ones(3, 8, 42),
            "teacher_feat": torch.zeros(0, 1024),
            "teacher_logits": torch.zeros(0, 2005),
            "hand_teacher_logits": torch.zeros(0, 2005),
            "gloss_ids": torch.tensor([4]),
            "sentence_ids_word": torch.tensor([4]),
            "sentence_ids_char": torch.tensor([4]),
        }


@pytest.fixture
def tiny_training(tmp_path, monkeypatch):
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"sample": {"subset": "train"}}))
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({"vocab": {"word": 4}}))
    monkeypatch.setattr(trainer, "CSLTDataset", TinyDataset)
    monkeypatch.setattr(trainer, "build_model", lambda args: TinyStudent())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return [
        "--global_index_path", str(index), "--student_gloss_vocab_path", str(vocab),
        "--work_dir", str(tmp_path / "run"), "--num_workers", "0",
        "--epochs", "4", "--batch_size", "1", "--accumulation_steps", "1",
        "--eval_interval", "1", "--lr_scheduler", "plateau",
        "--lr_scheduler_patience", "0", "--early_stopping_patience", "2",
    ]


def install_evaluations(monkeypatch, wers):
    values = iter(wers)
    calls = []

    def evaluate(**kwargs):
        calls.append(kwargs)
        return {"ctc": {"wer": next(values), "num_sentences": 1}}

    monkeypatch.setattr(trainer, "evaluate_model", evaluate)
    return calls


def test_training_retains_epoch_zero_and_uses_beam_for_all_decisions(
    tiny_training, tmp_path, monkeypatch,
):
    # Greedy may improve while calibrated beam worsens: only the latter counts.
    calls = install_evaluations(monkeypatch, [38.6, 39.0, 39.2, 39.3, 39.4])
    trainer.main(tiny_training)
    run = tmp_path / "run"
    best = torch.load(run / "best_model_by_dev_wer.pt", weights_only=True)
    assert best["epoch"] == 0
    assert best["dev_metrics"]["wer"] == 38.6
    assert len(calls) == 3  # baseline + two bad epochs, then stop
    for call in calls:
        assert call["fp16"] is False
        assert call["decoder"] == "beam"
        assert call["decoder_options"] == {"beam_width": 10, "token_top_k": 12}
        assert call["ctc_temperature"] == 1.9
        assert call["ctc_blank_bias"] == -0.12
    last_path = next(run.glob("epoch_2_*.pt"))
    last = torch.load(last_path, weights_only=True)
    assert last["early_stopping_state_dict"]["bad_evaluations"] == 2
    assert last["scheduler_state_dict"]["best"] == 38.6
    assert last["optimizer_state_dict"]["param_groups"][0]["lr"] == pytest.approx(2.5e-5)
    assert not torch.equal(best["model_state_dict"]["ctc_head.weight"],
                           last["model_state_dict"]["ctc_head.weight"])
    baseline = json.loads((run / "dev_metrics_epoch_0.json").read_text())
    metadata = json.loads((run / "run_metadata.json").read_text())
    assert baseline["evaluation_config"]["precision"] == "fp32"
    assert best["evaluation_config"] == metadata["evaluation_config"]
    assert last["evaluation_config"] == best["evaluation_config"]


def test_resume_preserves_original_best_and_early_stopping_history(
    tiny_training, tmp_path, monkeypatch,
):
    install_evaluations(monkeypatch, [38.6, 39.0])
    trainer.main(tiny_training + ["--epochs", "1"])
    original = tmp_path / "run"
    resume = next(original.glob("epoch_1_*.pt"))
    calls = install_evaluations(monkeypatch, [39.2, 39.3, 39.4])
    destination = tmp_path / "resumed"
    trainer.main(tiny_training + [
        "--work_dir", str(destination), "--resume_checkpoint", str(resume),
    ])
    best = torch.load(destination / "best_model_by_dev_wer.pt", weights_only=True)
    assert best["epoch"] == 0
    assert best["dev_metrics"]["wer"] == 38.6
    assert len(calls) == 1  # no reset of patience and no new baseline on resume


@pytest.mark.parametrize("legacy", [False, True])
def test_resume_rejects_incompatible_or_unknown_evaluation_history(
    tiny_training, tmp_path, monkeypatch, legacy,
):
    install_evaluations(monkeypatch, [38.6, 39.0])
    trainer.main(tiny_training + ["--epochs", "1"])
    resume = next((tmp_path / "run").glob("epoch_1_*.pt"))
    if legacy:
        payload = torch.load(resume, weights_only=True)
        payload.pop("evaluation_config", None)
        torch.save(payload, resume)
    with pytest.raises(ValueError, match="evaluation.*load_model_checkpoint"):
        trainer.main(tiny_training + [
            "--work_dir", str(tmp_path / "resumed"),
            "--resume_checkpoint", str(resume),
            *([] if legacy else ["--eval_ctc_temperature", "1.0"]),
        ])


@pytest.mark.parametrize("wer", [float("nan"), float("inf"), -1.0])
def test_invalid_wer_cannot_replace_best_checkpoint(tmp_path, wer):
    with pytest.raises(ValueError, match="WER"):
        trainer.update_best_dev_checkpoint(TinyStudent(), {"wer": wer}, 38.6, tmp_path, 1)
    assert not (tmp_path / "best_model_by_dev_wer.pt").exists()


def test_real_beam_decodes_a_word_that_greedy_deletes_even_with_training_amp():
    class BlankDominantStudent(nn.Module):
        def forward(self, joints, bones, motion):
            assert not torch.is_autocast_enabled()
            logits = joints.new_full((joints.shape[0], 2, 2005), -10000.0)
            logits[..., 4] = torch.log(torch.tensor(0.4))
            logits[..., 2004] = torch.log(torch.tensor(0.6))
            return {"ctc_logits": logits}

    args = trainer.build_arg_parser().parse_args(["--fp16"])
    loader = torch.utils.data.DataLoader(TinyDataset(), collate_fn=trainer.cslt_collate_fn)
    beam, _ = trainer.evaluate_training_dev(
        BlankDominantStudent(), loader, torch.device("cpu"), {4: "word"}, args, 0,
    )
    args.eval_decoder = "greedy"
    greedy, _ = trainer.evaluate_training_dev(
        BlankDominantStudent(), loader, torch.device("cpu"), {4: "word"}, args, 0,
    )
    assert beam["wer"] == 0.0
    assert greedy["wer"] == 100.0


def test_better_trained_model_replaces_baseline(tiny_training, tmp_path, monkeypatch):
    install_evaluations(monkeypatch, [38.6, 38.0])
    trainer.main(tiny_training + ["--epochs", "1"])
    best = torch.load(tmp_path / "run" / "best_model_by_dev_wer.pt", weights_only=True)
    assert best["epoch"] == 1
    assert best["dev_metrics"]["wer"] == 38.0


def test_resume_cannot_silently_lose_missing_best(tiny_training, tmp_path, monkeypatch):
    install_evaluations(monkeypatch, [38.6, 39.0])
    trainer.main(tiny_training + ["--epochs", "1"])
    run = tmp_path / "run"
    resume = next(run.glob("epoch_1_*.pt"))
    (run / "best_model_by_dev_wer.pt").unlink()
    with pytest.raises(ValueError, match="original best_model"):
        trainer.main(tiny_training + ["--resume_checkpoint", str(resume)])


def test_new_run_does_not_overwrite_existing_results(tiny_training, tmp_path, monkeypatch):
    install_evaluations(monkeypatch, [38.6, 39.0])
    trainer.main(tiny_training + ["--epochs", "1"])
    best_path = tmp_path / "run" / "best_model_by_dev_wer.pt"
    original = best_path.read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        trainer.main(tiny_training)
    assert best_path.read_bytes() == original


def test_training_fixed_bn_survives_evaluation_and_records_invariants(tiny_training, tmp_path, monkeypatch):
    class TinyBNStudent(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(1, 2), nn.BatchNorm1d(2))
            self.ctc_head = nn.Linear(2, 2005)

        def forward(self, joints, bones, motion):
            x = self.encoder(joints.new_ones(joints.shape[0] * 2, 1))
            return {'ctc_logits': self.ctc_head(x.view(joints.shape[0], 2, 2))}

    monkeypatch.setattr(trainer, 'build_model', lambda args: TinyBNStudent())
    metrics = iter([38.6, 39.0, 39.1])

    def evaluate(**kwargs):
        model = kwargs['model']
        previous = model.training
        model.eval()
        model.train(previous)  # Real evaluator restores the root mode this way.
        return {'ctc': {'wer': next(metrics), 'num_sentences': 1}}

    monkeypatch.setattr(trainer, 'evaluate_model', evaluate)
    trainer.main(tiny_training + ['--freeze_bn_stats', '--epochs', '2'])
    run = tmp_path / 'run'
    initial = torch.load(run / 'best_model_by_dev_wer.pt', weights_only=True)
    last = torch.load(next(run.glob('epoch_2_*.pt')), weights_only=True)
    assert last['run_metadata']['freeze_bn_stats'] is True
    assert last['bn_statistics']['changed_buffers'] == 0
    assert last['bn_statistics']['sha256'] == last['run_metadata']['bn_reference_sha256']
    for key in ('encoder.1.running_mean', 'encoder.1.running_var', 'encoder.1.num_batches_tracked'):
        assert torch.equal(initial['model_state_dict'][key], last['model_state_dict'][key])
    assert not torch.equal(initial['model_state_dict']['encoder.1.bias'], last['model_state_dict']['encoder.1.bias'])
    with pytest.raises(ValueError, match='freeze_bn_stats'):
        trainer.main(tiny_training + ['--work_dir', str(tmp_path / 'resumed'),
                     '--resume_checkpoint', str(next(run.glob('epoch_2_*.pt')))])
