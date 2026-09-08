import itertools

import torch
import torch.nn.functional as F

from src.student_model.architecture.c2st import (
    C2STContextualTransducer,
    conditional_prefix_beam_search,
    conditional_transduction_log_likelihood,
)


def _brute_force_ground_truth_log_likelihood(log_probs, targets, blank_id):
    time_steps = log_probs.size(0)
    target_length = targets.numel()
    scores = []
    for emission_times in itertools.combinations(
        range(time_steps),
        target_length,
    ):
        emission_times = set(emission_times)
        emitted = 0
        score = log_probs.new_zeros(())
        for time_index in range(time_steps):
            if time_index in emission_times:
                score = score + log_probs[
                    time_index,
                    emitted,
                    targets[emitted],
                ]
                emitted += 1
            else:
                score = score + log_probs[time_index, emitted, blank_id]
        scores.append(score)
    return torch.logsumexp(torch.stack(scores), dim=0)


def test_conditional_transduction_matches_brute_force_enumeration():
    torch.manual_seed(3)
    logits = torch.randn(4, 3, 5, dtype=torch.float64)
    log_probs = F.log_softmax(logits, dim=-1)
    targets = torch.tensor([1, 3], dtype=torch.long)

    actual = conditional_transduction_log_likelihood(
        log_probs,
        targets,
        blank_id=4,
    )
    expected = _brute_force_ground_truth_log_likelihood(
        log_probs,
        targets,
        blank_id=4,
    )

    torch.testing.assert_close(actual, expected)


def test_full_c2st_is_padding_invariant_and_differentiable():
    torch.manual_seed(11)
    model = C2STContextualTransducer(
        local_visual_dim=6,
        global_visual_dim=8,
        num_classes=9,
        blank_id=8,
        d_model=12,
        language_num_layers=1,
        dropout=0.0,
        calibration_beam_width=0,
    )
    model.eval()
    local = torch.randn(2, 5, 6, requires_grad=True)
    global_features = torch.randn(2, 5, 8, requires_grad=True)
    targets_a = torch.tensor([[1, 2, 3, 7], [3, 4, 6, 5]])
    targets_b = targets_a.clone()
    targets_b[0, 3] = 5
    targets_b[1, 2:] = torch.tensor([1, 2])
    visual_lengths = torch.tensor([5, 4])
    target_lengths = torch.tensor([3, 2])

    result_a = model(
        local_features=local,
        global_features=global_features,
        visual_lengths=visual_lengths,
        targets=targets_a,
        target_lengths=target_lengths,
    )
    result_b = model(
        local_features=local,
        global_features=global_features,
        visual_lengths=visual_lengths,
        targets=targets_b,
        target_lengths=target_lengths,
    )

    for key in (
        "loss",
        "chunk_cst",
        "video_cst",
        "consistency_kl",
    ):
        assert torch.isfinite(result_a[key])
        torch.testing.assert_close(result_a[key], result_b[key])
    result_a["loss"].backward()
    assert torch.isfinite(local.grad).all()
    assert torch.isfinite(global_features.grad).all()
    assert model.language_model.token_embedding.weight.grad is not None


def test_sequence_calibration_adds_finite_branching_objective():
    torch.manual_seed(17)
    model = C2STContextualTransducer(
        local_visual_dim=4,
        global_visual_dim=4,
        num_classes=7,
        blank_id=6,
        d_model=8,
        language_num_layers=1,
        dropout=0.0,
        calibration_beam_width=3,
        calibration_token_top_k=2,
        sequence_calibration_weight=1.0,
    )
    result = model(
        local_features=torch.randn(1, 4, 4),
        global_features=torch.randn(1, 4, 4),
        visual_lengths=torch.tensor([4]),
        targets=torch.tensor([[1, 2]]),
        target_lengths=torch.tensor([2]),
    )

    assert torch.isfinite(result["chunk_cst"])
    assert torch.isfinite(result["video_cst"])
    assert torch.isfinite(result["chunk_calibration_risk"])
    assert torch.isfinite(result["video_calibration_risk"])
    assert result["chunk_calibration_risk"].item() >= 0


def test_sequence_calibration_cannot_hide_ground_truth_nll():
    torch.manual_seed(23)
    model = C2STContextualTransducer(
        local_visual_dim=4,
        global_visual_dim=4,
        num_classes=7,
        blank_id=6,
        d_model=8,
        language_num_layers=1,
        dropout=0.0,
        calibration_beam_width=3,
        calibration_token_top_k=2,
        sequence_calibration_weight=1.0,
    )
    inputs = {
        "local_features": torch.randn(1, 5, 4),
        "global_features": torch.randn(1, 5, 4),
        "visual_lengths": torch.tensor([5]),
        "targets": torch.tensor([[1, 2, 3]]),
        "target_lengths": torch.tensor([3]),
    }

    calibrated = model(**inputs)
    model.sequence_calibration_weight = 0.0
    ground_truth_only = model(**inputs)

    assert calibrated["chunk_cst"] >= ground_truth_only["chunk_cst"]
    assert calibrated["video_cst"] >= ground_truth_only["video_cst"]


def test_sequence_calibration_batches_prefix_language_encoding(monkeypatch):
    torch.manual_seed(19)
    model = C2STContextualTransducer(
        local_visual_dim=4,
        global_visual_dim=4,
        num_classes=7,
        blank_id=6,
        d_model=8,
        language_num_layers=1,
        dropout=0.0,
        calibration_beam_width=3,
        calibration_token_top_k=2,
        sequence_calibration_weight=1.0,
    )
    def reject_scalar_prefix_encoding(*_args, **_kwargs):
        raise AssertionError("scalar prefix encoding was called")

    monkeypatch.setattr(
        model,
        "_prefix_language_context",
        reject_scalar_prefix_encoding,
    )
    result = model(
        local_features=torch.randn(1, 5, 4),
        global_features=torch.randn(1, 5, 4),
        visual_lengths=torch.tensor([5]),
        targets=torch.tensor([[1, 2, 3]]),
        target_lengths=torch.tensor([3]),
    )

    assert torch.isfinite(result["loss"])


def test_conditional_prefix_beam_search_depends_on_emitted_prefix():
    blank_id = 4

    def step_log_probs(time_index, prefix):
        logits = torch.full((5,), -20.0)
        if prefix == ():
            logits[1] = 4.0
            logits[blank_id] = 1.0
        elif prefix == (1,):
            logits[2] = 4.0
            logits[blank_id] = 1.0
        else:
            logits[blank_id] = 4.0
        return F.log_softmax(logits, dim=-1)

    decoded = conditional_prefix_beam_search(
        step_log_probs,
        num_steps=4,
        blank_id=blank_id,
        beam_width=3,
        token_top_k=2,
        allowed_token_ids=(1, 2, 3),
        max_output_length=3,
    )

    assert decoded == [1, 2]


def test_frozen_pretrained_language_model_stays_frozen(tmp_path):
    source = C2STContextualTransducer(
        local_visual_dim=4,
        global_visual_dim=4,
        num_classes=7,
        blank_id=6,
        d_model=8,
        language_num_layers=1,
        dropout=0.0,
        calibration_beam_width=0,
    )
    checkpoint = tmp_path / "gloss_lm.pt"
    torch.save(source.language_model.state_dict(), checkpoint)

    loaded = C2STContextualTransducer(
        local_visual_dim=4,
        global_visual_dim=4,
        num_classes=7,
        blank_id=6,
        d_model=8,
        language_num_layers=1,
        dropout=0.0,
        calibration_beam_width=0,
        language_model_checkpoint=checkpoint,
        freeze_language_model=True,
    )

    assert all(
        not parameter.requires_grad
        for parameter in loaded.language_model.parameters()
    )
