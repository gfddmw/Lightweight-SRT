import importlib
import importlib.util
from argparse import Namespace

import pytest
import torch
from torch import nn

from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.logit_loss import MultiTaskLoss


BRANCHES = ("joint", "bone", "motion")


def make_auxiliary():
    name = "src.student_model.architecture.auxiliary_ctc"
    assert importlib.util.find_spec(name) is not None, "train-only auxiliary CTC is missing"
    return importlib.import_module(name).BranchAuxiliaryCTC(4, 5, 4)


def batch():
    # ST-GCN already downsamples raw frames by four before exposing branches.
    features = {key: torch.randn(2, 4, 4, requires_grad=True) for key in BRANCHES}
    # Second sample has three output frames: the minimum for repeated [2, 2].
    return features, torch.tensor([13, 9]), torch.tensor([[0, 1, -99], [2, 2, -99]]), torch.tensor([2, 2])


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.streams = nn.ModuleDict({key: nn.Linear(4, 4) for key in BRANCHES})

    def forward_stream_features(self, joints, bones, motion):
        return {key: self.streams[key](value) for key, value in zip(BRANCHES, (joints, bones, motion))}


def test_auxiliary_ctc_gradients_reach_each_encoder():
    encoder = TinyEncoder()
    features, lengths, targets, target_lengths = batch()
    encoded = encoder.forward_stream_features(*[features[key] for key in BRANCHES])
    auxiliary = make_auxiliary()
    losses = auxiliary(encoded, lengths, targets, target_lengths)
    assert set(losses) == set(BRANCHES) | {"mean"}
    torch.testing.assert_close(losses["mean"], torch.stack([losses[key] for key in BRANCHES]).mean())
    losses["mean"].backward()
    for stream in encoder.streams.values():
        assert torch.isfinite(stream.weight.grad).all()
        assert stream.weight.grad.abs().sum() > 0
    for parameter in auxiliary.parameters():
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_padding_has_no_loss_or_gradient_effect_and_repeats_use_ceil_lengths():
    auxiliary = make_auxiliary()
    features, lengths, targets, target_lengths = batch()
    original = auxiliary(features, lengths, targets, target_lengths)["mean"]
    changed = {key: value.detach().clone() for key, value in features.items()}
    for value in changed.values():
        value[1, 3:] = 10000
    changed_targets = targets.clone()
    changed_targets[:, 2] = 4
    torch.testing.assert_close(original, auxiliary(changed, lengths, changed_targets, target_lengths)["mean"], rtol=0, atol=0)
    original.backward()
    for value in features.values():
        assert torch.count_nonzero(value.grad[1, 3:]) == 0
    with pytest.raises(ValueError, match="CTC.*sample 1.*3"):
        auxiliary(features, torch.tensor([13, 8]), targets, target_lengths)


def test_auxiliary_loss_is_float32_under_autocast():
    auxiliary = make_auxiliary()
    features, lengths, targets, target_lengths = batch()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        value = auxiliary(features, lengths, targets, target_lengths)["mean"]
    assert value.dtype == torch.float32
    value.backward()
    assert all(torch.isfinite(value.grad).all() for value in features.values())


def test_half_branch_features_outside_autocast_receive_finite_half_gradients():
    auxiliary = make_auxiliary()
    features, lengths, targets, target_lengths = batch()
    features = {name: value.detach().half().requires_grad_() for name, value in features.items()}
    loss = auxiliary(features, lengths, targets, target_lengths)["mean"]
    assert loss.dtype == torch.float32
    loss.backward()
    for value in features.values():
        assert value.grad.dtype == torch.float16
        assert torch.isfinite(value.grad).all()
        assert value.grad.abs().sum() > 0
    for parameter in auxiliary.parameters():
        assert parameter.grad.dtype == torch.float32
        assert torch.isfinite(parameter.grad).all()


def test_external_auxiliary_heads_preserve_exact_deployment_state_and_logits():
    features, lengths, targets, target_lengths = batch()
    model = CSLTModel(TinyEncoder(), in_channels=12, out_channels=8, num_classes=5).eval()
    inputs = [features[key].detach() for key in BRANCHES]
    state = {key: value.clone() for key, value in model.state_dict().items()}
    before = model(*inputs)["ctc_logits"].detach().clone()
    criterion = MultiTaskLoss(ctc_blank=4, student_num_classes=5, aux_ctc_weight=0.1, aux_ctc_in_channels=4)
    output = model(*inputs)
    criterion.auxiliary_ctc(output["branch_features"], lengths, targets, target_lengths)["mean"].backward()
    del criterion
    torch.testing.assert_close(model(*inputs)["ctc_logits"], before, rtol=0, atol=0)
    assert model.state_dict().keys() == state.keys()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)
    model.load_state_dict(state, strict=True)


def test_real_hand42_model_branches_already_use_stride_four_timeline():
    from src.student_model.train_cslt import build_model, prepare_input

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = build_model(Namespace(skeleton_layout="hand42", temporal_adapter="legacy",
                                      temporal_adapter_bottleneck=256, temporal_adapter_dropout=0.1)).eval()
        raw = torch.randn(2, 3, 13, 42, 1)
        raw_batch = dict(joints=raw, bones=raw, motion=raw,
                         input_lengths=torch.tensor([13, 9]), gloss_ids=torch.tensor([[0, 1], [2, 2]]),
                         gloss_lengths=torch.tensor([2, 2]), teacher_lengths=torch.zeros(2, dtype=torch.long))
        prepared = prepare_input(raw_batch, torch.device("cpu"), skeleton_layout="hand42")
        with torch.no_grad():
            output = model(*prepared[:3])
        assert output["ctc_logits"].shape == (2, 4, 2005)
        assert all(value.shape == (2, 4, 256) for value in output["branch_features"].values())
        criterion = MultiTaskLoss(aux_ctc_weight=0.1)
        losses = criterion(
            student_logits=output["ctc_logits"], teacher_logits=None,
            gloss_ids=torch.tensor([[0, 1], [2, 2]]), student_lengths=torch.tensor([4, 3]),
            teacher_lengths=None, gloss_lengths=torch.tensor([2, 2]),
            branch_features=output["branch_features"], input_lengths=torch.tensor([13, 9]),
        )
        assert torch.isfinite(losses["total"])
        losses["aux_ctc"].backward()
        assert all(torch.isfinite(parameter.grad).all() for parameter in criterion.parameters())
        assert all(parameter.grad is None for parameter in model.parameters())
    finally:
        torch.set_num_threads(previous_threads)


def loss_inputs():
    features, lengths, targets, target_lengths = batch()
    return dict(student_logits=torch.randn(2, 4, 5), teacher_logits=None,
                gloss_ids=targets, student_lengths=(lengths + 3) // 4,
                teacher_lengths=None, gloss_lengths=target_lengths), features, lengths


def test_zero_auxiliary_weight_has_no_parameters_or_behavior_change():
    inputs, _, _ = loss_inputs()
    default = MultiTaskLoss(ctc_blank=4, student_num_classes=5)
    explicit = MultiTaskLoss(ctc_blank=4, student_num_classes=5, aux_ctc_weight=0)
    assert explicit.auxiliary_ctc is None
    assert list(explicit.parameters()) == []
    assert explicit.state_dict().keys() == default.state_dict().keys()
    actual, expected = explicit(**inputs), default(**inputs)
    assert actual.keys() == expected.keys() == {"ctc", "total"}
    torch.testing.assert_close(actual["total"], expected["total"], rtol=0, atol=0)


def test_multitask_adds_weighted_branch_mean_and_requires_inputs():
    criterion = MultiTaskLoss(ctc_blank=4, student_num_classes=5, aux_ctc_weight=0.2, aux_ctc_in_channels=4)
    inputs, features, lengths = loss_inputs()
    for extra in ({}, {"branch_features": features}, {"input_lengths": lengths}):
        with pytest.raises(ValueError, match="branch_features.*input_lengths"):
            criterion(**inputs, **extra)
    losses = criterion(**inputs, branch_features=features, input_lengths=lengths)
    assert set(losses) == {"ctc", "total", "aux_ctc", "aux_ctc_joint", "aux_ctc_bone", "aux_ctc_motion"}
    torch.testing.assert_close(losses["total"], losses["ctc"] + 0.2 * losses["aux_ctc"])
    torch.testing.assert_close(losses["aux_ctc"], torch.stack([losses[f"aux_ctc_{key}"] for key in BRANCHES]).mean())


@pytest.mark.parametrize("weight", [-1, float("nan"), float("inf")])
def test_invalid_auxiliary_weight_is_rejected(weight):
    with pytest.raises(ValueError, match="aux_ctc_weight"):
        MultiTaskLoss(aux_ctc_weight=weight)


def test_explicit_infeasible_policy_zeros_loss_and_reports_indices():
    from src.student_model.architecture.auxiliary_ctc import BranchAuxiliaryCTC

    auxiliary = BranchAuxiliaryCTC(4, 5, 4, infeasible_policy="zero_with_diagnostics")
    features, lengths, targets, target_lengths = batch()
    lengths[1] = 8
    losses = auxiliary(features, lengths, targets, target_lengths)
    assert auxiliary.last_diagnostics == {"infeasible_indices": [1], "infeasible_count": 1}
    losses["mean"].backward()
    for value in features.values():
        assert torch.isfinite(value.grad).all()
        assert torch.count_nonzero(value.grad[1]) == 0
    single = auxiliary({key: value[:1] for key, value in features.items()}, lengths[:1], targets[:1], target_lengths[:1])
    # Invalid samples remain in the denominator, as in CTCLoss mean reduction.
    for key in losses:
        torch.testing.assert_close(losses[key], single[key] / 2)
    assert auxiliary.last_diagnostics == {"infeasible_indices": [], "infeasible_count": 0}


def test_multitask_forwards_explicit_infeasible_policy():
    criterion = MultiTaskLoss(ctc_blank=4, student_num_classes=5, aux_ctc_weight=0.2,
                             aux_ctc_in_channels=4, aux_ctc_infeasible_policy="zero_with_diagnostics")
    inputs, features, lengths = loss_inputs()
    lengths[1] = 8
    losses = criterion(**inputs, branch_features=features, input_lengths=lengths)
    assert torch.isfinite(losses["total"])
    assert criterion.auxiliary_ctc.last_diagnostics["infeasible_indices"] == [1]


def test_invalid_infeasible_policy_is_rejected():
    from src.student_model.architecture.auxiliary_ctc import BranchAuxiliaryCTC

    with pytest.raises(ValueError, match="infeasible_policy"):
        BranchAuxiliaryCTC(4, 5, 4, infeasible_policy="ignore")


@pytest.mark.parametrize("case,message", [("missing", "motion"), ("length", "input_lengths"), ("target_length", "gloss_lengths"), ("blank", "non-blank"), ("shape", "shape")])
def test_invalid_auxiliary_inputs_are_rejected(case, message):
    auxiliary = make_auxiliary()
    features, lengths, targets, target_lengths = batch()
    if case == "missing":
        features.pop("motion")
    elif case == "length":
        lengths[1] = 17
    elif case == "target_length":
        target_lengths[1] = 4
    elif case == "blank":
        targets[0, 0] = 4
    else:
        features["motion"] = torch.randn(2, 3, 4)
    with pytest.raises(ValueError, match=message):
        auxiliary(features, lengths, targets, target_lengths)
