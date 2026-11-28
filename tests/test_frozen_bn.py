import pytest
import torch
from torch import nn

from src.student_model import train_cslt as trainer


def test_fixed_bn_keeps_statistics_but_learns_affine_across_mode_resets():
    model = nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3), nn.Dropout(0.1))
    original = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    reference = trainer.capture_batchnorm_statistics(model)
    for _ in range(2):
        model.train()
        assert trainer.freeze_batchnorm_statistics(model) == 1
        assert model[0].training and model[2].training
        assert model[1].weight.requires_grad and model[1].bias.requires_grad
        optimizer.zero_grad()
        model(torch.randn(4, 3) + 2).sum().backward()
        assert model[1].bias.grad.abs().sum() > 0
        optimizer.step()
        assert trainer.batchnorm_statistics_diagnostics(model, reference)['changed_buffers'] == 0
        model.eval()
    assert not torch.equal(model[1].bias, original['1.bias'])
    for name in ('running_mean', 'running_var', 'num_batches_tracked'):
        assert torch.equal(getattr(model[1], name), original['1.' + name])


def test_diagnostics_detect_running_statistics_changes():
    model = nn.BatchNorm1d(3)
    reference = trainer.capture_batchnorm_statistics(model)
    model.train()(torch.randn(4, 3) + 3)
    assert trainer.batchnorm_statistics_diagnostics(model, reference)['changed_buffers'] > 0


def test_fixed_bn_rejects_untracked_statistics():
    with pytest.raises(ValueError, match='running statistics'):
        trainer.freeze_batchnorm_statistics(nn.BatchNorm1d(3, track_running_stats=False))


def test_bn_freezing_is_opt_in():
    parser = trainer.build_arg_parser()
    assert parser.parse_args([]).freeze_bn_stats is False
    assert parser.parse_args(['--freeze_bn_stats']).freeze_bn_stats is True
