import pytest
import torch

from src.student_model import train_cslt as trainer


def test_overflow_skips_update_reduces_scale_and_next_finite_step_recovers():
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([parameter], lr=.1)
    scaler = torch.amp.GradScaler('cpu', init_scale=8.)
    scaler.scale(parameter.sum()).backward()
    parameter.grad.fill_(float('inf'))
    before = parameter.detach().clone()
    report = trainer.step_optimizer_with_grad_scaler(optimizer, scaler, [parameter])
    assert report['skipped'] and report['nonfinite_gradient_tensors'] == 1
    assert report['scale_before'] == 8 and report['scale_after'] == 4
    torch.testing.assert_close(parameter, before, rtol=0, atol=0)
    assert not optimizer.state
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(parameter.sum()).backward()
    report = trainer.step_optimizer_with_grad_scaler(optimizer, scaler, [parameter])
    assert not report['skipped'] and report['gradient_norm'] == pytest.approx(1.)
    assert parameter.item() < before.item()
    assert optimizer.state[parameter]['step'] == 1


def test_fp32_nonfinite_gradient_still_fails_without_mutating_weights():
    parameter = torch.nn.Parameter(torch.tensor([1.]))
    optimizer = torch.optim.SGD([parameter], lr=.1)
    scaler = torch.amp.GradScaler('cpu', enabled=False)
    parameter.grad = torch.tensor([float('nan')])
    with pytest.raises(RuntimeError, match='Non-finite gradients without AMP'):
        trainer.step_optimizer_with_grad_scaler(optimizer, scaler, [parameter])
    assert parameter.item() == 1


def test_finite_gradients_with_overflowing_norm_still_fail():
    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.SGD([parameter], lr=.1)
    scaler = torch.amp.GradScaler('cpu', init_scale=1.)
    scaler.scale(parameter.sum()).backward()
    parameter.grad.fill_(1e30)
    with pytest.raises(RuntimeError, match='non-finite'):
        trainer.step_optimizer_with_grad_scaler(optimizer, scaler, [parameter])
    torch.testing.assert_close(parameter, torch.ones(2))


def test_overflow_in_one_accumulated_microbatch_skips_entire_update():
    parameter = torch.nn.Parameter(torch.tensor([1.]))
    optimizer = torch.optim.SGD([parameter], lr=.1)
    scaler = torch.amp.GradScaler('cpu', init_scale=4.)
    scaler.scale(parameter.sum()/2).backward()
    scaler.scale(parameter.sum()/2).backward()
    parameter.grad.fill_(float('nan'))
    report = trainer.step_optimizer_with_grad_scaler(optimizer, scaler, [parameter])
    assert report['skipped']
    assert parameter.item() == 1
