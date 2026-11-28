import pytest
import torch
from src.student_model.tools.cslt_padding_probe import probe_padding


class TemporalMean(torch.nn.Module):
    def forward(self, joints, bones, motion):
        x = joints.mean((1, 3))[:, ::4, None]
        x = x + joints.mean((1, 2, 3))[:, None, None]
        return {'encoder_feat': x, 'ctc_logits': torch.cat([x, -x], -1)}


def test_padding_is_separated_from_partner_effect_and_modes_restored():
    model = TemporalMean().train()
    inputs = {k: torch.ones(1, 1, 5, 1) for k in ('joints', 'bones', 'motion')}
    partner = {k: torch.full((1, 1, 9, 1), 3.) for k in inputs}
    result = probe_padding(model, inputs, partner)
    assert model.training
    assert result['valid_steps'] == 2
    assert result['padding']['ctc_logits']['max_abs'] > .4
    assert result['partner']['ctc_logits']['max_abs'] == 0
    assert result['logits']['single'].shape == (2, 2)
    assert not result['logits']['single'].requires_grad


def test_rejects_shorter_partner():
    inputs = {k: torch.ones(1, 1, 5, 1) for k in ('joints', 'bones', 'motion')}
    with pytest.raises(ValueError, match='longer'):
        probe_padding(TemporalMean(), inputs, inputs)


def test_failure_restores_mode():
    class Bad(TemporalMean):
        def forward(self, **kwargs):
            raise RuntimeError('bad')
    model = Bad().train()
    inputs = {k: torch.ones(1, 1, 5, 1) for k in ('joints', 'bones', 'motion')}
    partner = {k: torch.ones(1, 1, 9, 1) for k in inputs}
    with pytest.raises(RuntimeError, match='bad'):
        probe_padding(model, inputs, partner)
    assert model.training


def test_detects_partner_dependence_with_real_five_dimensional_inputs():
    class CrossBatch(TemporalMean):
        def forward(self, joints, **kwargs):
            x = joints.mean((1, 3, 4))[:, ::4, None] + joints.mean()
            return {'encoder_feat': x, 'ctc_logits': torch.cat([x, -x], -1)}
    inputs = {k: torch.ones(1, 3, 5, 21, 2) for k in ('joints', 'bones', 'motion')}
    partner = {k: torch.full((1, 3, 9, 21, 2), 3.) for k in inputs}
    result = probe_padding(CrossBatch(), inputs, partner)
    assert result['partner']['ctc_logits']['mean_abs'] > 1


def test_rejects_nonfinite_output_and_restores_mode():
    class Nonfinite(TemporalMean):
        def forward(self, **kwargs):
            return {k: torch.full((1, 2, 2), float('nan')) for k in ('encoder_feat', 'ctc_logits')}
    inputs = {k: torch.ones(1, 1, 5, 1) for k in ('joints', 'bones', 'motion')}
    partner = {k: torch.ones(1, 1, 9, 1) for k in inputs}
    model = Nonfinite().train()
    with pytest.raises(ValueError, match='Nonfinite'):
        probe_padding(model, inputs, partner)
    assert model.training
