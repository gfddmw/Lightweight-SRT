from pathlib import Path
from scripts.train.run_cslt_mwer_experiment import build_commands, validate_probe
import pytest


def test_matched_commands_change_only_mwer_weight_and_output(tmp_path):
    cmds=build_commands(tmp_path,weight=.125,epochs=5,smoke=False)
    a,b=cmds['control'],cmds['mwer']
    def recipe(c):
        c=list(c)
        for flag in ['--work_dir','--mwer_weight']:c[c.index(flag)+1]='DIFF'
        return c
    assert recipe(a)==recipe(b)
    assert a[a.index('--local_gloss_weight')+1]=='0.05'
    assert b[b.index('--mwer_weight')+1]=='0.125'
    assert b[b.index('--epochs')+1]=='5'


def test_probe_cannot_be_dev_or_unfinished():
    with pytest.raises(ValueError):validate_probe({'status':'running'}, {})


def test_smoke_two_updates_budget(tmp_path):
    for c in build_commands(tmp_path,weight=.1,epochs=5,smoke=True).values():
        assert c[c.index('--max_train_batches')+1]=='32'
        assert c[c.index('--batch_size')+1]=='2'
        assert c[c.index('--accumulation_steps')+1]=='16'


def test_probe_coefficient_rule_and_encoder_gate():
    from scripts.evaluation.probe_cslt_mwer import choose_weight
    row=dict(risk_varied=True,mwer=-.1,gt_ctc=1.,mwer_gradient_norm=2.,
             gt_gradient_norm=4.,encoder_gradient_norm=1.)
    assert choose_weight([dict(row) for _ in range(8)])==pytest.approx(.2)
    with pytest.raises(ValueError,match='encoder'):
        choose_weight([dict(row,encoder_gradient_norm=0.) for _ in range(8)])
    with pytest.raises(ValueError,match='finite'):
        choose_weight([dict(row,mwer_gradient_norm=float('nan')) for _ in range(8)])


def test_candidate_gate_recomputes_risk_and_rejects_empty_rows():
    from scripts.train.run_cslt_mwer_experiment import validate_candidate_risks
    row=dict(input_frames=8,reference_ids=[4],hypotheses=[[4],[5]],risk_varied=True,
        diagnostics=dict(total_samples=1,total_candidates=2,accepted_candidates=2,
                         filtered_candidates=0,gt_tokens=1,risk_varied_samples=1,
                         expected_errors=.25,entropy_sum=.5))
    validate_candidate_risks(row)
    with pytest.raises(ValueError,match='count'):
        validate_candidate_risks(dict(row,hypotheses=[]))
    with pytest.raises(ValueError,match='reproduce'):
        validate_candidate_risks(dict(row,risk_varied=False))
