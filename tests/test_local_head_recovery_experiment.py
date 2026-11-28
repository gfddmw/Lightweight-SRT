import pytest
from scripts.train.run_cslt_local_head_recovery import build_commands


def test_only_head_initialization_changes(tmp_path):
    commands=build_commands(tmp_path,epochs=5,smoke=False)
    a=list(commands['fresh']);b=list(commands['restored'])
    flag='--load_local_gloss_checkpoint';i=b.index(flag)
    assert 'epoch_6_' in b[i+1]
    del b[i:i+2]
    for c in [a,b]:
        c[c.index('--work_dir')+1]='OUTPUT'
        assert c[c.index('--mwer_weight')+1]=='0.0'
        assert c[c.index('--local_gloss_weight')+1]=='0.05'
    assert a==b


def test_short_runs_still_two_optimizer_updates(tmp_path):
    for c in build_commands(tmp_path,epochs=5,smoke=True).values():
        assert c[c.index('--max_train_batches')+1]=='32'
        assert c[c.index('--accumulation_steps')+1]=='16'
        assert c[c.index('--batch_size')+1]=='2'
