import importlib
import math

import pytest


def api():
    return importlib.import_module('src.student_model.tools.cslt_lm_reranking')


def test_lm_training_uses_only_train_and_rejects_overlap():
    index={'a':{'subset':'train','gloss_ids':[0,1]},
           'b':{'subset':'dev','gloss_ids':[1,1]},
           'c':{'subset':'test','gloss_ids':[1,0]}}
    lm,manifest=api().fit_train_lm(index,[0,1],order=2,eval_ids=['b'])
    assert manifest['sample_ids']==['a'] and manifest['num_tokens']==2
    assert lm.sequence_score([0,1])>lm.sequence_score([1,1])
    with pytest.raises(ValueError,match='overlap'):
        api().fit_train_lm(index,[0,1],order=2,eval_ids=['a'])
    changed={**index,'b':{'subset':'dev','gloss_ids':[0,0,0]}}
    other,_=api().fit_train_lm(changed,[0,1],order=2,eval_ids=['b'])
    assert lm.to_dict()==other.to_dict()


@pytest.mark.parametrize('order',[2,3])
def test_backoff_lm_probabilities_normalize_and_roundtrip(order):
    cls=api().BackoffGlossLM
    lm=cls.from_sequences([[0,1],[0,1],[1,1]],vocabulary=[0,1,2],order=order)
    restored=cls.from_dict(lm.to_dict())
    for prefix in [[],[0],[2,2],[1,0]]:
        assert sum(math.exp(lm.log_prob(prefix,t)) for t in [0,1,2,lm.EOS])==pytest.approx(1.)
        for token in [0,1,2,lm.EOS]:
            assert math.isfinite(lm.log_prob(prefix,token))
            assert lm.log_prob(prefix,token)==restored.log_prob(prefix,token)
    assert lm.sequence_score([0,1])==pytest.approx(lm.log_prob([],0)+lm.log_prob([0],1)+lm.log_prob([0,1],lm.EOS))


def test_reranking_can_fix_ambiguity_and_zero_weight_replays_top1():
    a=api();lm=a.BackoffGlossLM.from_sequences([[0,1]]*30+[[0,2]],vocabulary=[0,1,2],order=2)
    candidates=[{'tokens':[0,2],'score':-1.},{'tokens':[0,1],'score':-1.1}]
    assert a.rank_candidates(candidates,lm,lm_weight=0.,word_bonus=0.)[0]['tokens']==[0,2]
    ranked=a.rank_candidates(candidates,lm,lm_weight=.2,word_bonus=0.)
    assert ranked[0]['tokens']==[0,1]
    assert ranked[0]['original_rank']==2
    assert candidates[0]['score']==-1.


def test_ranking_ignores_injected_reference_error_fields_and_preserves_ties():
    a=api();c=[{'tokens':[0],'score':-1.,'errors':99,'reference_ids':[1]},
               {'tokens':[1],'score':-1.,'errors':0,'reference_ids':[1]}]
    assert a.rank_candidates(c,None,lm_weight=0.,word_bonus=0.)[0]['tokens']==[0]
    with pytest.raises(ValueError):a.rank_candidates(c,None,lm_weight=.1,word_bonus=0.)
    with pytest.raises(ValueError):a.rank_candidates(c,None,lm_weight=float('nan'),word_bonus=0.)


def test_grid_has_zero_and_length_only_controls():
    configs=api().default_rerank_configs()
    assert len(configs)==27
    assert configs[0]=={'order':0,'lm_weight':0.,'word_bonus':0.}
    assert any(c['order']==0 and c['word_bonus']>0 for c in configs)


def test_refined_grid_retains_original_controls_and_adds_weaker_lm():
    a=api();configs=a.refined_rerank_configs()
    assert all(c in configs for c in a.default_rerank_configs())
    assert any(c['lm_weight']==.01 and c['word_bonus']==.1 for c in configs)
    assert len(configs)<=65
    assert len({tuple(sorted(c.items())) for c in configs})==len(configs)


def test_crossfit_selects_using_other_fold_only():
    a=api()
    # Each config is perfect on one half, bad on the other: crossfit must expose this.
    errors=[[0,0,2,2],[2,2,0,0]]
    result=a.crossfit_selection(errors,[1,1,1,1],[0,0,1,1])
    assert result['selected_config_by_validation_fold']=={'0':1,'1':0}
    assert result['wer']==200.


def test_experiment_replays_candidates_and_writes_reproducible_selection(tmp_path):
    a=api()
    index={f't{i}':{'subset':'train','gloss_ids':[0,1]} for i in range(30)}
    index.update({'a':{'subset':'dev','gloss_ids':[0,1]},'b':{'subset':'dev','gloss_ids':[0,1]}})
    from src.student_model.tools.cslt_decode_diagnostics import diagnose_nbest
    rows=[diagnose_nbest(sid,[0,1],[{'tokens':[0,2],'score':-1.},{'tokens':[0,1],'score':-1.1}],
                        {0:'A',1:'B',2:'C'},8) for sid in ['a','b']]
    result=a.run_rerank_experiment(index,rows,rows,{0:'A',1:'B',2:'C'},tmp_path/'out')
    assert result['candidate_baseline']['wer']==50.
    assert result['best_full_dev']['wer']==0.
    assert result['crossfit']['wer']==0.
    assert result['lm_training']['2']['num_sentences']==30
    assert len(result['results'])==27
    assert (tmp_path/'out'/'selected_predictions.jsonl').exists()
    assert (tmp_path/'out'/'lm_order_2.json').exists()
    with pytest.raises(FileExistsError):a.run_rerank_experiment(index,rows,rows,{},tmp_path/'out')


def test_candidate_reference_mismatch_is_rejected(tmp_path):
    from src.student_model.tools.cslt_decode_diagnostics import diagnose_nbest
    row=diagnose_nbest('a',[1],[{'tokens':[1],'score':-1.}],{1:'B'},4)
    index={'a':{'subset':'dev','gloss_ids':[0]},'t':{'subset':'train','gloss_ids':[0]}}
    with pytest.raises(ValueError,match='reference'):
        api().run_rerank_experiment(index,[row],[row],{0:'A',1:'B'},tmp_path/'out')
