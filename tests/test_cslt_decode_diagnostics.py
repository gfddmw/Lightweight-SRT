import copy
import importlib
import itertools
import math
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from src.student_model.tools import cslt_logit_cache as cache_tools
from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_nbest_decode


def diagnostics():
    return importlib.import_module('src.student_model.tools.cslt_decode_diagnostics')


def fixture_cache():
    return {
        'schema_version': 2, 'kind': 'raw_ctc_logits', 'precision': 'fp32',
        'provenance': {'checkpoint_sha256': 'test', 'subset': 'dev'},
        'blank_id': 2, 'num_classes': 3, 'vocabulary': {0: 'A', 1: 'B'},
        'records': [dict(sample_id='a', input_frames=5, reference_ids=[0, 1],
                         logits=torch.tensor([[4., -2., 0.], [-2., 0., 1.]])),
                    dict(sample_id='b', input_frames=1, reference_ids=[1],
                         logits=torch.tensor([[-2., 4., 0.]]))],
    }


def test_raw_cache_roundtrip_reuse_and_identity_rejection(tmp_path):
    payload = fixture_cache()
    path = tmp_path / 'cache.pt'
    cache_tools.save_raw_logit_cache(payload, path)
    result = cache_tools.load_raw_logit_cache(path, expected_provenance=payload['provenance'])
    assert torch.equal(result['records'][0]['logits'], payload['records'][0]['logits'])
    with pytest.raises(FileExistsError):
        cache_tools.save_raw_logit_cache(payload, path)
    with pytest.raises(ValueError, match='provenance'):
        cache_tools.load_raw_logit_cache(path, expected_provenance={'checkpoint_sha256': 'other'})


@pytest.mark.parametrize('corruption', ['fp16', 'nan', 'duplicate', 'length', 'blank_reference', 'old'])
def test_raw_cache_rejects_invalid_or_old_payload(corruption):
    p = fixture_cache()
    if corruption == 'fp16': p['records'][0]['logits'] = p['records'][0]['logits'].half()
    if corruption == 'nan': p['records'][0]['logits'][0, 0] = float('nan')
    if corruption == 'duplicate': p['records'][1]['sample_id'] = 'a'
    if corruption == 'length': p['records'][0]['input_frames'] = 99
    if corruption == 'blank_reference': p['records'][0]['reference_ids'] = [2]
    if corruption == 'old': p['schema_version'] = 1
    with pytest.raises(ValueError): cache_tools.validate_raw_logit_cache(p)


def test_extraction_trims_without_quantizing_and_checks_sample_coverage():
    class Model(torch.nn.Module):
        def forward(self, **kwargs):
            return {'ctc_logits': torch.tensor([[[0.1234567, 2., 0.], [9., 0., 0.]]])}
    batch = dict(joints=torch.zeros(1, 3, 4, 42, 1), bones=torch.zeros(1, 3, 4, 42, 1),
                 motion=torch.zeros(1, 3, 4, 42, 1), input_lengths=torch.tensor([4]),
                 gloss_ids=torch.tensor([[1]]), gloss_lengths=torch.tensor([1]), vids=['a'])
    model = Model().train()
    result = cache_tools.extract_raw_logit_cache(model=model, dataloader=[batch], device='cpu',
        provenance={'subset': 'dev'}, expected_sample_ids=['a'], blank_id=2, vocabulary={0:'A',1:'B'})
    assert model.training
    assert result['records'][0]['logits'].shape == (1, 3)
    assert result['records'][0]['logits'][0, 0].item() == torch.tensor(0.1234567).item()
    with pytest.raises(ValueError, match='sample'):
        cache_tools.extract_raw_logit_cache(model=model, dataloader=[batch, batch], device='cpu',
            provenance={'subset': 'dev'}, expected_sample_ids=['a', 'b'], blank_id=2, vocabulary={})


def test_nbest_scores_match_exhaustive_ctc_paths_including_repeated_words():
    logits = torch.tensor([[1., 0., 2.], [0., 2., 1.], [2., 0., 1.]])
    mass = {}
    probs = logits.softmax(-1)
    for path in itertools.product(range(3), repeat=3):
        collapsed = tuple(t for i,t in enumerate(path) if t != 2 and (i == 0 or t != path[i-1]))
        mass[collapsed] = mass.get(collapsed, 0.) + math.prod(probs[i,t].item() for i,t in enumerate(path))
    result = ctc_prefix_beam_nbest_decode(logits, blank_id=2, beam_width=100, nbest_size=100, token_top_k=3)
    finite = [r for r in result if math.isfinite(r['score'])]
    assert {tuple(r['tokens']) for r in finite} == set(mass)
    for row in finite:
        assert math.exp(row['score']) == pytest.approx(mass[tuple(row['tokens'])], rel=1e-6)


def test_nbest_diagnosis_counts_repeated_occurrences_and_keeps_top1():
    candidates = [{'tokens':[0], 'score':-1.}, {'tokens':[0,0], 'score':-2.}]
    row = diagnostics().diagnose_nbest('x', [0,0], candidates, {0:'A'}, 12)
    assert row['top1']['deletions'] == 1
    assert row['oracle']['errors'] == 0 and row['oracle_rank'] == 2
    assert row['recoverable_top1_deletion_positions'] == [0]
    assert row['top1']['hypothesis_ids'] == [0]
    assert row['candidate_count'] == 2


def test_deletion_recovery_requires_correct_occurrence_not_just_longer_hypothesis():
    row = diagnostics().diagnose_nbest('x', [0,1],
        [{'tokens':[0], 'score':-1.}, {'tokens':[0,0], 'score':-2.}], {0:'A',1:'B'}, 8)
    assert row['recoverable_top1_deletion_positions'] == []


def test_cached_decode_does_not_depend_on_ground_truth_or_mutate_logits():
    d = diagnostics();payload = fixture_cache();before = payload['records'][0]['logits'].clone()
    config = dict(d.BASELINE, beam_width=3, token_top_k=3)
    summary, rows = d.evaluate_cached_logits(payload, config, nbest_size=3)
    changed = copy.deepcopy(payload);changed['records'][0]['reference_ids'] = [1,1,1]
    _, different = d.evaluate_cached_logits(changed, config, nbest_size=3)
    assert rows[0]['candidates'] == different[0]['candidates']
    assert torch.equal(payload['records'][0]['logits'], before)
    assert summary['top1']['wer'] == pytest.approx(100*sum(r['top1']['errors'] for r in rows)/3)
    assert summary['oracle']['wer'] <= summary['top1']['wer']
    assert summary['oracle_is_diagnostic_only'] is True


def test_default_search_is_small_unique_and_includes_exact_baseline():
    d=diagnostics();configs=d.default_search_configs()
    assert configs[0] == d.BASELINE
    assert 1 < len(configs) <= 12
    assert len({tuple(sorted(c.items())) for c in configs}) == len(configs)


def test_search_selects_top1_not_oracle_and_refuses_baseline_mismatch(tmp_path):
    d=diagnostics();payload=fixture_cache();configs=[dict(d.BASELINE,beam_width=3,token_top_k=3),
                                                  dict(d.BASELINE,beam_width=3,token_top_k=3,word_bonus=2.)]
    result=d.run_search(payload, configs, tmp_path/'search', nbest_size=3)
    assert result['best_top1']['wer'] == min(r['top1']['wer'] for r in result['results'])
    assert (tmp_path/'search'/'baseline.nbest.jsonl').exists()
    with pytest.raises(ValueError,match='baseline'):
        d.run_search(payload, configs, tmp_path/'bad', nbest_size=3, expected_baseline_wer=-1.)
    assert not (tmp_path/'bad'/'summary.json').exists()
    with pytest.raises(FileExistsError):d.run_search(payload, configs, tmp_path/'search', nbest_size=3)


def test_cli_runs_cache_only_search_and_marks_partial_data(tmp_path):
    payload=fixture_cache();payload['provenance']['full_dev']=False
    path=tmp_path/'raw.pt';cache_tools.save_raw_logit_cache(payload,path)
    command=[sys.executable,'scripts/evaluation/search_cslt_decoding.py','search',
             '--cache',str(path),'--output-dir',str(tmp_path/'out'),'--baseline-only',
             '--allow-partial','--torch-threads','1']
    run=subprocess.run(command,cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True)
    assert run.returncode == 0, run.stderr
    result=json.loads((tmp_path/'out'/'summary.json').read_text(encoding='utf-8'))
    assert result['provenance']['full_dev'] is False
    assert result['baseline_verified'] is False
    assert result['cache_identity']['sha256'] == cache_tools.sha256_file(path)


def test_cli_rejects_partial_cache_by_default(tmp_path):
    p=fixture_cache();p['provenance']['full_dev']=False
    cache_tools.save_raw_logit_cache(p,tmp_path/'raw.pt')
    run=subprocess.run([sys.executable,'scripts/evaluation/search_cslt_decoding.py','search',
        '--cache',str(tmp_path/'raw.pt'),'--output-dir',str(tmp_path/'out')],
        cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True)
    assert run.returncode != 0 and 'partial' in run.stderr.lower()
    assert not (tmp_path/'out').exists()
