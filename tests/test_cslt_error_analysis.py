import importlib
import itertools

import pytest
import torch
from torch import nn

from src.student_model import evaluate_cslt as evaluator
from src.student_model.evaluation.cslt_metrics import calculate_edit_distance


def analysis():
    return importlib.import_module('src.student_model.evaluation.error_analysis')


@pytest.mark.parametrize('ref,hyp,expected', [
    ([1, 2], [1, 3], (1, 0, 0)), ([1, 2], [1], (0, 1, 0)),
    ([1], [1, 2], (0, 0, 1)), ([], [2], (0, 0, 1)),
    ([1, 1], [1], (0, 1, 0)), ([], [], (0, 0, 0)),
])
def test_edit_operations(ref, hyp, expected):
    row = analysis().sentence_errors('sample', ref, hyp, {1: 'A', 2: 'B', 3: 'C'}, 20)
    assert tuple(row[k] for k in ('substitutions', 'deletions', 'insertions')) == expected
    assert row['errors'] == sum(expected)


def test_alignment_matches_existing_distance_exhaustively():
    sequences = [list(p) for n in range(4) for p in itertools.product([1, 2], repeat=n)]
    for ref in sequences:
        for hyp in sequences:
            row = analysis().sentence_errors('x', ref, hyp, {})
            assert row['errors'] == calculate_edit_distance(ref, hyp)
            assert sum(op['reference'] is not None for op in row['alignment']) == len(ref)
            assert sum(op['hypothesis'] is not None for op in row['alignment']) == len(hyp)


def test_summary_uses_corpus_word_denominator_and_pairs_by_id():
    a = analysis()
    rows = [a.sentence_errors('a', [1], [2], {}), a.sentence_errors('b', [1]*9, [1]*9, {})]
    summary = a.summarize_errors(rows)
    assert summary['wer'] == 10.0
    assert summary['substitutions'] == 1
    changed = [a.sentence_errors('b', [1]*9, [1]*8, {}), a.sentence_errors('a', [1], [1], {})]
    pairs = a.compare_predictions(rows, changed)
    assert pairs['regressed_sentences'] == 1
    assert pairs['improved_sentences'] == 1
    assert pairs['correct_to_incorrect'] == ['b']
    with pytest.raises(ValueError):
        a.compare_predictions(rows, changed[:1])
    with pytest.raises(ValueError):
        a.compare_predictions(rows, [a.sentence_errors('a', [2], [1], {}), changed[0]])


def test_bn_swap_changes_only_statistics_and_leaves_source_untouched():
    model = nn.Sequential(nn.BatchNorm1d(3), nn.Linear(3, 2))
    original = {k: v.clone() for k, v in model.state_dict().items()}
    source = {k: v.clone()+2 for k, v in original.items()}
    before = {k: v.clone() for k, v in source.items()}
    keys = evaluator.replace_batchnorm_statistics(model, source)
    assert set(keys) == {'0.running_mean', '0.running_var', '0.num_batches_tracked'}
    for k, v in model.state_dict().items():
        assert torch.equal(v, source[k] if k in keys else original[k])
        assert torch.equal(source[k], before[k])


def test_bn_swap_validates_all_buffers_before_mutating():
    model = nn.Sequential(nn.BatchNorm1d(3), nn.BatchNorm1d(3))
    original = {k: v.clone() for k, v in model.state_dict().items()}
    source = {k: v.clone()+2 for k, v in original.items()}
    source['1.running_var'] = torch.ones(4)
    with pytest.raises(ValueError):
        evaluator.replace_batchnorm_statistics(model, source)
    assert all(torch.equal(v, original[k]) for k, v in model.state_dict().items())


def test_evaluator_exports_ids_references_and_predictions_without_changing_metrics():
    class Model(nn.Module):
        def forward(self, joints, bones, motion):
            logits = torch.full((1, 1, 2005), -10.0)
            logits[:, :, 5] = 10.0
            return {'ctc_logits': logits}

    batch = dict(joints=torch.zeros(1, 3, 4, 42, 1), bones=torch.zeros(1, 3, 4, 42, 1),
                 motion=torch.zeros(1, 3, 4, 42, 1), input_lengths=torch.tensor([4]),
                 gloss_ids=torch.tensor([[4]]), gloss_lengths=torch.tensor([1]), vids=['sample'])
    records = []
    model = Model().train()
    metrics = evaluator.evaluate_model(model, [batch], torch.device('cpu'), {4:'A', 5:'B'},
                                       show_progress=False, prediction_records=records)
    assert metrics['wer'] == 100.0
    assert records[0]['sample_id'] == 'sample'
    assert records[0]['reference_ids'] == [4]
    assert records[0]['hypothesis_ids'] == [5]
    assert model.training
