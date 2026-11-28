"""Small decode-only searches; GT oracle scores are diagnostic, never predictions."""
import json
import math
import time
from pathlib import Path

from src.student_model.evaluate_cslt import calibrate_ctc_logits
from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_nbest_decode
from src.student_model.evaluation.error_analysis import summarize_errors, sentence_errors, compare_predictions
from src.student_model.tools.cslt_logit_cache import validate_raw_logit_cache


BASELINE = dict(temperature=1.9, blank_bias=-0.12, beam_width=10, token_top_k=12,
                word_bonus=0.0, lm_weight=0.0)


def default_search_configs():
    """Nine prespecified one-factor-at-a-time settings, including the anchor."""
    configs = [dict(BASELINE)]
    for key, values in [('blank_bias', [-0.24, 0.0]), ('word_bonus', [0.1, 0.2]),
                        ('beam_width', [25, 50]), ('token_top_k', [24, 50])]:
        configs.extend(dict(BASELINE, **{key: value}) for value in values)
    return configs


def validate_config(config):
    if set(config) != set(BASELINE):
        raise ValueError(f'Decode config must have exactly {sorted(BASELINE)}')
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in config.values()):
        raise ValueError('Decode settings must be finite numbers')
    if config['temperature'] <= 0 or config['lm_weight'] != 0:
        raise ValueError('Positive temperature and no LM are required for this search')
    for key in ['beam_width', 'token_top_k']:
        if not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')


def _reference_positions(row, operation):
    positions, index = set(), 0
    for item in row['alignment']:
        if item['reference'] is not None:
            if item['operation'] == operation:
                positions.add(index)
            index += 1
    return positions


def diagnose_nbest(sample_id, reference, candidates, vocabulary, input_frames):
    """Score already-decoded candidates; no reference enters beam generation.

    Recovery means an exact match at the same reference occurrence in at least
    one candidate's deterministic edit alignment. Union recovery can combine
    incompatible hypotheses; it is not an attainable recognition score.
    """
    candidates = [c for c in candidates if math.isfinite(c['score'])]
    if not candidates:
        raise ValueError('No finite N-best candidates')
    if len({tuple(c['tokens']) for c in candidates}) != len(candidates):
        raise ValueError('N-best hypotheses must be unique')
    if any(a['score'] < b['score'] for a, b in zip(candidates, candidates[1:])):
        raise ValueError('N-best candidates must be score ordered')
    rows = [sentence_errors(sample_id, reference, c['tokens'], vocabulary, input_frames)
            for c in candidates]
    oracle_index = min(range(len(rows)), key=lambda i: rows[i]['errors'])
    deleted = _reference_positions(rows[0], 'deletion')
    matched = set().union(*(_reference_positions(r, 'match') for r in rows))
    recoverable = sorted(deleted & matched)
    return dict(sample_id=sample_id, candidate_count=len(rows), candidates=candidates,
        candidate_errors=[dict(rank=i+1, errors=r['errors'], substitutions=r['substitutions'],
                              deletions=r['deletions'], insertions=r['insertions']) for i,r in enumerate(rows)],
        top1=rows[0], oracle=rows[oracle_index], oracle_rank=oracle_index+1,
        exact_reference_in_nbest=any(r['errors'] == 0 for r in rows),
        top1_deletion_positions=sorted(deleted),
        recoverable_top1_deletion_positions=recoverable,
        persistent_top1_deletion_positions=sorted(deleted-matched))


def evaluate_cached_logits(cache, config, nbest_size=10, progress=None):
    validate_config(config)
    if not isinstance(nbest_size, int) or nbest_size <= 0:
        raise ValueError('nbest_size must be positive')
    rows = []
    decode_seconds = 0.0
    started = time.perf_counter()
    for record in cache['records']:
        tick = time.perf_counter()
        calibrated = calibrate_ctc_logits(record['logits'], blank_id=cache['blank_id'],
            temperature=config['temperature'], blank_bias=config['blank_bias'])
        candidates = ctc_prefix_beam_nbest_decode(calibrated, blank_id=cache['blank_id'],
            beam_width=config['beam_width'], token_top_k=config['token_top_k'],
            word_bonus=config['word_bonus'], nbest_size=min(nbest_size, config['beam_width']))
        decode_seconds += time.perf_counter()-tick
        rows.append(diagnose_nbest(record['sample_id'], record['reference_ids'], candidates,
                                  cache['vocabulary'], record['input_frames']))
        if progress is not None:
            progress(len(rows), len(cache['records']))
    top1 = summarize_errors([r['top1'] for r in rows])
    oracle = summarize_errors([r['oracle'] for r in rows])
    deleted = sum(len(r['top1_deletion_positions']) for r in rows)
    recovered = sum(len(r['recoverable_top1_deletion_positions']) for r in rows)
    result = dict(config=dict(config), nbest_size_requested=nbest_size,
        nbest_size_effective=min(nbest_size, config['beam_width']), top1=top1, oracle=oracle,
        oracle_is_diagnostic_only=True, oracle_gap_pp=top1['wer']-oracle['wer'] if top1['wer'] is not None else None,
        exact_reference_in_nbest=sum(r['exact_reference_in_nbest'] for r in rows),
        top1_deleted_occurrences=deleted, recoverable_deleted_occurrences_union=recovered,
        persistent_deleted_occurrences=deleted-recovered,
        deletion_recovery_fraction=recovered/deleted if deleted else None,
        recovery_definition='Exact reference-occurrence matches across candidates; union is diagnostic only and alignment dependent.',
        decode_seconds=decode_seconds, decode_ms_per_sample=1000*decode_seconds/len(rows),
        elapsed_seconds=time.perf_counter()-started)
    result['deletion_recovery_by_length'] = {}
    for label, lo, hi in [('1-5',1,5), ('6-10',6,10), ('11+',11,float('inf'))]:
        group=[r for r in rows if lo <= r['top1']['reference_length'] <= hi]
        result['deletion_recovery_by_length'][label] = dict(num_sentences=len(group),
            deleted=sum(len(r['top1_deletion_positions']) for r in group),
            recovered_union=sum(len(r['recoverable_top1_deletion_positions']) for r in group))
    return result, rows


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temp.replace(path)


def run_search(cache, configs, output_dir, *, nbest_size=10, expected_baseline_wer=None,
               reference_predictions=None, progress=None, cache_identity=None):
    validate_raw_logit_cache(cache)
    if not configs:
        raise ValueError('At least one baseline config is required')
    for config in configs:
        validate_config(config)
    if len({json.dumps(c,sort_keys=True) for c in configs}) != len(configs):
        raise ValueError('Duplicate search configs')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    status = dict(status='running', configs=configs, completed_configs=0,
                  cache_identity=cache_identity, provenance=cache['provenance'])
    write_json(output_dir/'status.json', status)
    results, baseline_rows = [], None
    try:
        for index, config in enumerate(configs):
            label = 'baseline' if index == 0 else f'config_{index:02d}'
            status.update(active_config=label)
            write_json(output_dir/'status.json', status)
            def report(done, total):
                if done == total or done % 100 == 0:
                    status.update(samples_done=done, samples_total=total)
                    write_json(output_dir/'status.json', status)
                    if progress is not None:
                        progress(label, done, total)
            summary, rows = evaluate_cached_logits(cache, config, nbest_size, report)
            predictions = [r['top1'] for r in rows]
            if index == 0:
                if expected_baseline_wer is not None and (summary['top1']['wer'] is None or
                        abs(summary['top1']['wer']-expected_baseline_wer) > 1e-8):
                    raise ValueError(f'Cached baseline WER mismatch: {summary["top1"]["wer"]} != {expected_baseline_wer}')
                if reference_predictions is not None:
                    compare_predictions(reference_predictions, predictions)
                    expected = {r['sample_id']:r for r in reference_predictions}
                    if any(r['hypothesis_ids'] != expected[r['sample_id']]['hypothesis_ids'] for r in predictions):
                        raise ValueError('Cached baseline predictions differ from direct evaluation')
                baseline_rows = predictions
            else:
                summary['paired_vs_baseline'] = compare_predictions(baseline_rows, predictions)
            summary['label'] = label
            summary['delta_vs_baseline_pp'] = summary['top1']['wer']-results[0]['top1']['wer'] if results else 0.0
            with (output_dir/f'{label}.nbest.jsonl').open('x',encoding='utf-8') as handle:
                for row in rows:
                    handle.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            write_json(output_dir/f'{label}.json', summary)
            results.append(summary)
            status.update(completed_configs=len(results))
            write_json(output_dir/'status.json', status)
        best = min(results, key=lambda r:r['top1']['wer'])
        result = dict(status='completed', selection_metric='top1_corpus_wer',
            oracle_is_diagnostic_only=True, baseline_verified=expected_baseline_wer is not None,
            predictions_verified=reference_predictions is not None, cache_identity=cache_identity,
            provenance=cache['provenance'], results=results,
            best_top1=dict(label=best['label'],wer=best['top1']['wer'],config=best['config'],
                           delta_vs_baseline_pp=best['delta_vs_baseline_pp']))
        write_json(output_dir/'summary.json', result)
        status.update(status='completed',active_config=None)
        write_json(output_dir/'status.json', status)
        return result
    except Exception as error:
        status.update(status='failed',error=str(error))
        write_json(output_dir/'status.json', status)
        raise
