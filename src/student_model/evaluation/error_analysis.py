"""Deterministic word edit alignments and paired CSL-Daily diagnostics.

Equal-cost paths prefer diagonal (match/substitution), deletion, then insertion.
S/D/I counts can depend on this convention; total edit distance does not.
"""
from collections import Counter


def sentence_errors(sample_id, reference, hypothesis, vocabulary, input_frames=None):
    reference, hypothesis = list(reference), list(hypothesis)
    n, m = len(reference), len(hypothesis)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i-1][j-1] + (reference[i-1] != hypothesis[j-1]),
                           dp[i-1][j] + 1, dp[i][j-1] + 1)
    alignment = []
    i, j = n, m
    while i or j:
        if i and j and dp[i][j] == dp[i-1][j-1] + (reference[i-1] != hypothesis[j-1]):
            op = 'match' if reference[i-1] == hypothesis[j-1] else 'substitution'
            ref, hyp = reference[i-1], hypothesis[j-1]
            i, j = i-1, j-1
        elif i and dp[i][j] == dp[i-1][j] + 1:
            op, ref, hyp = 'deletion', reference[i-1], None
            i -= 1
        else:
            op, ref, hyp = 'insertion', None, hypothesis[j-1]
            j -= 1
        alignment.append(dict(operation=op, reference=ref, hypothesis=hyp))
    alignment.reverse()
    counts = Counter(x['operation'] for x in alignment)
    return dict(sample_id=sample_id, reference_ids=reference, hypothesis_ids=hypothesis,
                reference_words=[vocabulary.get(t, str(t)) for t in reference],
                hypothesis_words=[vocabulary.get(t, str(t)) for t in hypothesis],
                input_frames=input_frames, reference_length=n, hypothesis_length=m,
                errors=dp[n][m], substitutions=counts['substitution'],
                deletions=counts['deletion'], insertions=counts['insertion'],
                wer=100 * dp[n][m] / n if n else None, alignment=alignment)


def _totals(rows):
    result = {k: sum(r[k] for r in rows) for k in
              ('reference_length', 'hypothesis_length', 'errors', 'substitutions', 'deletions', 'insertions')}
    result.update(num_sentences=len(rows), exact_sentences=sum(r['errors'] == 0 for r in rows))
    n = result['reference_length']
    result['wer'] = 100 * result['errors'] / n if n else None
    for key in ('substitutions', 'deletions', 'insertions'):
        result[key + '_rate'] = 100 * result[key] / n if n else None
    return result


def summarize_errors(rows):
    result = _totals(rows)
    result['reference_length_buckets'] = {
        name: _totals([r for r in rows if lo <= r['reference_length'] <= hi])
        for name, lo, hi in [('1-5', 1, 5), ('6-10', 6, 10), ('11+', 11, float('inf'))]
    }
    vocabulary = {}
    for row in rows:
        vocabulary.update(zip(row['reference_ids'], row['reference_words']))
        vocabulary.update(zip(row['hypothesis_ids'], row['hypothesis_words']))
    confusion = Counter((op['reference'], op['hypothesis'])
                        for r in rows for op in r['alignment'] if op['operation'] == 'substitution')
    result['top_substitutions'] = [dict(reference_id=a, hypothesis_id=b,
        reference=vocabulary[a], hypothesis=vocabulary[b], count=count)
        for (a, b), count in confusion.most_common(30)]
    for label, field in [('deletion', 'reference'), ('insertion', 'hypothesis')]:
        counts = Counter(op[field] for r in rows for op in r['alignment'] if op['operation'] == label)
        result['top_' + label + 's'] = [dict(token_id=t, token=vocabulary[t], count=c)
                                       for t, c in counts.most_common(30)]
    return result


def compare_predictions(anchor, candidate):
    left = {r['sample_id']: r for r in anchor}
    right = {r['sample_id']: r for r in candidate}
    if len(left) != len(anchor) or len(right) != len(candidate) or left.keys() != right.keys():
        raise ValueError('Paired predictions must have the same unique sample IDs')
    pairs = []
    for key, original in left.items():
        new = right[key]
        if original['reference_ids'] != new['reference_ids']:
            raise ValueError(f'Paired reference mismatch: {key}')
        pairs.append(dict(sample_id=key, anchor_errors=original['errors'],
                          candidate_errors=new['errors'], delta_errors=new['errors']-original['errors'],
                          reference=original['reference_words'], anchor_hypothesis=original['hypothesis_words'],
                          candidate_hypothesis=new['hypothesis_words']))
    return dict(improved_sentences=sum(p['delta_errors'] < 0 for p in pairs),
                regressed_sentences=sum(p['delta_errors'] > 0 for p in pairs),
                unchanged_error_sentences=sum(p['delta_errors'] == 0 for p in pairs),
                delta_errors=sum(p['delta_errors'] for p in pairs),
                correct_to_incorrect=[p['sample_id'] for p in pairs if p['anchor_errors']==0 and p['candidate_errors']>0],
                incorrect_to_correct=[p['sample_id'] for p in pairs if p['anchor_errors']>0 and p['candidate_errors']==0],
                sentences=sorted(pairs, key=lambda p: (-p['delta_errors'], p['sample_id'])))
