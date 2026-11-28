"""Train-only gloss n-gram LMs and reference-free N-best rescoring."""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math


class BackoffGlossLM:
    """Interpolated count LM: Witten-Bell weights, add-alpha unigram base.

    For an observed history, P(w|h)=(count(h,w)+T(h)*P(w|suffix(h))) /
    (N(h)+T(h)). Unseen histories use the lower order distribution directly.
    The fixed vocabulary includes all decoder nonblank classes plus EOS.
    """
    BOS, EOS = -1, -2

    def __init__(self, vocabulary, order, alpha, counts):
        self.vocabulary = frozenset(vocabulary)
        if order not in (2, 3) or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError('Expected order 2/3 and positive finite unigram alpha')
        if not self.vocabulary or any(not isinstance(t, int) or t < 0 for t in self.vocabulary):
            raise ValueError('Vocabulary must contain nonnegative token IDs')
        self.order, self.alpha, self.counts = order, alpha, counts
        self.totals = [{h:sum(c.values()) for h,c in level.items()} for level in counts]
        self.types = [{h:len(c) for h,c in level.items()} for level in counts]
        if not self.totals[0].get((), 0):
            raise ValueError('LM needs training sequences')

    @classmethod
    def from_sequences(cls, sequences, *, vocabulary, order=2, alpha=0.1):
        if order not in (2,3):
            raise ValueError('Expected order 2 or 3')
        vocabulary = frozenset(vocabulary)
        counts = [defaultdict(Counter) for _ in range(order)]
        for sequence in sequences:
            sequence=list(sequence)
            if any(t not in vocabulary for t in sequence):
                raise ValueError('Training token outside fixed vocabulary')
            for i,token in enumerate(sequence+[cls.EOS]):
                prefix=sequence[:i]
                for n in range(1,order+1):
                    history=tuple(([cls.BOS]*(n-1)+prefix)[-(n-1):]) if n>1 else ()
                    counts[n-1][history][token]+=1
        return cls(vocabulary,order,alpha,[dict(c) for c in counts])

    @lru_cache(maxsize=250000)
    def _probability(self, order, context, token):
        counts=self.counts[order-1].get(context,{})
        total=self.totals[order-1].get(context,0)
        if order==1:
            return (counts.get(token,0)+self.alpha)/(total+self.alpha*(len(self.vocabulary)+1))
        lower=self._probability(order-1,context[1:],token)
        if not total:
            return lower
        types=self.types[order-1][context]
        return (counts.get(token,0)+types*lower)/(total+types)

    def log_prob(self, prefix, token):
        if token!=self.EOS and token not in self.vocabulary:
            raise ValueError('Candidate token outside fixed LM vocabulary')
        context=tuple(([self.BOS]*(self.order-1)+list(prefix))[-(self.order-1):])
        return math.log(self._probability(self.order,context,token))

    def sequence_score(self, tokens):
        return sum(self.log_prob(tokens[:i],t) for i,t in enumerate(list(tokens)+[self.EOS]))

    def to_dict(self):
        return dict(schema_version=1, kind='interpolated_gloss_ngram', order=self.order,
            alpha=self.alpha, vocabulary=sorted(self.vocabulary),
            counts=[[[list(h),sorted(c.items())] for h,c in sorted(level.items())]
                    for level in self.counts])

    @classmethod
    def from_dict(cls, value):
        if value.get('schema_version')!=1 or value.get('kind')!='interpolated_gloss_ngram':
            raise ValueError('Invalid LM artifact schema')
        counts=[{tuple(h):Counter(dict(items)) for h,items in level} for level in value['counts']]
        if len(counts)!=value['order']:
            raise ValueError('LM order/count mismatch')
        return cls(value['vocabulary'],value['order'],value['alpha'],counts)


def fit_train_lm(index, vocabulary, *, order, eval_ids):
    samples=sorted((sid,list(row['gloss_ids'])) for sid,row in index.items() if row['subset']=='train')
    ids=[sid for sid,_ in samples]
    if set(ids)&set(eval_ids):
        raise ValueError('Training/evaluation sample ID overlap')
    if not samples:
        raise ValueError('No train split examples')
    lm=BackoffGlossLM.from_sequences([seq for _,seq in samples],vocabulary=vocabulary,order=order)
    manifest=dict(subset='train',sample_ids=ids,num_sentences=len(ids),
        num_tokens=sum(len(seq) for _,seq in samples),
        training_sequences_sha256=hashlib.sha256(json.dumps(samples,separators=(',',':')).encode()).hexdigest(),
        order=order,unigram_alpha=lm.alpha)
    return lm,manifest


def rank_candidates(candidates, lm, *, lm_weight, word_bonus):
    if not math.isfinite(lm_weight) or lm_weight<0 or not math.isfinite(word_bonus):
        raise ValueError('Rescoring weights must be finite and LM weight nonnegative')
    if lm_weight and lm is None:
        raise ValueError('Nonzero LM weight requires an LM')
    result=[]
    for i,c in enumerate(candidates):
        if not math.isfinite(c['score']):
            raise ValueError('Candidate scores must be finite')
        language_score=lm.sequence_score(c['tokens']) if lm is not None else 0.
        score=c['score']+lm_weight*language_score+word_bonus*len(c['tokens'])
        result.append(dict(tokens=list(c['tokens']),score=score,acoustic_score=c['score'],
                           lm_score=language_score,original_rank=i+1))
    if not result:
        raise ValueError('No candidates to rank')
    return sorted(result,key=lambda c:c['score'],reverse=True)


def default_rerank_configs():
    controls=[dict(order=0,lm_weight=0.,word_bonus=b) for b in [0.,0.5,1.]]
    return controls+[dict(order=n,lm_weight=w,word_bonus=b)
        for n in [2,3] for w in [.05,.1,.2,.4] for b in [0.,.5,1.]]


def refined_rerank_configs():
    """One bounded follow-up when the best nonzero LM weight hits 0.05."""
    configs=default_rerank_configs()
    extra=[dict(order=0,lm_weight=0.,word_bonus=b) for b in [.1,.2,.3]]
    extra += [dict(order=n,lm_weight=w,word_bonus=b)
              for n in [2,3] for w in [.01,.02,.03,.05] for b in [0.,.1,.2,.3]]
    for config in extra:
        if config not in configs:configs.append(config)
    return configs


def crossfit_selection(errors_by_config, reference_lengths, folds):
    """Tune on one fixed half, predict the other; each example scored once."""
    if set(folds)!={0,1} or len(reference_lengths)!=len(folds):
        raise ValueError('Expected two nonempty validation folds')
    if not errors_by_config or any(len(row)!=len(folds) for row in errors_by_config):
        raise ValueError('Error matrix length mismatch')
    chosen={};errors=[None]*len(folds)
    for fold in [0,1]:
        training=[i for i,f in enumerate(folds) if f!=fold]
        selected=min(range(len(errors_by_config)),key=lambda c:sum(errors_by_config[c][i] for i in training))
        chosen[str(fold)]=selected
        for i,f in enumerate(folds):
            if f==fold: errors[i]=errors_by_config[selected][i]
    denominator=sum(reference_lengths)
    if denominator<=0:
        raise ValueError('No reference words')
    return dict(selected_config_by_validation_fold=chosen,errors=errors,
                wer=100*sum(errors)/denominator,
                note='Internal Dev crossfit stability check; not independent Test performance.')


def run_rerank_experiment(index, baseline_rows, candidate_rows, vocabulary, output_dir,
                          *, expected_baseline_wer=None, provenance=None, progress=None,
                          verify_inputs=None, refine=False):
    """Fit train-only LMs and test a prespecified grid on a fixed candidate set."""
    from pathlib import Path
    import time
    from src.student_model.evaluation.error_analysis import sentence_errors, summarize_errors, compare_predictions
    from src.student_model.tools.cslt_decode_diagnostics import write_json

    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',phase='validating_inputs',provenance=provenance)
    write_json(output_dir/'status.json',status)
    started=time.perf_counter()
    try:
        expected={sid for sid,row in index.items() if row['subset']=='dev'}
        def validate(rows):
            if len(rows)!=len(expected) or {r['sample_id'] for r in rows}!=expected:
                raise ValueError('Candidate rows must cover every unique Dev sample')
            for row in rows:
                ref=index[row['sample_id']]['gloss_ids']
                if row['top1']['reference_ids']!=ref:
                    raise ValueError('Candidate reference differs from Dev index')
                candidates=row['candidates']
                if not candidates or len({tuple(c['tokens']) for c in candidates})!=len(candidates):
                    raise ValueError('Expected nonempty unique hypotheses')
                if any(not math.isfinite(c['score']) or any(t not in vocabulary for t in c['tokens']) for c in candidates):
                    raise ValueError('Invalid candidate token or score')
                if any(a['score']<b['score'] for a,b in zip(candidates,candidates[1:])):
                    raise ValueError('Original candidates must be score sorted')
                if row['top1']['hypothesis_ids']!=candidates[0]['tokens']:
                    raise ValueError('Top1 does not match first candidate')
        validate(baseline_rows)
        validate(candidate_rows)
        candidate_rows=sorted(candidate_rows,key=lambda r:r['sample_id'])
        baseline_rows=sorted(baseline_rows,key=lambda r:r['sample_id'])
        ids=[r['sample_id'] for r in candidate_rows]
        def errors(row,tokens):
            return sentence_errors(row['sample_id'],index[row['sample_id']]['gloss_ids'],tokens,
                                   vocabulary,row['top1']['input_frames'])
        original=[errors(row,row['candidates'][0]['tokens']) for row in baseline_rows]
        baseline=summarize_errors(original)
        if expected_baseline_wer is not None and (not math.isfinite(expected_baseline_wer) or
                abs(baseline['wer']-expected_baseline_wer)>1e-8):
            raise ValueError('Original baseline WER did not reproduce')
        lms,manifests={},{}
        for order in [2,3]:
            lms[order],manifests[str(order)]=fit_train_lm(index,vocabulary,order=order,eval_ids=ids)
            write_json(output_dir/f'lm_order_{order}.json',lms[order].to_dict())
        write_json(output_dir/'lm_training.json',manifests)
        status.update(phase='candidate_features',lm_training_sentences=manifests['2']['num_sentences'])
        write_json(output_dir/'status.json',status)
        # The only ranking features are model score, candidate LM score and length.
        features=[]
        evaluated=[]
        for i,row in enumerate(candidate_rows):
            features.append([dict(acoustic=c['score'],length=len(c['tokens']),
                lm={n:lm.sequence_score(c['tokens']) for n,lm in lms.items()}) for c in row['candidates']])
            evaluated.append([errors(row,c['tokens']) for c in row['candidates']])
            if progress is not None and ((i+1)%100==0 or i+1==len(ids)):
                progress('candidate_features',i+1,len(ids))
        configs=refined_rerank_configs() if refine else default_rerank_configs()
        results=[]
        selected_indices=[]
        error_matrix=[]
        for k,config in enumerate(configs):
            tick=time.perf_counter()
            selected=[max(range(len(items)),key=lambda j:
                items[j]['acoustic']+config['lm_weight']*items[j]['lm'].get(config['order'],0.)+
                config['word_bonus']*items[j]['length']) for items in features]
            rows=[items[j] for items,j in zip(evaluated,selected)]
            metrics=summarize_errors(rows)
            results.append(dict(config_index=k,config=config,metrics=metrics,
                delta_vs_original_baseline_pp=metrics['wer']-baseline['wer'],
                changed_candidate_sentences=sum(j!=0 for j in selected),
                rerank_and_scoring_seconds=time.perf_counter()-tick))
            selected_indices.append(selected)
            error_matrix.append([r['errors'] for r in rows])
        assert all(j==0 for j in selected_indices[0]), 'Zero LM/bonus must preserve original order'
        candidate_baseline=results[0]['metrics']
        for result in results:
            result['delta_vs_candidate_baseline_pp']=result['metrics']['wer']-candidate_baseline['wer']
        best_index=min(range(len(results)),key=lambda k:results[k]['metrics']['wer'])
        chosen_rows=[items[j] for items,j in zip(evaluated,selected_indices[best_index])]
        # Fixed hash ordering and alternating assignment give balanced ID-only halves.
        fold_order=sorted(range(len(ids)),key=lambda i:hashlib.sha256(('42:'+ids[i]).encode()).hexdigest())
        folds=[0]*len(ids)
        for position,i in enumerate(fold_order): folds[i]=position%2
        crossfit=crossfit_selection(error_matrix,[r['reference_length'] for r in original],folds)
        crossfit_rows=[evaluated[i][selected_indices[crossfit['selected_config_by_validation_fold'][str(folds[i])]][i]]
                       for i in range(len(ids))]
        crossfit['metrics']=summarize_errors(crossfit_rows)
        crossfit['delta_vs_original_baseline_pp']=crossfit['wer']-baseline['wer']
        crossfit['delta_vs_candidate_baseline_pp']=crossfit['wer']-candidate_baseline['wer']
        crossfit['folds']={sid:folds[i] for i,sid in enumerate(ids)}
        crossfit['selected_configs']={f:configs[k] for f,k in crossfit['selected_config_by_validation_fold'].items()}
        oracle=summarize_errors([min(items,key=lambda r:r['errors']) for items in evaluated])
        def save_jsonl(name,rows):
            with (output_dir/name).open('x',encoding='utf-8') as handle:
                for row in rows:handle.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        exported=[]
        for i,row in enumerate(chosen_rows):
            j=selected_indices[best_index][i];f=features[i][j];config=configs[best_index]
            exported.append(dict(row,original_rank=j+1,acoustic_score=f['acoustic'],
                lm_score=f['lm'].get(config['order'],0.),
                rerank_score=f['acoustic']+config['lm_weight']*f['lm'].get(config['order'],0.)+config['word_bonus']*f['length']))
        save_jsonl('selected_predictions.jsonl',exported)
        save_jsonl('crossfit_predictions.jsonl',crossfit_rows)
        write_json(output_dir/'selected_reranker.json',dict(config=configs[best_index],
            lm_file=f'lm_order_{configs[best_index]["order"]}.json' if configs[best_index]['order'] else None,
            score_formula='ctc_prefix_score + lm_weight * log_P_gloss_including_EOS + word_bonus * token_count',
            selection_split='dev',requires_same_candidate_generator=True,provenance=provenance))
        result=dict(status='completed',provenance=provenance,lm_training=manifests,
            original_baseline=baseline,candidate_baseline=candidate_baseline,oracle=oracle,
            oracle_is_diagnostic_only=True,results=results,
            best_full_dev=dict(config_index=best_index,config=configs[best_index],wer=results[best_index]['metrics']['wer'],
                delta_vs_original_baseline_pp=results[best_index]['delta_vs_original_baseline_pp'],
                delta_vs_candidate_baseline_pp=results[best_index]['delta_vs_candidate_baseline_pp']),
            crossfit=crossfit,paired_vs_original=compare_predictions(original,chosen_rows),
            paired_vs_candidate_baseline=compare_predictions([items[0] for items in evaluated],chosen_rows),
            elapsed_seconds=time.perf_counter()-started,
            conclusion_scope='Dev hyperparameter search and internal crossfit; no independent Test claim.')
        if verify_inputs is not None: verify_inputs()
        write_json(output_dir/'summary.json',result)
        status.update(status='completed',phase=None,config_count=len(configs))
        write_json(output_dir/'status.json',status)
        return result
    except Exception as error:
        status.update(status='failed',error=str(error))
        write_json(output_dir/'status.json',status)
        raise
