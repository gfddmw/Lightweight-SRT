"""Validate train-only small gloss LMs on existing CSL-Daily N-best candidates."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from src.student_model.tools.cslt_lm_reranking import run_rerank_experiment
from src.student_model.tools.cslt_logit_cache import sha256_file
from src.student_model.tools.cslt_decode_diagnostics import BASELINE


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--search-dir',type=Path,default=ROOT/'output/cslt_decode_search_20261013/search')
    parser.add_argument('--candidate-label',default='config_06',help='Existing pure-acoustic beam=50 config')
    parser.add_argument('--global-index',type=Path,default=ROOT/'data/csl_daily/vocabularies/global_index.json')
    parser.add_argument('--vocabulary',type=Path,default=ROOT/'data/csl_daily/vocabularies/gloss_vocab.json')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--refine',action='store_true',help='Include one bounded weaker-LM follow-up grid')
    args=parser.parse_args(argv)
    os.chdir(ROOT)
    if Path(args.candidate_label).name!=args.candidate_label:
        raise ValueError('Candidate label must be a filename stem')
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    search=read(args.search_dir/'summary.json')
    if search['status']!='completed' or not search['baseline_verified'] or not search['predictions_verified']:
        raise ValueError('Require a completed baseline-verified search')
    candidates_config=next(r['config'] for r in search['results'] if r['label']==args.candidate_label)
    if candidates_config!=dict(BASELINE,beam_width=50):
        raise ValueError('This experiment expects pure-acoustic beam=50 candidates')
    if search['provenance'].get('full_dev') is not True or search['provenance']['subset']!='dev':
        raise ValueError('Only complete Dev candidates can be searched')
    for p in [args.global_index,args.vocabulary]:
        if sha256_file(p)!=search['provenance']['input_sha256'].get(str(p.resolve())):
            raise ValueError('Dataset index/vocabulary no longer matches candidate provenance')
    cache=Path(search['cache_identity']['path'])
    if sha256_file(cache)!=search['cache_identity']['sha256']:
        raise ValueError('Source logit cache changed')
    paths=[args.search_dir/'summary.json',args.search_dir/'baseline.nbest.jsonl',
           args.search_dir/f'{args.candidate_label}.nbest.jsonl',args.global_index,args.vocabulary]
    hashes={str(p.resolve()):sha256_file(p) for p in paths}
    index=read(args.global_index)
    if sum(row['subset']=='dev' for row in index.values())!=1077:
        raise ValueError('Expected 1077 Dev examples')
    rows=lambda p:[json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]
    vocab={int(v):k for k,v in read(args.vocabulary)['vocab'].items()}
    code_paths=[Path(__file__),ROOT/'src/student_model/tools/cslt_lm_reranking.py',
                ROOT/'src/student_model/evaluation/error_analysis.py']
    provenance=dict(input_sha256=hashes,cache_sha256=search['cache_identity']['sha256'],
        candidate_config=candidates_config,source_checkpoint=search['provenance']['checkpoint_path'],
        source_checkpoint_sha256=search['provenance']['checkpoint_sha256'],
        source_code_sha256={str(p):sha256_file(p) for p in code_paths},
        lm_fit_split='train',selection_split='dev',independent_test_evaluated=False)
    provenance['search_stage']='bounded_weaker_lm_refinement' if args.refine else 'initial_grid'
    def verify():
        if any(sha256_file(p)!=h for p,h in hashes.items()):
            raise RuntimeError('An input changed during reranking')
        if any(sha256_file(p)!=h for p,h in provenance['source_code_sha256'].items()):
            raise RuntimeError('Source code changed during reranking')
    result=run_rerank_experiment(index,rows(paths[1]),rows(paths[2]),vocab,args.output_dir,
        expected_baseline_wer=38.627187079407804,provenance=provenance,verify_inputs=verify,
        refine=args.refine,
        progress=lambda phase,done,total:print(f'{phase}: {done}/{total}',flush=True))
    print(json.dumps(dict(best=result['best_full_dev'],crossfit_wer=result['crossfit']['wer']),ensure_ascii=True),flush=True)


if __name__=='__main__':main()
