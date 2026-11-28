"""Cache FP32 hand42 Dev logits, then run a small decode-only N-best search.

Run from any directory; paths are resolved against the repository root.
Never trains or writes model weights. Existing cache/output files are not replaced.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from src.student_model.tools.cslt_logit_cache import (
    sha256_file, extract_raw_logit_cache, load_raw_logit_cache, save_raw_logit_cache,
)
from src.student_model.tools.cslt_decode_diagnostics import (
    BASELINE, default_search_configs, run_search, write_json,
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def now():
    return datetime.now(timezone.utc).isoformat()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    cache = commands.add_parser('cache', help='Extract or verify/reuse an FP32 raw-logit cache')
    cache.add_argument('--checkpoint', type=Path, required=True)
    cache.add_argument('--cache', type=Path, required=True)
    cache.add_argument('--global-index-path', type=Path, default=Path('data/csl_daily/vocabularies/global_index.json'))
    cache.add_argument('--gloss-vocab-path', type=Path, default=Path('data/csl_daily/vocabularies/gloss_vocab.json'))
    cache.add_argument('--skeleton-dir', type=Path)
    cache.add_argument('--batch-size', type=int, default=8)
    cache.add_argument('--num-workers', type=int, default=2)
    cache.add_argument('--device', default='cuda')
    cache.add_argument('--limit', type=int, help='Explicit partial smoke test; never reported as full Dev')
    cache.add_argument('--torch-threads', type=int, default=1)
    search = commands.add_parser('search', help='Decode a cache without loading a model or teacher')
    search.add_argument('--cache', type=Path, required=True)
    search.add_argument('--output-dir', type=Path, required=True)
    search.add_argument('--configs', type=Path, help='JSON list of complete configs; first must be BASELINE')
    search.add_argument('--baseline-only', action='store_true')
    search.add_argument('--nbest-size', type=int, default=50, help='Capped at each config beam width')
    search.add_argument('--expected-baseline-wer', type=float, default=38.627187079407804)
    search.add_argument('--reference-predictions', type=Path, help='Optional direct-evaluation JSONL for exact baseline comparison')
    search.add_argument('--allow-partial', action='store_true', help='Allow smoke cache and disable full-Dev WER assertion')
    search.add_argument('--torch-threads', type=int, default=1)
    return parser


def cache_command(args):
    from torch.utils.data import DataLoader
    from src.student_model import train_cslt as trainer

    if args.batch_size <= 0 or args.num_workers < 0 or (args.limit is not None and args.limit <= 0):
        raise ValueError('Invalid batch size, worker count or limit')
    dataset = trainer.CSLTDataset(subset='dev', global_index_path=str(args.global_index_path),
        skeleton_dir=args.skeleton_dir, load_teacher=False, load_teacher_logits=False,
        load_teacher_features=False, expected_num_points=42)
    if len(dataset) != 1077 or len(set(dataset.sample_ids)) != 1077:
        raise ValueError('Expected the complete 1077-sample Dev index')
    if args.limit is not None:
        dataset.sample_ids = dataset.sample_ids[:args.limit]
    ids = list(dataset.sample_ids)
    source_paths = {args.checkpoint.resolve(), args.global_index_path.resolve(), args.gloss_vocab_path.resolve()}
    for sid in ids:
        path = dataset.skeleton_dir/f'{sid}.npy' if dataset.skeleton_dir else Path(dataset.global_index[sid]['skeleton'])
        source_paths.add(path.resolve())
    code_paths = list((ROOT/'src/student_model/architecture').rglob('*.py')) + [
        ROOT/'src/common/datasets/cslt_dataset.py', ROOT/'src/student_model/evaluate_cslt.py',
        ROOT/'src/student_model/train_cslt.py', ROOT/'src/student_model/tools/cslt_logit_cache.py', Path(__file__)]
    def fingerprints(paths):
        return {str(p):sha256_file(p) for p in sorted(paths)}
    provenance = dict(subset='dev', full_dev=len(ids)==1077, sample_ids=ids,
        checkpoint_path=str(args.checkpoint.resolve()), checkpoint_sha256=sha256_file(args.checkpoint),
        input_sha256=fingerprints(source_paths), code_sha256=fingerprints(code_paths),
        batch_size=args.batch_size, skeleton_layout='hand42', temporal_adapter_type='legacy',
        seed=42, device=args.device, torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda, cudnn_version=torch.backends.cudnn.version(),
        precision='fp32', output_stride=4)
    if args.cache.exists():
        cache = load_raw_logit_cache(args.cache, expected_provenance=provenance)
        if [r['sample_id'] for r in cache['records']] != ids:
            raise ValueError('Cached sample coverage mismatch')
        print(f'Verified existing cache: {args.cache} ({len(ids)} samples)',flush=True)
        return
    args.cache.parent.mkdir(parents=True,exist_ok=True)
    status_path=args.cache.with_suffix('.status.json')
    status=dict(status='running',started_at_utc=now(),process_id=os.getpid(),provenance=provenance)
    write_json(status_path,status)
    try:
        trainer.set_random_seed(42)
        config=trainer.build_arg_parser().parse_args([])
        model=trainer.build_model(config)
        trainer.load_model_checkpoint(model,args.checkpoint)
        model=model.float().to(args.device).eval()
        loader=DataLoader(dataset,batch_size=args.batch_size,shuffle=False,
            collate_fn=trainer.cslt_collate_fn,num_workers=args.num_workers,
            pin_memory=args.device.startswith('cuda'),persistent_workers=args.num_workers>0,
            generator=torch.Generator().manual_seed(42))
        vocabulary={int(v):k for k,v in read_json(args.gloss_vocab_path)['vocab'].items()}
        def progress(done,total):
            if done==total or done%80==0:
                status.update(samples_done=done,samples_total=total,updated_at_utc=now())
                write_json(status_path,status)
                print(f'{now()} Cache {done}/{total}',flush=True)
        cache=extract_raw_logit_cache(model=model,dataloader=loader,device=args.device,
            provenance=provenance,expected_sample_ids=ids,vocabulary=vocabulary,progress=progress)
        if fingerprints(source_paths)!=provenance['input_sha256'] or fingerprints(code_paths)!=provenance['code_sha256']:
            raise RuntimeError('Inputs or source code changed during cache extraction')
        save_raw_logit_cache(cache,args.cache)
        status.update(status='completed',completed_at_utc=now(),cache_sha256=sha256_file(args.cache))
        write_json(status_path,status)
        print(f'Saved {len(ids)} FP32 raw logit sequences: {args.cache}',flush=True)
    except Exception as error:
        status.update(status='failed',failed_at_utc=now(),error=str(error))
        write_json(status_path,status)
        raise


def search_command(args):
    if args.configs and args.baseline_only:
        raise ValueError('Choose --configs or --baseline-only')
    cache=load_raw_logit_cache(args.cache)
    full=cache['provenance'].get('full_dev') is True and len(cache['records'])==1077
    if cache['provenance'].get('subset')!='dev':
        raise ValueError('Search is restricted to Dev; Test must not be tuned')
    if not full and not args.allow_partial:
        raise ValueError('Partial cache requires --allow-partial')
    configs=read_json(args.configs) if args.configs else ([dict(BASELINE)] if args.baseline_only else default_search_configs())
    if not configs or configs[0]!=BASELINE:
        raise ValueError('First search config must exactly match the retained baseline protocol')
    references=None
    if args.reference_predictions:
        references=[json.loads(line) for line in args.reference_predictions.read_text(encoding='utf-8').splitlines() if line.strip()]
    identity=dict(path=str(args.cache.resolve()),sha256=sha256_file(args.cache))
    result=run_search(cache,configs,args.output_dir,nbest_size=args.nbest_size,
        expected_baseline_wer=args.expected_baseline_wer if full else None,
        reference_predictions=references,cache_identity=identity,
        progress=lambda label,done,total:print(f'{now()} {label}: {done}/{total}',flush=True))
    print(json.dumps(result['best_top1'],ensure_ascii=True),flush=True)


def main(argv=None):
    args=build_parser().parse_args(argv)
    os.chdir(ROOT)
    if args.torch_threads<=0:
        raise ValueError('--torch-threads must be positive')
    torch.set_num_threads(args.torch_threads)
    if args.command=='cache':
        cache_command(args)
    else:
        search_command(args)


if __name__=='__main__':
    main()
