"""One-way frozen Dev deployment evaluation on the previously scoped sorted Test100.

Run --recognize with Python1.13 CPU, --prepare-inputs with training Python,
then default with Python1.13 CPU. No selection or policy updates use this Test.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
GUARD = ROOT / 'src/student_model/evaluation/sentence_semantics.py'
FINAL_FREEZE_MARKER = ROOT / 'output/chinese-t5-final-freeze-20261031.json'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def immutable_json(path, value):
    if Path(path).exists():
        if read(path) != value:
            raise ValueError('Immutable evidence mismatch: '+str(path))
    else:
        write_json(path,value)


def load_freeze(assets, guard=GUARD):
    assets = Path(assets)
    final_marker = read(FINAL_FREEZE_MARKER)
    if final_marker.get('complete') is not True:
        raise ValueError('Final experiment freeze marker must be complete')
    deployment = read(assets/'deployment-selection.json')
    if deployment.get('complete') is not True or deployment.get('split') != 'dev' or deployment.get('test_used') is not False:
        raise ValueError('Deployment must be complete, Dev-selected and Test-unused')
    manifest = read(assets/'gloss_sentence_manifest.json')
    model_hash = sha256(assets/'gloss_sentence_small.ptl')
    vocabulary_hash = sha256(assets/'gloss_sentence_vocab.json')
    guard_hash = sha256(guard)
    if deployment.get('model_sha256') != model_hash or manifest.get('model_sha256') != model_hash or manifest.get('vocabulary_sha256') != vocabulary_hash:
        raise ValueError('Frozen deployment model/vocabulary hash mismatch')
    if manifest.get('guard_source_sha256') != guard_hash or deployment['selected'].get('guard_source_sha256') != guard_hash:
        raise ValueError('Frozen guard hash mismatch')
    if (final_marker.get('deployment_selection_sha256') != sha256(assets/'deployment-selection.json') or
            final_marker.get('model_sha256') != model_hash or final_marker.get('guard_sha256') != guard_hash):
        raise ValueError('Final freeze marker must pin this deployment, model and guard')
    return dict(final_freeze_sha256=sha256(FINAL_FREEZE_MARKER), deployment_selection_sha256=sha256(assets/'deployment-selection.json'), model_manifest_sha256=sha256(assets/'gloss_sentence_manifest.json'), model_sha256=model_hash, vocabulary_sha256=vocabulary_hash, guard_source_sha256=guard_hash, use_recognition_alternatives=manifest.get('use_recognition_alternatives',True))


def select_test100(annotations, prior_records):
    samples = [(key,annotations[key]) for key in sorted(annotations) if annotations[key]['split']=='test'][:100]
    if len(samples)!=100 or [key for key,_ in samples] != [row['sample_id'] for row in prior_records[:100]]:
        raise ValueError('Test100 must exactly match the prior sorted first100 IDs')
    return samples


def validate_prefix(rows, identity, complete):
    if len(rows)>len(identity['selection_ids']) or [r['sample_id'] for r in rows] != identity['selection_ids'][:len(rows)]:
        raise ValueError('Cache is not the selected Test100 prefix')
    if 'split' in identity and any(r.get('split',identity['split'])!=identity['split'] for r in rows):
        raise ValueError('Cache split differs from frozen selection')
    if complete and len(rows)!=len(identity['selection_ids']):
        raise ValueError('Incomplete cache marked complete')


def prepare_rows(rows, tokenizer, encoder, max_length, use_alternatives):
    prepared = {}
    for setting in ['gold_gloss','recognized_gloss']:
        result=[]
        for row in rows:
            gloss = row['reference_gloss'] if setting=='gold_gloss' else row['predicted_gloss']
            evidence = [] if setting=='gold_gloss' else row.get('candidates',[])
            item=dict(row,input_gloss=gloss,candidates=evidence,source_ids=[],preparation_failure=None)
            item['recognition_ms'] = 0. if setting=='gold_gloss' else row.get('recognition_ms',0.)
            if not gloss.strip():
                item['preparation_failure']='empty_recognition'
            else:
                try:
                    item['source_ids']=encoder(gloss,evidence if use_alternatives else [],tokenizer,max_length)
                except ValueError as error:
                    item['preparation_failure']='invalid_source: '+str(error)
            result.append(item)
        prepared[setting]=result
    return prepared


def timing(values):
    values=sorted(values)
    return dict(mean=statistics.mean(values),p50=statistics.median(values),p95=values[int((len(values)-1)*.95)],max=max(values)) if values else {}


def summarize_records(rows):
    from scripts.evaluation.run_local_sentence_evaluation import summarize_sentences
    from src.student_model.evaluation.sentence_semantics import score_critical_facts
    raw=[dict(r,sentence=r['raw_sentence'],status=r['raw_status']) for r in rows]
    result={}
    for name, values in [('raw_all_samples',raw),('accepted_all_samples',rows)]:
        result[name]=summarize_sentences(values)
        result[name]['critical_facts']=score_critical_facts([r['reference_text'] for r in values],[r['sentence'] if r['status']=='success' else '' for r in values])
    result.update(guard_accepted=sum(r['status']=='success' for r in rows), guard_coverage=sum(r['status']=='success' for r in rows)/len(rows) if rows else 0,
                  failure_counts={s:sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows if r['status']!='success'})},
                  desktop_generation_ms=timing([r['generation_ms'] for r in rows]), desktop_recognition_ms=timing([r.get('recognition_ms',0) for r in rows]))
    return result


@contextmanager
def exclusive_run(directory):
    lock=directory/'run.lock'
    descriptor=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(descriptor,str(os.getpid()).encode())
    os.close(descriptor)
    try:
        yield
    finally:
        lock.unlink()


def require_runtime():
    if os.name=='nt' and hasattr(os,'add_dll_directory'):
        global _dll_directory
        _dll_directory=os.add_dll_directory(str(Path(sys.executable).resolve().parent))
    import torch
    if not torch.__version__.startswith('1.13.1'):
        raise ValueError('Actual recognition/Lite evaluation requires PyTorch1.13.1 CPU')
    torch.set_num_threads(2)
    return torch


def recognize(args, frozen):
    torch=require_runtime()
    from scripts.feature_extraction.cache_sentence_recognition import initialize_worker, recognize_sample, summarize, json_digest
    annotations_path=ROOT/'data/CSL/csl-daily.json'
    prior_path=ROOT/'output/sentence-evaluation-20261031-v3/recognition.json'
    samples=select_test100(read(annotations_path),read(prior_path)['records'])
    ctc_assets=ROOT/'android/app/src/main/assets'
    model=ctc_assets/'csl_daily_holistic77_residual020_v1.ptl'
    vocabulary=ctc_assets/'csl_daily_gloss_vocab.txt'
    calibration=model.with_suffix('.ptl.manifest.json')
    model_manifest=read(calibration)
    if sha256(model)!=model_manifest['output_sha256']:
        raise ValueError('Recognizer PTL/manifest mismatch')
    features=ROOT/'processed/csl_daily/skeletons77'
    feature_hashes={key:sha256(features/(key+'.npy')) for key,_ in samples}
    identity=dict(frozen=frozen,split='test',samples=100,selection_ids=[key for key,_ in samples], selection_policy='unchanged prior sorted first100 Test IDs',
                  model_sha256=sha256(model),vocabulary_sha256=sha256(vocabulary),calibration_manifest_sha256=sha256(calibration),
                  source_checkpoint_sha256=model_manifest.get('source_checkpoint_sha256'), annotations_sha256=sha256(annotations_path),
                  feature_hashes=feature_hashes,prior_cache_sha256=sha256(prior_path), decoder=model_manifest['decoder'],
                  decoder_sha256=sha256(ROOT/'src/student_model/evaluation/ctc_decoder.py'), recognizer_runner_sha256=sha256(ROOT/'scripts/feature_extraction/cache_sentence_recognition.py'),
                  torch_runtime=torch.__version__,device='cpu',threads=2, runner_sha256=sha256(__file__))
    provenance=dict(frozen=frozen,recognition_identity=identity,selection_sha256=json_digest(identity['selection_ids']),test_used_for_selection=False,training_contamination=False,
                    scope='100 fixed preextracted Test clips; desktop CPU only; no camera, phone or human semantic labels')
    immutable_json(args.output_dir/'frozen-provenance.json',provenance)
    path=args.output_dir/'recognition.json'
    rows=[]
    if path.exists():
        cached=read(path)
        if cached['identity']!=identity:
            raise ValueError('Recognition identity changed')
        rows=cached['records']
        validate_prefix(rows,identity,cached['complete'])
    def checkpoint():
        prior={r['sample_id']:r['predicted_gloss'] for r in read(prior_path)['records'][:100]}
        comparison=dict(compared=len(rows),primary_match_count=sum(r['predicted_gloss'].split()==prior[r['sample_id']].split() for r in rows),
                        changed_ids=[r['sample_id'] for r in rows if r['predicted_gloss'].split()!=prior[r['sample_id']].split()])
        write_json(path,dict(identity=identity,complete=len(rows)==100,summary=summarize(rows),prior_primary_comparison=comparison,records=rows))
    if len(rows)<100:
        initialize_worker(model,vocabulary.read_text(encoding='utf-8').splitlines(),model_manifest['decoder'],2,'cpu',.15,None)
        for key,metadata in samples[len(rows):]:
            if sha256(GUARD)!=frozen['guard_source_sha256']:
                raise ValueError('Guard changed during evaluation')
            row=recognize_sample((key,metadata,features/(key+'.npy'),feature_hashes[key]))
            rows.append(row)
            checkpoint()
            if len(rows)%10==0: print('Recognition %d/100'%len(rows),flush=True)
    if load_freeze(args.assets_dir)!=frozen:
        raise ValueError('Deployment changed during recognition')
    checkpoint()


def prepare(args,frozen):
    from src.common.sentence_training_data import load_tokenizer,encode_source
    recognition=read(args.output_dir/'recognition.json')
    if not recognition['complete'] or recognition['identity']['frozen']!=frozen:
        raise ValueError('Complete matching frozen Test recognition required')
    validate_prefix(recognition['records'],recognition['identity'],True)
    manifest=read(args.assets_dir/'gloss_sentence_manifest.json')
    tokenizer_dir=args.training_dir/'tokenizer'
    tokenizer=load_tokenizer(tokenizer_dir)
    rows=prepare_rows(recognition['records'],tokenizer,encode_source,manifest['configuration']['max_source_tokens'],frozen['use_recognition_alternatives'])
    tokens=read(args.assets_dir/'gloss_sentence_vocab.json')['tokens']
    if tokenizer.convert_ids_to_tokens(list(range(tokenizer.vocab_size)))!=tokens:
        raise ValueError('Training tokenizer differs from deployed vocabulary')
    payload=dict(complete=True,split='test',samples_per_setting=100,frozen=frozen,recognition_sha256=sha256(args.output_dir/'recognition.json'),
                 tokenizer_files_sha256={p.name:sha256(p) for p in sorted(tokenizer_dir.iterdir()) if p.is_file()},source_formatter_sha256=sha256(ROOT/'src/common/sentence_training_data.py'),settings=rows)
    immutable_json(args.output_dir/'inputs.json',payload)
    print('Prepared both settings: 100+100 immutable inputs',flush=True)


def evaluate(args,frozen):
    torch=require_runtime()
    from torch.jit.mobile import _load_for_lite_interpreter
    from scripts.deploy.export_chinese_sentence_t5 import decode_ids
    from src.student_model.evaluation.sentence_semantics import validate_critical_meaning
    inputs=read(args.output_dir/'inputs.json')
    if not inputs['complete'] or inputs['frozen']!=frozen or inputs['recognition_sha256']!=sha256(args.output_dir/'recognition.json'):
        raise ValueError('Frozen input/provenance mismatch')
    manifest=read(args.assets_dir/'gloss_sentence_manifest.json')
    vocabulary=read(args.assets_dir/'gloss_sentence_vocab.json')
    if manifest['precision']=='dynamic_qint8': torch.backends.quantized.engine='fbgemm'
    start=time.perf_counter()
    lite=_load_for_lite_interpreter(str(args.assets_dir/'gloss_sentence_small.ptl'))
    model_load_ms=(time.perf_counter()-start)*1000
    warm=next(row for row in inputs['settings']['recognized_gloss'] if row['source_ids'])
    start=time.perf_counter()
    with torch.inference_mode(): lite(torch.tensor([warm['source_ids']],dtype=torch.long))
    warmup_ms=(time.perf_counter()-start)*1000
    summaries={}
    for setting in ['gold_gloss','recognized_gloss']:
        rows=inputs['settings'][setting]
        if len(rows)!=100 or [r['sample_id'] for r in rows]!=read(args.output_dir/'frozen-provenance.json')['recognition_identity']['selection_ids']:
            raise ValueError('Evaluation must contain exactly scoped Test100 in order')
        records=[]
        output_path=args.output_dir/(setting+'.json')
        if output_path.exists():
            cached=read(output_path)
            if cached['frozen']!=frozen or cached['inputs_sha256']!=sha256(args.output_dir/'inputs.json'):
                raise ValueError('Evaluation cache identity mismatch')
            records=cached['records']
            validate_prefix(records,dict(selection_ids=[r['sample_id'] for r in rows]),cached['complete'])
        for row in rows[len(records):]:
            if sha256(GUARD)!=frozen['guard_source_sha256'] or sha256(args.assets_dir/'deployment-selection.json')!=frozen['deployment_selection_sha256']:
                raise ValueError('Frozen policy changed')
            raw=''
            status=row.get('preparation_failure') or 'success'
            elapsed=0.
            output=[]
            if status=='success':
                source_ids=row['source_ids']
                if not 1<len(source_ids)<=vocabulary['max_source_tokens']:
                    raise ValueError('Invalid prepared source length')
                start=time.perf_counter()
                with torch.inference_mode(): output=lite(torch.tensor([source_ids],dtype=torch.long))[0].tolist()
                elapsed=(time.perf_counter()-start)*1000
                try: raw=decode_ids(output,vocabulary['tokens'])
                except ValueError as error: status=str(error)
            guard=validate_critical_meaning(row['input_gloss'],raw,[(c['gloss'],c['relative_weight']) for c in row['candidates']]) if status=='success' else status
            records.append(dict(row,raw_sentence=raw,raw_status=status,sentence=raw if guard is None else '',status='success' if guard is None else guard,
                                guard_failure=guard,ambiguous=guard=='AmbiguousRecognition',unsafe=guard=='ChangedCriticalMeaning',invalid_output=status!='success',
                                output_ids=output,generation_ms=elapsed))
            write_json(output_path,dict(complete=len(records)==100,split='test',setting=setting,frozen=frozen,inputs_sha256=sha256(args.output_dir/'inputs.json'),records=records))
            if len(records)%10==0: print('%s %d/100'%(setting,len(records)),flush=True)
        summaries[setting]=summarize_records(records)
    if load_freeze(args.assets_dir)!=frozen:
        raise ValueError('Frozen assets changed during evaluation')
    summary=dict(complete=True,split='test',samples_per_setting=100,test_used_for_selection=False,diagnostic_gold_gloss=True,frozen=frozen,
                 inputs_sha256=sha256(args.output_dir/'inputs.json'),model_load_ms=model_load_ms,warmup_ms=warmup_ms,runtime=torch.__version__,threads=2,
                 precision=manifest['precision'],beam_width=manifest['configuration']['beam_width'],summaries=summaries,
                 recognition_summary=read(args.output_dir/'recognition.json')['summary'],prior_primary_comparison=read(args.output_dir/'recognition.json')['prior_primary_comparison'],
                 scope='Actual Android-matched Lite 1.13.1 desktop CPU fixed-feature Test100, model generation timing after one warmup; not phone/camera/endpointer; lexical critical-fact proxies, no human semantic labels or cosine score',
                 completed_utc=datetime.now(timezone.utc).isoformat())
    write_json(args.output_dir/'evaluation-summary.json',summary)
    print(json.dumps({setting:{'raw_success':s['raw_all_samples']['successful_samples'],'accepted':s['guard_accepted'],'failure_counts':s['failure_counts'],'generation_ms':s['desktop_generation_ms']} for setting,s in summaries.items()},ensure_ascii=True),flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets-dir',type=Path,default=ROOT/'output/chinese-t5-deployed-20261031')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'output/chinese-t5-test-20261031')
    parser.add_argument('--training-dir',type=Path,default=ROOT/'work_dir/chinese_t5_sentences_b24_20261031')
    stages=parser.add_mutually_exclusive_group()
    stages.add_argument('--recognize',action='store_true')
    stages.add_argument('--prepare-inputs',action='store_true')
    args=parser.parse_args(argv)
    frozen=load_freeze(args.assets_dir) # Must succeed BEFORE loading annotations or accessing Test features.
    args.output_dir.mkdir(parents=True,exist_ok=True)
    with exclusive_run(args.output_dir):
        if args.recognize: recognize(args,frozen)
        elif args.prepare_inputs: prepare(args,frozen)
        else: evaluate(args,frozen)
    return 0

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())



