"""Frozen desktop-only Qwen instruction baseline via a literal loopback server.

No fine-tuning, external inference endpoint, credential, Android write or Test use.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import sys
import time
from urllib.parse import urlsplit
from urllib.request import ProxyHandler,build_opener,Request

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.common.sentence_training_data import training_examples
from src.student_model.evaluation.sentence_semantics import validate_critical_meaning,score_critical_facts
from scripts.evaluation.run_local_sentence_evaluation import summarize_sentences

SYSTEM_PROMPT='''你是中国手语gloss到中文的翻译器。输入是按手语词序排列的词，不是流畅中文；请恢复自然、简洁、语义忠实的中文。
严格保留可确定的人物、动作、对象、数字、时间和否定范围。可以补必要语法词，不能编造输入中缺失的姓名、数字、时间、原因或事件。不要把不一直误解成一直不。
只输出译文，不输出gloss、标签、解释、分析、推理或Markdown。可以输出一个或多个连续中文句子。若核心意思确实无法确定，只输出“无法确定”。'''

def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8');tmp.replace(path)

def validate_endpoint(value):
    parsed=urlsplit(value)
    if (parsed.scheme!='http' or parsed.hostname not in ('127.0.0.1','localhost','::1') or parsed.username or parsed.password or
            parsed.path not in ('','/') or parsed.query or parsed.fragment):
        raise ValueError('Only a plain literal loopback inference endpoint is allowed')
    try:parsed.port
    except ValueError as error:raise ValueError('Invalid endpoint port') from error
    return value.rstrip('/')

def prepare_rows(annotations,selection,cache):
    if selection.get('split')!='dev' or selection.get('test_used') is not False or not cache.get('complete') or cache.get('identity',{}).get('split')!='dev':
        raise ValueError('Only fixed complete Dev recognition is allowed')
    ids=selection['sample_ids']
    if not ids or len(ids)!=len(set(ids)):raise ValueError('Duplicate/empty Dev selection')
    cached={r['sample_id']:r for r in cache['records']}
    if len(cached)!=len(cache['records']):raise ValueError('Duplicate recognition IDs')
    rows={'gold_gloss':[],'recognized_gloss':[]}
    for key in ids:
        metadata=annotations.get(key)
        if metadata is None or metadata['split']!='dev' or key not in cached:raise ValueError('Forbidden or missing Dev ID')
        r=cached[key];gloss=' '.join(metadata['gloss'].split());text=''.join(metadata['char'].split())
        if r.get('split')!='dev' or r['reference_gloss']!=gloss or r['reference_text']!=text:raise ValueError('Recognition reference/split mismatch')
        for setting in rows:
            rows[setting].append(dict(sample_id=key,reference_text=text,reference_gloss=gloss,
                input_gloss=gloss if setting=='gold_gloss' else r['predicted_gloss'],
                candidates=[] if setting=='gold_gloss' else r.get('candidates',[])))
    return rows

def select_examples(annotations):
    rng=random.Random(170243);pool=training_examples(annotations)
    short=[r for r in pool if 4<=len(r['target'])<=12 and len(r['gloss'].split())<=12]
    medium=[r for r in pool if 13<=len(r['target'])<=35 and len(r['gloss'].split())<=22]
    if len(short)<4 or len(medium)<4:raise ValueError('Insufficient distinct Train examples')
    return [dict(sample_id=r['sample_id'],split='train',gloss=r['gloss'],target=r['target']) for r in rng.sample(short,4)+rng.sample(medium,4)]

def build_payload(row,examples,seed=43):
    messages=[dict(role='system',content=SYSTEM_PROMPT)]
    for example in examples:
        if example.get('split')!='train':raise ValueError('In-context examples must be Train-only')
        messages.extend([dict(role='user',content='手语词序列：\n'+example['gloss']),dict(role='assistant',content=example['target'])])
    messages.append(dict(role='user',content='手语词序列：\n'+row['input_gloss']))
    return dict(model='qwen3-1.7b-q8',messages=messages,chat_template_kwargs={'enable_thinking':False},
        temperature=.7,top_p=.8,top_k=20,min_p=0.,seed=seed,max_tokens=192,stream=False)

def parse_response(body):
    try:
        choice=body['choices'][0];message=choice['message'];text=message['content']
        if message.get('reasoning_content') or (isinstance(text,str) and re.search(r'</?think>',text)):
            raise ValueError('thinking_not_disabled')
        if choice['finish_reason']!='stop':raise ValueError('incomplete_response')
        if not isinstance(text,str):raise ValueError('invalid_content')
        text=text.strip()
        if text.strip('。.!！?？“”"')=='无法确定':return '', 'abstain'
        if (not text or len(text)>400 or not re.search(r'[\u3400-\u9fff]',text) or
            text.startswith(('```','{','[','译文：','中文：','翻译：'))):raise ValueError('invalid_sentence')
        return text,'success'
    except (KeyError,IndexError,TypeError) as error:raise ValueError('invalid_response') from error

def validate_resume(cached,identity,ids,*,setting=None,rows=None):
    if cached.get('identity')!=identity:raise ValueError('Resume identity mismatch')
    found=[r['sample_id'] for r in cached['records']]
    if found!=ids[:len(found)] or len(found)>len(ids) or len(found)!=len(set(found)):
        raise ValueError('Resume records are not the fixed prefix')
    if cached.get('complete') and len(found)!=len(ids):raise ValueError('Incomplete prefix marked complete')
    if setting is not None and cached.get('setting')!=setting:raise ValueError('Resume setting mismatch')
    if rows is not None:
        for actual,expected in zip(cached['records'],rows):
            if any(actual.get(k)!=expected.get(k) for k in ['sample_id','input_gloss','reference_gloss','reference_text','candidates']):
                raise ValueError('Resume row input/reference/evidence mismatch')

def timing(values):
    values=sorted(values)
    return dict(mean=statistics.mean(values),p50=statistics.median(values),p95=values[int((len(values)-1)*.95)],max=max(values)) if values else {}

def summarize(rows):
    raw=summarize_sentences(rows)
    raw['critical_facts']=score_critical_facts([r['reference_text'] for r in rows],[r['sentence'] for r in rows])
    guarded=[dict(r,sentence=r['sentence'] if r['guard_failure'] is None else '',status='success' if r['status']=='success' and r['guard_failure'] is None else 'rejected') for r in rows]
    return dict(raw_all_samples=raw,guarded_all_samples=summarize_sentences(guarded),
        guard_accepted=sum(r['status']=='success' for r in guarded),status_counts=dict(Counter(r['status'] for r in rows)),
        desktop_request_ms=timing([r['generation_ms'] for r in rows]),
        scope='Loopback request wall time, after warmup; not phone, ASR, camera or independent human semantic accuracy')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--endpoint',default='http://127.0.0.1:18087')
    p.add_argument('--model-dir',type=Path,default=ROOT/'pretrained/qwen3_1_7b_q8_90862c4')
    p.add_argument('--runtime-dir',type=Path,default=ROOT/'.tools/llama-b11960-cuda124')
    p.add_argument('--output-dir',type=Path,default=ROOT/'output/qwen3-baseline-20261102')
    p.add_argument('--smoke-only',action='store_true')
    args=p.parse_args();endpoint=validate_endpoint(args.endpoint)
    annotations_path=ROOT/'data/CSL/csl-daily.json';annotations=read(annotations_path)
    selection_path=ROOT/'output/sentence-data-optimization-20261102/dev-review-selection.json';selection=read(selection_path)
    cache_path=ROOT/'work_dir/sentence_pretrained_recognition_gpu_20261031/dev-recognition.json'
    if sha(cache_path)!=selection['recognition_cache_sha256']:raise ValueError('Fixed Dev recognition cache changed')
    inputs=prepare_rows(annotations,selection,read(cache_path));examples=select_examples(annotations)
    artifact=read(args.model_dir/'download-manifest.json');model_file=args.model_dir/artifact['model_file']
    if sha(model_file)!=artifact['model_sha256']:raise ValueError('Model content hash mismatch')
    runtime=read(args.runtime_dir/'runtime-manifest.json');servers=list(args.runtime_dir.rglob('llama-server.exe'))
    if len(servers)!=1:raise ValueError('Exactly one isolated runtime server is required')
    identity=dict(schema_version=1,split='dev',test_used=False,model=artifact,runtime=runtime,server_sha256=sha(servers[0]),
        selection_sha256=sha(selection_path),recognition_sha256=sha(cache_path),annotations_sha256=sha(annotations_path),
        examples=examples,recipe=build_payload({'input_gloss':''},examples),guard_sha256=sha(ROOT/'src/student_model/evaluation/sentence_semantics.py'),
        runner_sha256=sha(__file__),sample_ids=selection['sample_ids'],precision='Q8_0',fine_tuned=False)
    launcher=read(args.output_dir/'server-process.json')
    if Path(launcher['executable']).resolve()!=servers[0].resolve() or Path(launcher['model']).resolve()!=model_file.resolve():
        raise ValueError('Local server launcher/model mismatch')
    identity['server_arguments']=launcher['arguments']
    identity['scoring_sources_sha256']={str(path.relative_to(ROOT)):sha(path) for path in (
        ROOT/'scripts/evaluation/run_local_sentence_evaluation.py',ROOT/'src/student_model/evaluation/cslt_metrics.py',
        ROOT/'src/common/sentence_training_data.py')}
    args.output_dir.mkdir(parents=True,exist_ok=True);frozen=args.output_dir/'frozen-config.json'
    if frozen.exists() and read(frozen)!=identity:raise ValueError('Frozen baseline configuration changed')
    write(frozen,identity)
    # Explicitly bypass all environment proxies; inference data stays on loopback.
    opener=build_opener(ProxyHandler({}))
    def request(payload):
        req=Request(endpoint+'/v1/chat/completions',data=json.dumps(payload,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
        start=time.perf_counter()
        with opener.open(req,timeout=90) as response:body=json.load(response)
        return body,(time.perf_counter()-start)*1000
    warm_body,warm_ms=request(build_payload({'input_gloss':examples[0]['gloss']},examples))
    text,status=parse_response(warm_body)
    write(args.output_dir/'warmup.json',dict(response=warm_body,generation_ms=warm_ms,status=status,sentence=text,scope='Train-example warmup; not an evaluation row'))
    if args.smoke_only:
        print(json.dumps(dict(smoke=True,sentence=text,reasoning_disabled=True,generation_ms=warm_ms),ensure_ascii=False),flush=True);return
    summaries={}
    for setting,rows in inputs.items():
        path=args.output_dir/(setting+'.json');records=[]
        if path.exists():
            cached=read(path);validate_resume(cached,identity,selection['sample_ids'],setting=setting,rows=rows);records=cached['records']
        for index,row in enumerate(rows[len(records):],len(records)):
            if sha(ROOT/'src/student_model/evaluation/sentence_semantics.py')!=identity['guard_sha256']:raise ValueError('Frozen guard changed')
            status='success';text='';body={};elapsed=0.
            if not row['input_gloss'].strip():status='empty_recognition'
            else:
                body,elapsed=request(build_payload(row,examples,seed=43+index))
                try:text,status=parse_response(body)
                except ValueError as error:
                    if str(error)=='thinking_not_disabled':raise
                    status=str(error)
            guard=validate_critical_meaning(row['input_gloss'],text,[(c['gloss'],c['relative_weight']) for c in row['candidates']]) if status=='success' else status
            records.append(dict(row,sentence=text,status=status,guard_failure=guard,generation_ms=elapsed,response=body))
            write(path,dict(complete=len(records)==len(rows),identity=identity,setting=setting,records=records))
            if len(records)%10==0:print(setting,len(records),'/',len(rows),flush=True)
        summaries[setting]=summarize(records)
    write(args.output_dir/'evaluation-summary.json',dict(complete=True,split='dev',test_used=False,samples_per_setting=len(selection['sample_ids']),
        fine_tuned=False,precision='Q8_0',model_id='Qwen/Qwen3-1.7B',reasoning_disabled=True,in_context_train_examples=len(examples),
        frozen_config_sha256=sha(frozen),warmup_ms=warm_ms,summaries=summaries))
    print('QWEN_OFFLINE_BASELINE_COMPLETE',flush=True)

if __name__=='__main__':main()
