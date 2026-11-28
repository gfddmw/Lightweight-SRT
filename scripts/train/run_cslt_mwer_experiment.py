"""Audited Train-probe-gated control/MWER training, with mandatory CUDA smoke."""
import argparse
import json
import math
import os
import random
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.train import run_cslt_local_gloss_experiment as local
from scripts.train.run_cslt_sequence_experiment import now,sha256,verify_frozen
from scripts.train.run_cslt_task2_experiments import prediction_totals,stop_owned_child,write_json

CHECKPOINT=ROOT/'work_dir/CSL/local_gloss_20261113/local/best_model_by_dev_wer.pt'
INITIAL_HASH='8ab0bf7574c2475679d3f312b269616f2d64efcb226b3b3fea0c0cf6c11d5bbe'
INITIAL_WER=38.11329988988132


def build_commands(output,*,weight,epochs=5,smoke=False):
    if not math.isfinite(weight) or not 0<weight<=1 or type(epochs) is not int or not 1<=epochs<=5:
        raise ValueError('Weight must be finite in (0,1], epochs in 1..5')
    base=local.build_commands(output,epochs=epochs,local_weight=.05,smoke=smoke)['local']
    base[base.index('--load_model_checkpoint')+1]=str(CHECKPOINT)
    base[base.index('--expected_initial_dev_wer')+1]=str(INITIAL_WER)
    commands={}
    for arm,w in [('control',0.),('mwer',weight)]:
        cmd=list(base)
        cmd[cmd.index('--work_dir')+1]=str(Path(output).resolve()/arm)
        commands[arm]=cmd+['--mwer_weight',str(w),'--mwer_beam_width','8','--mwer_token_top_k','12']
    return commands


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def validate_candidate_risks(row):
    from src.student_model.evaluation.error_analysis import sentence_errors
    hypotheses=row.get('hypotheses')
    if not isinstance(hypotheses,list) or not 1<=len(hypotheses)<=8:
        raise ValueError('Invalid probe candidate count')
    frames=row.get('input_frames')
    if type(frames) is not int or frames<1:raise ValueError('Invalid input frames')
    seen=set();risks=[]
    for h in hypotheses:
        if not isinstance(h,list) or any(type(t) is not int or not 4<=t<2004 for t in h):
            raise ValueError('Invalid probe candidate tokens')
        key=tuple(h)
        if key in seen or len(h)+sum(a==b for a,b in zip(h,h[1:]))>(frames+3)//4:
            raise ValueError('Duplicate or infeasible probe candidate')
        seen.add(key)
        risks.append(sentence_errors('',row['reference_ids'],h,{})['errors'])
    varied=max(risks)!=min(risks)
    d=row.get('diagnostics',{})
    if (row.get('risk_varied') is not varied or d.get('risk_varied_samples')!=int(varied)
            or d.get('accepted_candidates')!=len(hypotheses) or d.get('filtered_candidates')!=0
            or d.get('total_samples')!=1 or d.get('total_candidates')!=len(hypotheses)
            or d.get('gt_tokens')!=len(row['reference_ids'])):
        raise ValueError('Probe risk/count diagnostics do not reproduce')
    expected=d.get('expected_errors');entropy=d.get('entropy_sum')
    if (not isinstance(expected,(int,float)) or not math.isfinite(expected)
            or not min(risks)-1e-5<=expected<=max(risks)+1e-5
            or not isinstance(entropy,(int,float)) or not math.isfinite(entropy)
            or not -1e-5<=entropy<=math.log(len(hypotheses))+1e-5):
        raise ValueError('Invalid probe posterior diagnostics')


def validate_probe(record,index):
    if record.get('status')!='completed' or record.get('gate_passed') is not True or record.get('no_optimizer_updates') is not True:
        raise ValueError('A completed, passed, no-update Train probe is required')
    identity=record.get('identity',{})
    if (identity.get('checkpoint_sha256')!=INITIAL_HASH or identity.get('beam_width')!=8
            or identity.get('token_top_k')!=12 or identity.get('gt_injected') is not False
            or identity.get('subset')!='train' or identity.get('temperature')!=1
            or identity.get('blank_bias')!=0 or identity.get('selection_seed')!=20261115
            or identity.get('model_mode')!='eval; gradients enabled; no parameter update'):
        raise ValueError('Probe initialization or candidate protocol mismatch')
    ids=identity.get('sample_ids',[])
    if len(ids)<8 or len(set(ids))!=len(ids) or any(index.get(sid,{}).get('subset')!='train' for sid in ids):
        raise ValueError('Probe must use unique Train samples only')
    train_ids=[sid for sid,meta in index.items() if meta.get('subset')=='train']
    if ids!=random.Random(20261115).sample(train_ids,len(ids)):
        raise ValueError('Probe sample selection cannot be reproduced')
    if identity.get('index_sha256')!=sha256(local.INDEX):raise ValueError('Probe index changed')
    if identity.get('vocabulary_sha256')!=sha256(local.VOCAB):raise ValueError('Probe vocabulary changed')
    from scripts.evaluation.probe_cslt_mwer import choose_weight,probe_sources
    sources=identity.get('sources',{})
    if set(sources)!={str(p.relative_to(ROOT)) for p in probe_sources()}:
        raise ValueError('Probe source identities missing or changed')
    for name,digest in sources.items():
        if sha256(ROOT/name)!=digest:raise ValueError('Probe code changed: '+name)
    weight=choose_weight(record['rows'])
    if not math.isclose(weight,record['selected_mwer_weight'],rel_tol=1e-10):
        raise ValueError('Probe weight selection cannot be reproduced')
    if ids!=[r['sample_id'] for r in record['rows']]:raise ValueError('Probe row coverage mismatch')
    for row in record['rows']:
        validate_candidate_risks(row)
        path=ROOT/index[row['sample_id']]['skeleton']
        if sha256(path)!=row['skeleton_sha256'] or row['reference_ids']!=index[row['sample_id']]['gloss_ids']:
            raise ValueError('Probe inputs changed')
    return weight


def audit(work,code,references,config,epochs,smoke):
    if code!=0:raise RuntimeError(f'Trainer failed: {code}, {work}')
    metrics=sorted(work.glob('dev_metrics_epoch_*.json'),key=lambda p:int(p.stem.rsplit('_',1)[1]))
    numbers=[int(p.stem.rsplit('_',1)[1]) for p in metrics]
    if len(numbers)<2 or numbers!=list(range(numbers[-1]+1)):
        raise RuntimeError('Missing initial/full epoch evaluation')
    rows=[]
    for epoch,path in zip(numbers,metrics):
        m=read(path);pred=work/f'dev_predictions_epoch_{epoch}.json'
        if m['evaluation_config']!=config or m['ctc']['prediction_sha256']!=sha256(pred):
            raise RuntimeError('Dev protocol or prediction hash changed')
        counts=prediction_totals(read(pred),references)
        if abs(counts['wer']-m['ctc']['wer'])>1e-8:raise RuntimeError('Invalid Dev counts')
        if epoch==0 and abs(counts['wer']-INITIAL_WER)>1e-8:raise RuntimeError('Initial Dev failed to reproduce')
        rows.append(dict(epoch=epoch,**counts))
    best=min(rows,key=lambda x:x['wer'])
    best_trained=min(rows[1:],key=lambda x:x['wer'])
    selected=read(work/'best_dev_metrics.json')
    if (best['epoch']!=selected['epoch'] or abs(best['wer']-selected['wer'])>1e-8
            or selected['evaluation_config']!=config):raise RuntimeError('Best checkpoint selection differs')
    last=numbers[-1];log=(work/'train.log').read_text(encoding='utf-8')
    early=f'Early stopping at epoch {last}.' in log
    if last!=(1 if smoke else epochs) and not early:raise RuntimeError('Run did not complete normally')
    finals=list(work.glob(f'epoch_{last}_loss_*.pt'))
    if len(finals)!=1:raise RuntimeError('Missing unique final checkpoint')
    metadata=read(work/'run_metadata.json')
    update=None
    if smoke:
        update=local.validate_smoke_checkpoint(finals[0],CHECKPOINT,metadata['local_gloss_initial_state_sha256'])
        if metadata['mwer_training_config']['weight']>0:
            d=read(metrics[-1]).get('mwer_diagnostics',{})
            if d.get('risk_varied_samples',0)<1:raise RuntimeError('MWER smoke had no candidate-risk signal')
    return dict(status='early_stopped' if early else 'completed',last_epoch=last,
        best_epoch=best['epoch'],best_wer=best['wer'],best_trained=best_trained,epochs=rows,
        checkpoint=str(work/'best_model_by_dev_wer.pt'),checkpoint_sha256=sha256(work/'best_model_by_dev_wer.pt'),
        update_audit=update,exit_code=code,completed_at=now())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',required=True,type=Path)
    p.add_argument('--probe',required=True,type=Path)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--preflight',type=Path)
    args=p.parse_args()
    output=args.output_root.resolve()
    if output.exists():raise FileExistsError(output)
    if sha256(CHECKPOINT)!=INITIAL_HASH:raise RuntimeError('Initial model changed')
    index=read(local.INDEX);probe=read(args.probe)
    weight=validate_probe(probe,index)
    commands=build_commands(output,weight=weight,epochs=args.epochs,smoke=args.smoke)
    if not args.smoke and not args.preflight:p.error('Full run requires matching completed smoke')
    from src.common.sequence_kd_cache import load_sequence_kd_cache
    load_sequence_kd_cache(local.CACHE,local.INDEX,local.VOCAB,require_complete=True)
    sources=sorted(set(local.source_paths())|{Path(__file__).resolve(),ROOT/'scripts/evaluation/probe_cslt_mwer.py'})
    inputs,input_hashes,digest=local.input_inventory(index)
    hashes={str(path):sha256(path) for path in [*sources,CHECKPOINT,local.CACHE,local.INDEX,local.VOCAB,args.probe.resolve()]}
    hashes.update(input_hashes)
    identity=dict(initial_checkpoint_sha256=INITIAL_HASH,input_sha256=digest,
        cache_sha256=sha256(local.CACHE),probe_sha256=sha256(args.probe),
        sources={str(x):hashes[str(x)] for x in sources},
        recipe=dict(mwer_weight=weight,beam=8,topk=12,kd=.1,local=.05,seed=42,batch=2,accumulation=16))
    if not args.smoke:
        smoke=read(args.preflight/'manifest.json' if args.preflight.is_dir() else args.preflight)
        if smoke.get('status')!='completed' or smoke.get('smoke') is not True or smoke.get('identity')!=identity:
            raise RuntimeError('Smoke identity/status differs')
        if any(not smoke.get('runs',{}).get(k,{}).get('update_audit',{}).get('verified') for k in commands):
            raise RuntimeError('Smoke lacks actual optimizer update proof')
    verify_frozen(hashes)
    output.mkdir(parents=True)
    state=dict(status='preparing',runner_pid=os.getpid(),smoke=args.smoke,identity=identity,
               started_at=now(),runs={k:dict(status='pending',command=v) for k,v in commands.items()})
    write_json(output/'manifest.json',state)
    write_json(output/'provenance.json',dict(hashes=hashes,inputs=inputs,commands=commands))
    for source in sources:
        dest=output/'source'/source.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    references={sid:r['reference_ids'] for sid,r in inputs.items() if r['subset']=='dev'}
    config=read(CHECKPOINT.parent/'best_dev_metrics.json')['evaluation_config']
    child=None;active=None
    try:
        for active,command in commands.items():
            verify_frozen(hashes)
            work=output/active;work.mkdir()
            with (work/'launcher.stdout.log').open('x',encoding='utf-8') as stdout,(work/'launcher.stderr.log').open('x',encoding='utf-8') as stderr:
                child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,
                                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                state.update(status='running',active_run=active)
                state['runs'][active].update(status='running',process_id=child.pid,started_at=now())
                write_json(output/'manifest.json',state)
                print(f'{now()} Started {active}: PID={child.pid}',flush=True)
                code=child.wait();child=None
            verify_frozen(hashes)
            summary=audit(work,code,references,config,args.epochs,args.smoke)
            write_json(work/'training_summary.json',summary)
            state['runs'][active].update(summary)
            write_json(output/'manifest.json',state)
        state.update(status='completed',active_run=None,completed_at=now())
        write_json(output/'manifest.json',state)
        write_json(output/'comparison.json',dict(control=state['runs']['control'],mwer=state['runs']['mwer'],
            delta_wer_pp=state['runs']['mwer']['best_wer']-state['runs']['control']['best_wer'],
            note='Single-seed Dev; smoke metrics are not quality claims; Test/Android untouched'))
    except BaseException as error:
        stop_owned_child(child)
        state.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=repr(error),stopped_at=now())
        if active:state['runs'][active]['status']=state['status']
        write_json(output/'manifest.json',state)
        raise


if __name__=='__main__':main()
