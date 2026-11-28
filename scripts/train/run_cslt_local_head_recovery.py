"""Matched fresh/restored local-head initialization, retaining a common student."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.train import run_cslt_mwer_experiment as previous
from scripts.train import run_cslt_local_gloss_experiment as local
from scripts.train.run_cslt_sequence_experiment import now,sha256,verify_frozen
from scripts.train.run_cslt_task2_experiments import stop_owned_child,write_json

AUXILIARY=ROOT/'work_dir/CSL/local_gloss_20261113/local/epoch_6_loss_0.9567.pt'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def build_commands(output,*,epochs=5,smoke=False):
    base=previous.build_commands(output,weight=.1,epochs=epochs,smoke=smoke)['control']
    commands={}
    for arm in ['fresh','restored']:
        c=list(base);c[c.index('--work_dir')+1]=str(Path(output).resolve()/arm)
        if arm=='restored':c+=['--load_local_gloss_checkpoint',str(AUXILIARY)]
        commands[arm]=c
    return commands


def validate_diagnostics(directory,index):
    status=read(directory/'status.json');head=read(directory/'head_probe.json')
    if status.get('status')!='completed':raise ValueError('Recovery diagnostics are incomplete')
    identity=head['identity']
    if (identity['initial_checkpoint_sha256']!=previous.INITIAL_HASH
            or identity['full_checkpoint_sha256']!=sha256(AUXILIARY)
            or identity['fresh_head_matches_previous_run'] is not True):
        raise ValueError('Diagnostic model or initial-head identity mismatch')
    rows=head['rows'];ids=[r['sample_id'] for r in rows]
    if len(ids)<8 or len(ids)!=len(set(ids)) or any(index.get(s,{}).get('subset')!='train' for s in ids):
        raise ValueError('Train-only diagnostic rows required')
    for row in rows:
        if sha256(ROOT/index[row['sample_id']]['skeleton'])!=row['skeleton_sha256']:
            raise ValueError('Probe skeleton changed')
    for name,digest in identity['sources'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Diagnostic source changed')
    bn=read(directory/'bn_diagnostic.json')
    if abs(bn['evaluations']['initial']['metrics']['wer']-previous.INITIAL_WER)>1e-8:
        raise ValueError('Initial full Dev was not reproduced')
    return head


def check_head_initialization(work,arm,source_hash):
    meta=read(work/'run_metadata.json');provenance=meta.get('local_gloss_warmstart')
    if arm=='fresh':
        if provenance is not None:raise RuntimeError('Fresh control unexpectedly loaded auxiliary weights')
    elif (not isinstance(provenance,dict) or provenance.get('source_sha256')!=source_hash
            or provenance.get('source_epoch')!=6
            or provenance.get('loaded_head_sha256')!=meta['local_gloss_initial_state_sha256']):
        raise RuntimeError('Trained head initialization was not established')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',required=True,type=Path)
    p.add_argument('--diagnostics',required=True,type=Path)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--smoke',action='store_true');p.add_argument('--preflight',type=Path)
    args=p.parse_args();output=args.output_root.resolve()
    if output.exists():raise FileExistsError(output)
    if sha256(previous.CHECKPOINT)!=previous.INITIAL_HASH:raise ValueError('Initial student changed')
    if not args.smoke and not args.preflight:p.error('Full run requires a completed matching smoke')
    index=read(local.INDEX);validate_diagnostics(args.diagnostics,index)
    commands=build_commands(output,epochs=args.epochs,smoke=args.smoke)
    from src.common.sequence_kd_cache import load_sequence_kd_cache
    load_sequence_kd_cache(local.CACHE,local.INDEX,local.VOCAB,require_complete=True)
    sources=sorted(set(local.source_paths())|{Path(__file__).resolve(),Path(previous.__file__).resolve(),
        ROOT/'scripts/evaluation/diagnose_cslt_training_recovery.py'})
    inputs,input_hashes,digest=local.input_inventory(index)
    artifacts=[args.diagnostics/name for name in ['head_probe.json','bn_diagnostic.json','status.json']]
    hashes={str(p.resolve()):sha256(p) for p in [*sources,*artifacts,previous.CHECKPOINT,AUXILIARY,local.CACHE,local.INDEX,local.VOCAB]}
    hashes.update(input_hashes)
    identity=dict(student_sha256=previous.INITIAL_HASH,auxiliary_sha256=sha256(AUXILIARY),
        input_sha256=digest,cache_sha256=sha256(local.CACHE),
        sources={str(p):hashes[str(p)] for p in sources},
        diagnostic_sha256={p.name:sha256(p) for p in artifacts},
        recipe=dict(seed=42,local=.05,kd=.1,mwer=0.,head_modes=['fresh','restored'],batch=2,accumulation=16))
    if not args.smoke:
        path=args.preflight/'manifest.json' if args.preflight.is_dir() else args.preflight
        smoke=read(path)
        if smoke.get('status')!='completed' or smoke.get('smoke') is not True or smoke.get('identity')!=identity:
            raise RuntimeError('Matching completed CUDA smoke required')
        if any(not smoke['runs'][arm].get('update_audit',{}).get('verified') for arm in commands):
            raise RuntimeError('Smoke lacks actual optimizer update proof')
    verify_frozen(hashes);output.mkdir(parents=True)
    state=dict(status='preparing',smoke=args.smoke,runner_pid=os.getpid(),identity=identity,
        started_at=now(),runs={k:dict(status='pending',command=v) for k,v in commands.items()})
    write_json(output/'manifest.json',state)
    write_json(output/'provenance.json',dict(hashes=hashes,inputs=inputs,commands=commands))
    for source in sources:
        dest=output/'source'/source.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    references={sid:r['reference_ids'] for sid,r in inputs.items() if r['subset']=='dev'}
    config=read(previous.CHECKPOINT.parent/'best_dev_metrics.json')['evaluation_config']
    child=None;active=None
    try:
        for active,command in commands.items():
            verify_frozen(hashes);work=output/active;work.mkdir()
            with (work/'launcher.stdout.log').open('x',encoding='utf-8') as stdout,(work/'launcher.stderr.log').open('x',encoding='utf-8') as stderr:
                child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                state.update(status='running',active_run=active)
                state['runs'][active].update(status='running',process_id=child.pid,started_at=now())
                write_json(output/'manifest.json',state);print(f'{now()} Started {active}: PID={child.pid}',flush=True)
                code=child.wait();child=None
            verify_frozen(hashes);check_head_initialization(work,active,identity['auxiliary_sha256'])
            result=previous.audit(work,code,references,config,args.epochs,args.smoke)
            write_json(work/'training_summary.json',result)
            state['runs'][active].update(result);write_json(output/'manifest.json',state)
        a=read(output/'fresh/run_metadata.json');b=read(output/'restored/run_metadata.json')
        if a['local_gloss_initial_state_sha256']==b['local_gloss_initial_state_sha256']:
            raise RuntimeError('Head initialization intervention produced identical heads')
        state.update(status='completed',active_run=None,completed_at=now())
        write_json(output/'manifest.json',state)
        write_json(output/'comparison.json',dict(fresh=state['runs']['fresh'],restored=state['runs']['restored'],
            restored_minus_fresh_pp=state['runs']['restored']['best_wer']-state['runs']['fresh']['best_wer'],
            note='Only auxiliary initialization differs; smoke is not accuracy evidence; no Test or Android changes'))
    except BaseException as error:
        stop_owned_child(child);state.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=repr(error),stopped_at=now())
        if active:state['runs'][active]['status']=state['status']
        write_json(output/'manifest.json',state);raise


if __name__=='__main__':main()
