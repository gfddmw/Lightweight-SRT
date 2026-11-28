"""Compare complete Dev-selected continuations before choosing a runtime export."""
import argparse
import hashlib
import json
from pathlib import Path

def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def compare_runs(entries):
    results=[];identities=[]
    for label,training,selection in entries:
        manifest=read(selection/'selection-manifest.json')
        if not manifest.get('complete') or manifest.get('split')!='dev' or manifest.get('test_used') is not False:
            raise ValueError('Only complete Dev selections allowed')
        if sha(selection/'selected-checkpoint.pt')!=manifest['selected_checkpoint_sha256']:
            raise ValueError('Selected checkpoint content mismatch')
        chosen=manifest['selected'];populations={};ids={}
        for population in ['gold_gloss','recognized_gloss']:
            rows=read(selection/(Path(chosen['checkpoint']).stem+'-'+population+'.json'))
            ids[population]=[(r['sample_id'],r['reference_text'],r['input_gloss']) for r in rows]
            populations[population]={k:chosen['populations'][population].get(k) for k in ['character_bleu4','critical_facts','guard_coverage','guarded_all_samples']}
        identities.append((manifest['guard_source_sha256'],ids))
        results.append(dict(label=label,training_directory=str(training),selection_directory=str(selection),
            selection_manifest_sha256=sha(selection/'selection-manifest.json'),checkpoint_sha256=manifest['selected_checkpoint_sha256'],
            selection_score=chosen['selection_score'],populations=populations))
    if not results or any(i!=identities[0] for i in identities):raise ValueError('Dev references/recognitions/guards differ')
    selected=max(results,key=lambda r:r['selection_score'])
    continuations=[r for r in results if r['label']!='previous']
    return dict(complete=True,split='dev',test_used=False,selected=selected,candidates=results,
        selected_continuation=max(continuations,key=lambda r:r['selection_score']) if continuations else selected,
        policy='Highest predeclared postguard Dev composite; automatic proxies only. Runtime precision and fixed Dev semantic review still required.',
        guard_sha256=identities[0][0])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',nargs=3,action='append',required=True,metavar=('LABEL','TRAINING','SELECTION'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();result=compare_runs([(a,Path(b),Path(c)) for a,b,c in args.run])
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(selected=result['selected']['label'],scores={r['label']:r['selection_score'] for r in result['candidates']})),flush=True)

if __name__=='__main__':main()
