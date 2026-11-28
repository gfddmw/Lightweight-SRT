"""Join actual Lite Dev outputs under anonymous names for assistant review."""
import argparse
import hashlib
import json
from pathlib import Path
import random

def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--baseline-dir',type=Path,required=True)
    p.add_argument('--candidate-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();selection=read(args.selection)
    if selection['split']!='dev' or selection['test_used'] is not False:raise ValueError('Dev selection only')
    sources=[('previous',args.baseline_dir),('candidate',args.candidate_dir)]
    random.Random(23487).shuffle(sources)
    records=[];tables={};hashes={}
    for label,(name,directory) in zip(['A','B'],sources):
        report=read(directory/'evaluation-summary.json')
        if report['split']!='dev' or report['test_used'] is not False or not report['complete']:raise ValueError('Complete Dev report required')
        rows=read(directory/'recognized_gloss.json');tables[label]={r['sample_id']:r for r in rows}
        hashes[label]=sha(directory/'recognized_gloss.json')
    for index,key in enumerate(selection['sample_ids'],1):
        a,b=tables['A'][key],tables['B'][key]
        if (a['reference_text'],a['input_gloss'])!=(b['reference_text'],b['input_gloss']):raise ValueError('Mismatched Dev input')
        item=dict(index=index,sample_id=key,reference_text=a['reference_text'],input_gloss=a['input_gloss'])
        for label,row in [('A',a),('B',b)]:
            item[label]=dict(raw_sentence=row['sentence'],status=row['status'],guard_failure=row['guard_failure'],
                accepted=row['status']=='success' and row['guard_failure'] is None)
        records.append(item)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/'anonymous-predictions.json').write_text(json.dumps(dict(complete=True,split='dev',test_used=False,
        selection_sha256=sha(args.selection),source_sha256=hashes,records=records),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (args.output_dir/'model-label-key.json').write_text(json.dumps({label:dict(model=name,directory=str(directory)) for label,(name,directory) in zip(['A','B'],sources)},indent=2)+'\n',encoding='utf8')
    print('Prepared anonymous Dev comparison',len(records),flush=True)

if __name__=='__main__':main()
