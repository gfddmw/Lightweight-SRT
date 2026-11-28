"""Build and audit synthetic Train pairs without using held-out text."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.common.sentence_pair_augmentation import build_augmented_pairs,validate_augmented_pairs

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-per-parent',type=int,default=6)
    args=p.parse_args()
    annotation_path=ROOT/'data/CSL/csl-daily.json'
    annotations=json.loads(annotation_path.read_text(encoding='utf8'))
    rows=build_augmented_pairs(annotations,args.max_per_parent)
    validate_augmented_pairs(rows,annotations)
    payload=dict(complete=True,split='train',synthetic=True,test_used=False,max_per_parent=args.max_per_parent,
        annotations_sha256=sha(annotation_path),generator_sha256=sha(ROOT/'src/common/sentence_pair_augmentation.py'),
        summary=dict(pairs=len(rows),parents=len({r['parent_id'] for r in rows}),categories=dict(Counter(r['transform']['kind'] for r in rows))),records=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(payload['summary'],ensure_ascii=False))

if __name__=='__main__':main()
