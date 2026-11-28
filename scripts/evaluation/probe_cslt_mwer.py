"""Train-only candidate-risk and gradient probe; no optimizer updates."""
import argparse
import json
import math
import random
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F
from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.ctc_mwer import CTCMWERLoss, generate_student_candidates
from src.student_model.evaluate_cslt import prepare_evaluation_input
from src.student_model.tools.cslt_logit_cache import extract_model_state_dict, sha256_file
from src.student_model.tools.cslt_decode_diagnostics import write_json

CHECKPOINT = ROOT/'work_dir/CSL/local_gloss_20261113/local/best_model_by_dev_wer.pt'
EXPECTED_HASH = '8ab0bf7574c2475679d3f312b269616f2d64efcb226b3b3fea0c0cf6c11d5bbe'


def probe_sources():
    return sorted(set((ROOT/'src/common').rglob('*.py')) |
                  set((ROOT/'src/student_model').rglob('*.py')) | {Path(__file__).resolve()})


def choose_weight(rows):
    """Target 10% of the GT logit-gradient norm on informative Train samples."""
    if not isinstance(rows,list) or len(rows)<8:
        raise ValueError('At least 8 probe rows required')
    for row in rows:
        for key in ['mwer','gt_ctc','mwer_gradient_norm','gt_gradient_norm','encoder_gradient_norm']:
            value=row.get(key)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
                raise ValueError('Probe losses and gradients must be finite numbers')
            if key!='mwer' and value<0:raise ValueError('Norms and GT CTC must be nonnegative')
        if type(row.get('risk_varied')) is not bool:raise ValueError('Invalid risk-varied flag')
    if sum(r['encoder_gradient_norm']>1e-12 for r in rows)<8:
        raise ValueError('Insufficient nonzero encoder gradients')
    ratios = [r['gt_gradient_norm']/r['mwer_gradient_norm'] for r in rows
              if r['risk_varied'] and r['mwer_gradient_norm'] > 1e-12]
    if len(ratios) < 8 or len(ratios) < .1*len(rows):
        raise ValueError('Insufficient informative candidates for a training experiment')
    if not all(math.isfinite(x) for x in ratios):raise ValueError('Nonfinite gradient ratio')
    return float(np.clip(.1*np.median(ratios), .001, 1.0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--samples',type=int,default=128)
    args=p.parse_args()
    if args.samples < 8:
        p.error('At least 8 Train samples required')
    if sha256_file(CHECKPOINT) != EXPECTED_HASH:
        raise ValueError('Initial checkpoint identity changed')
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(42);random.seed(42);np.random.seed(42)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.cuda.set_per_process_memory_fraction(.7)
    device=torch.device('cuda')
    index=ROOT/'data/csl_daily/vocabularies/global_index.json'
    ds=CSLTDataset(global_index_path=str(index),subset='train',load_teacher=False,
                   expected_num_points=42,cache_limit=0,num_prefetch_threads=1)
    chosen=random.Random(20261115).sample(range(len(ds)),min(args.samples,len(ds)))
    encoder=MultiStreamSTGCN(num_class=10,in_channels=3,
        graph_args={'layout':'openpose','strategy':'spatial'},edge_importance_weighting=True)
    model=CSLTModel(encoder=encoder).to(device).eval()
    model.load_state_dict(extract_model_state_dict(torch.load(CHECKPOINT,map_location='cpu',weights_only=True)),strict=True)
    criterion=CTCMWERLoss()
    identity=dict(checkpoint_sha256=EXPECTED_HASH,index_sha256=sha256_file(index),subset='train',
        vocabulary_sha256=sha256_file(index.with_name('gloss_vocab.json')),
        selection_seed=20261115,sample_ids=[ds.sample_ids[i] for i in chosen],
        beam_width=8,token_top_k=12,temperature=1,blank_bias=0,gt_injected=False,
        model_mode='eval; gradients enabled; no parameter update',
        sources={str(x.relative_to(ROOT)):sha256_file(x) for x in probe_sources()})
    rows=[]
    write_json(args.output/'status.json',dict(status='running',identity=identity))
    try:
        for i in chosen:
            sid=ds.sample_ids[i]
            if ds.global_index[sid]['subset']!='train':raise ValueError('Train-only guard')
            j,b,m,l,g,gl=prepare_evaluation_input(cslt_collate_fn([ds[i]]),device)
            output=model(joints=j,bones=b,motion=m)
            logits=output['ctc_logits'];lengths=(l+3)//4
            candidates=generate_student_candidates(logits,lengths)
            risk=criterion(logits,lengths,candidates,g,gl)
            gt=F.ctc_loss(logits.float().log_softmax(-1).transpose(0,1),g,
                          lengths.cpu(),gl.cpu(),blank=2004,reduction='sum',zero_infinity=False)/gl.sum()
            gm=torch.autograd.grad(risk,logits,retain_graph=True)[0]
            gc=torch.autograd.grad(gt,logits,retain_graph=True)[0]
            ge=torch.autograd.grad(risk,output['encoder_feat'])[0]
            norms=[float(x.norm()) for x in [gm,gc,ge]]
            if not all(math.isfinite(x) for x in [float(risk),float(gt),*norms]):
                raise ValueError('Nonfinite losses or gradients')
            d=dict(criterion.last_diagnostics)
            row=dict(sample_id=sid,input_frames=int(l[0]),reference_ids=g[0,:int(gl[0])].tolist(),
                hypotheses=candidates[0]['hypotheses'],diagnostics=d,
                risk_varied=d['risk_varied_samples']>0,mwer=float(risk.detach()),gt_ctc=float(gt.detach()),
                mwer_gradient_norm=norms[0],gt_gradient_norm=norms[1],encoder_gradient_norm=norms[2],
                skeleton_sha256=sha256_file(ROOT/ds.global_index[sid]['skeleton']))
            rows.append(row)
            del output,logits,gm,gc,ge,risk,gt
            if len(rows)%8==0:
                write_json(args.output/'status.json',dict(status='running',samples_done=len(rows),identity=identity))
                print(f'Train probe {len(rows)}/{len(chosen)}',flush=True)
        weight=choose_weight(rows)
        if sum(r['encoder_gradient_norm']>1e-12 for r in rows)<8:
            raise ValueError('Insufficient nonzero encoder gradients')
        result=dict(status='completed',gate_passed=True,identity=identity,rows=rows,
            informative_samples=sum(r['risk_varied'] for r in rows),samples=len(rows),
            selected_mwer_weight=weight,
            weight_rule='Clip 0.1*median(GT/MWER logit gradient norm) over informative samples to [0.001,1]',
            no_optimizer_updates=True,scope='Train-only diagnostic, not accuracy evaluation')
        write_json(args.output/'result.json',result)
        write_json(args.output/'status.json',dict(status='completed',gate_passed=True,selected_mwer_weight=weight,identity=identity))
        print(f'Probe passed; frozen MWER weight={weight:.8g}',flush=True)
    except BaseException as error:
        write_json(args.output/'status.json',dict(status='failed',error=repr(error),identity=identity))
        raise


if __name__=='__main__':main()
