"""Separate auxiliary reinitialization and BN drift after unsuccessful fine-tuning."""
import argparse
import json
import random
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from src.common.datasets.cslt_dataset import CSLTDataset,cslt_collate_fn
from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.architecture.local_gloss_classification import LocalGlossClassification
from src.student_model.evaluate_cslt import prepare_evaluation_input,evaluate_model,replace_batchnorm_statistics
from src.student_model.evaluation.error_analysis import summarize_errors,compare_predictions
from src.student_model.tools.cslt_logit_cache import extract_model_state_dict,sha256_file
from scripts.train.run_cslt_local_gloss_experiment import state_dict_sha256
from src.student_model.tools.cslt_decode_diagnostics import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--samples',type=int,default=64);args=p.parse_args()
    if not 8<=args.samples<=256:p.error('samples must be 8..256')
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(42)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.cuda.set_per_process_memory_fraction(.7);device=torch.device('cuda')
    folder=ROOT/'work_dir/CSL/local_gloss_20261113/local'
    best=folder/'best_model_by_dev_wer.pt';fullpath=folder/'epoch_6_loss_0.9567.pt'
    selected=torch.load(best,map_location='cpu',weights_only=True)
    full=torch.load(fullpath,map_location='cpu',weights_only=True)
    initial=extract_model_state_dict(selected)
    if state_dict_sha256(initial)!=state_dict_sha256(full['model_state_dict']):
        raise ValueError('Full auxiliary checkpoint does not match selected student')
    encoder=MultiStreamSTGCN(num_class=10,in_channels=3,
        graph_args={'layout':'openpose','strategy':'spatial'},edge_importance_weighting=True)
    model=CSLTModel(encoder=encoder).to(device).eval();model.load_state_dict(initial,strict=True)
    with torch.random.fork_rng(devices=[]):fresh=LocalGlossClassification()
    trained=LocalGlossClassification()
    trained.load_state_dict({k.removeprefix('local_gloss.'):v for k,v in full['loss_state_dict'].items()},strict=True)
    source_meta=json.loads((ROOT/'work_dir/CSL/mwer_20261115/control/run_metadata.json').read_text(encoding='utf-8'))
    exact_fresh=state_dict_sha256(fresh.state_dict())==source_meta['local_gloss_initial_state_sha256']
    identity=dict(initial_checkpoint_sha256=sha256_file(best),full_checkpoint_sha256=sha256_file(fullpath),
        fresh_head_matches_previous_run=exact_fresh,seed=20261115,subset_probe='train',
        scope='No optimizer updates; full Dev counterfactual diagnostics, no Test',
        sources={str(x.relative_to(ROOT)):sha256_file(x) for x in [Path(__file__),
            ROOT/'src/student_model/architecture/local_gloss_classification.py',
            ROOT/'src/student_model/architecture/cslt_model.py',ROOT/'src/student_model/architecture/st_gcn.py']})
    fresh.to(device).eval();trained.to(device).eval()
    index=ROOT/'data/csl_daily/vocabularies/global_index.json'
    train=CSLTDataset(global_index_path=str(index),subset='train',load_teacher=False,cache_limit=0,num_prefetch_threads=1)
    chosen=random.Random(20261115).sample(range(len(train)),args.samples)
    rows=[];write_json(args.output/'status.json',dict(status='running',stage='train_gradient_probe',identity=identity))
    try:
        for i in chosen:
            j,b,m,l,g,gl=prepare_evaluation_input(cslt_collate_fn([train[i]]),device)
            out=model(joints=j,bones=b,motion=m)
            gt=F.ctc_loss(out['ctc_logits'].log_softmax(-1).transpose(0,1),g,
                ((l+3)//4).cpu(),gl.cpu(),blank=2004,reduction='sum')/gl.sum()
            main=torch.autograd.grad(gt,out['encoder_feat'])[0].detach()
            values={}
            for label,head in [('fresh',fresh),('trained',trained)]:
                features=out['encoder_feat'].detach().requires_grad_(True)
                loss=head(features,out['ctc_logits'].detach(),l,g,gl)
                grad=torch.autograd.grad(loss,features)[0]
                if not torch.isfinite(grad).all() or not torch.isfinite(loss):raise ValueError('Nonfinite gradient')
                norm=float(grad.norm());base=float(main.norm())
                values[label]=dict(loss=float(loss.detach()),gradient_norm=norm,
                    weighted_gradient_to_gt=.05*norm/max(base,1e-12),
                    cosine_gt=float(F.cosine_similarity(grad.flatten(),main.flatten(),dim=0)),
                    accepted_tokens=head.last_diagnostics['accepted_tokens'])
            sid=train.sample_ids[i]
            rows.append(dict(sample_id=sid,gt_loss=float(gt.detach()),gt_gradient_norm=float(main.norm()),heads=values,
                skeleton_sha256=sha256_file(ROOT/train.global_index[sid]['skeleton'])))
            del out,gt,main,features,grad,loss
            if len(rows)%8==0:print(f'Train auxiliary probe {len(rows)}/{args.samples}',flush=True)
        summary={}
        for label in ['fresh','trained']:
            summary[label]={key:float(np.median([r['heads'][label][key] for r in rows]))
                            for key in ['loss','gradient_norm','weighted_gradient_to_gt','cosine_gt']}
            summary[label]['opposed_to_gt_samples']=sum(r['heads'][label]['cosine_gt']<0 for r in rows)
        write_json(args.output/'head_probe.json',dict(identity=identity,summary=summary,rows=rows))
        print('Head probe',json.dumps(summary),flush=True)
        del full,fresh,trained
        dev=CSLTDataset(global_index_path=str(index),subset='dev',load_teacher=False,cache_limit=0,num_prefetch_threads=1)
        loader=DataLoader(dev,batch_size=8,shuffle=False,num_workers=0,collate_fn=cslt_collate_fn)
        vocab=json.loads(index.with_name('gloss_vocab.json').read_text(encoding='utf-8'))['vocab']
        vocabulary={int(v):k for k,v in vocab.items()};evaluations={}
        for label,path in [('initial',best),('control5_anchor_bn',ROOT/'work_dir/CSL/mwer_20261115/control/epoch_5_loss_0.8884.pt'),('mwer5_anchor_bn',ROOT/'work_dir/CSL/mwer_20261115/mwer/epoch_5_loss_0.8758.pt')]:
            # Filenames include measured losses; locate by epoch rather than assumed rounded values.
            if label!='initial':
                matches=list(path.parent.glob('epoch_5_loss_*.pt'))
                if len(matches)!=1:raise ValueError('Missing unique epoch5 checkpoint')
                path=matches[0]
            state=extract_model_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            model.load_state_dict(state,strict=True)
            changed=replace_batchnorm_statistics(model,initial) if label!='initial' else []
            predictions=[]
            metrics=evaluate_model(model,loader,device,vocabulary,fp16=False,show_progress=False,
                decoder='beam',decoder_options=dict(beam_width=10,token_top_k=12),
                ctc_temperature=1.9,ctc_blank_bias=-.12,prediction_records=predictions)
            if label=='initial':
                baseline=json.loads((folder/'dev_predictions_epoch_6.json').read_text(encoding='utf-8'))
                compare_predictions(baseline,predictions)
                if any(a['hypothesis_ids']!=b['hypothesis_ids'] for a,b in zip(baseline,predictions)):
                    raise ValueError('Initial Dev predictions failed to reproduce')
            summary=summarize_errors(predictions)
            evaluations[label]=dict(metrics=metrics,summary=summary,source_checkpoint=str(path),
                source_checkpoint_sha256=sha256_file(path),bn_buffer_count=len(changed))
            write_json(args.output/f'{label}.predictions.json',predictions)
            write_json(args.output/'bn_diagnostic.json',dict(identity=identity,evaluations=evaluations,
                scope='Counterfactual Dev diagnostic only; neither training nor phone accuracy claim'))
            print(label,metrics,flush=True)
        write_json(args.output/'status.json',dict(status='completed',identity=identity))
    except BaseException as error:
        write_json(args.output/'status.json',dict(status='failed',error=repr(error),identity=identity));raise


if __name__=='__main__':main()
