"""Bounded Train memorization/source-format diagnostic. No Test evaluation."""
import argparse
from contextlib import nullcontext
import gc
import json
import random
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.train.finetune_chinese_sentence_t5 import (torch,T5ForConditionalGeneration,Adafactor,
    load_tokenizer,training_examples,encode_source,encode_target,token_loss_weights,collate,evaluate,write_json,sha256)
from transformers import T5Config
from scripts.feature_extraction.cache_sentence_recognition import stratified_subset

def diagnostic_rows(rows, tokenizer, source_format):
    return [dict(r,source_ids=encode_source(r['gloss'],[],tokenizer,256,source_format=source_format),
                 target_ids=encode_target(r['target'],tokenizer,96),
                 weights=token_loss_weights(tokenizer.convert_ids_to_tokens(encode_target(r['target'],tokenizer,96)))) for r in rows]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--samples',type=int,default=64)
    args=p.parse_args()
    if min(args.steps,args.samples)<=0: p.error('positive diagnostic size required')
    torch.set_num_threads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda':
        torch.cuda.set_per_process_memory_fraction(.25)
        torch.backends.cuda.matmul.allow_tf32=False
    args.output_dir.mkdir(parents=True,exist_ok=True)
    annotations=json.loads((ROOT/'data/CSL/csl-daily.json').read_text(encoding='utf8'))
    selected=random.Random(43).sample(training_examples(annotations),args.samples)
    dev_all=[(k,v) for k,v in sorted(annotations.items()) if v['split']=='dev']
    dev=[dict(sample_id=k,gloss=v['gloss'],target=''.join(v['char'].split()),candidates=[]) for k,v in stratified_subset(dev_all,128)]
    tokenizer=load_tokenizer(ROOT/'pretrained/chinese_t5_small_17b1480')
    identity=dict(checkpoint_sha256=sha256(args.checkpoint),train_ids=[r['sample_id'] for r in selected],
        dev_ids=[r['sample_id'] for r in dev],test_used=False,steps=args.steps,seed=43,script_sha256=sha256(__file__),
        formatter_sha256=sha256(ROOT/'src/common/sentence_training_data.py'))
    write_json(args.output_dir/'identity.json',identity)
    results=[]
    for fmt in ['boundaries','plain']:
        random.seed(43);torch.manual_seed(43)
        checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        config=checkpoint['config'];model=T5ForConditionalGeneration(T5Config.from_dict(config))
        model.load_state_dict(checkpoint['model']);del checkpoint
        model.config.use_cache=False;model.gradient_checkpointing_enable();model.to(device)
        optimizer=Adafactor(model.parameters(),lr=3e-4,relative_step=False,scale_parameter=False,weight_decay=.01)
        train=diagnostic_rows(selected,tokenizer,fmt);validation=diagnostic_rows(dev,tokenizer,fmt)
        source,mask,target,weights=[t.to(device) for t in collate(train[:8])]
        shifted=model._shift_right(target)
        assert torch.all(shifted[:,0]==101) and torch.equal(shifted[:,1:],target[:,:-1].masked_fill(target[:,:-1]==-100,0))
        assert all(r['target_ids'][-1]==102 and 101 not in r['target_ids'] for r in train)
        def assess(stage):
            out={}
            for name,rows in [('train',train),('dev',validation)]:
                metrics,predictions=evaluate(model,rows,tokenizer,device,config['suppressed_token_ids'])
                out[name]=metrics
                write_json(args.output_dir/(fmt+'-'+stage+'-'+name+'.json'),predictions)
            return out
        before=assess('before');losses=[];started=time.perf_counter()
        for step in range(args.steps):
            model.train();batch=random.sample(train,min(16,len(train)))
            source,mask,target,weights=[t.to(device) for t in collate(batch)]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16) if device.type=='cuda' else nullcontext():
                logits=model(input_ids=source,attention_mask=mask,labels=target,use_cache=False).logits
                loss=torch.nn.functional.cross_entropy(logits.float().reshape(-1,logits.size(-1)),target.reshape(-1),ignore_index=-100,reduction='none').reshape_as(target)
                loss=(loss*weights).sum()/weights.sum().clamp(min=1)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
            if (step+1)%50==0:print(json.dumps(dict(format=fmt,step=step+1,loss=sum(losses[-50:])/50)),flush=True)
        after=assess('after')
        result=dict(source_format=fmt,before=before,after=after,initial_loss=sum(losses[:20])/min(20,len(losses)),final_loss=sum(losses[-20:])/min(20,len(losses)),seconds=time.perf_counter()-started,
            decoder_shift_exact=True,target_eos_verified=True,gpu_peak_mb=torch.cuda.max_memory_allocated()/1024**2 if device.type=='cuda' else 0)
        results.append(result);write_json(args.output_dir/'diagnostic-summary.json',dict(complete=len(results)==2,identity=identity,results=results))
        print(json.dumps(dict(format=fmt,train_exact=after['train']['overall_exact_sentence_accuracy'],dev_bleu4=after['dev']['character_bleu4'])),flush=True)
        del model,optimizer;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
    print('DIAGNOSTIC_COMPLETE',flush=True)

if __name__=='__main__':main()
