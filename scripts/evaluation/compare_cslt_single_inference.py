"""Compare full Dev batch-1 inference with an audited batch-8 raw cache."""
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from torch.utils.data import DataLoader
from src.common.datasets.cslt_dataset import CSLTDataset, cslt_collate_fn
from src.student_model.architecture.multi_stream_stgcn import MultiStreamSTGCN
from src.student_model.architecture.cslt_model import CSLTModel
from src.student_model.tools.cslt_logit_cache import (
    sha256_file, extract_model_state_dict, load_raw_logit_cache,
    extract_raw_logit_cache, save_raw_logit_cache)
from src.student_model.tools.cslt_decode_diagnostics import BASELINE, run_search, write_json
from src.student_model.evaluation.error_analysis import compare_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--batch8-cache', required=True)
    parser.add_argument('--batch8-predictions', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    prior = load_raw_logit_cache(args.batch8_cache)
    identity = prior['provenance']
    if identity['checkpoint_sha256'] != sha256_file(args.checkpoint):
        raise ValueError('Checkpoint differs from audited batch-8 cache')
    index = ROOT/'data/csl_daily/vocabularies/global_index.json'
    vocab = ROOT/'data/csl_daily/vocabularies/gloss_vocab.json'
    if identity['index_sha256'] != sha256_file(index) or identity['vocabulary_sha256'] != sha256_file(vocab):
        raise ValueError('Index or vocabulary changed')
    dataset = CSLTDataset(global_index_path=str(index),subset='dev',load_teacher=False,
                          expected_num_points=42,cache_limit=0,num_prefetch_threads=1)
    if dataset.sample_ids != [r['sample_id'] for r in prior['records']]:
        raise ValueError('Dev coverage/order changed')
    for sid in dataset.sample_ids:
        if identity['skeletons'][sid] != sha256_file(ROOT/dataset.global_index[sid]['skeleton']):
            raise ValueError(f'Input changed: {sid}')
    baseline = json.loads(Path(args.batch8_predictions).read_text(encoding='utf-8'))
    out = Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.cuda.set_per_process_memory_fraction(.7)
    encoder = MultiStreamSTGCN(num_class=10,in_channels=3,
        graph_args={'layout':'openpose','strategy':'spatial'},edge_importance_weighting=True)
    model = CSLTModel(encoder=encoder).cuda().eval()
    model.load_state_dict(extract_model_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True)),strict=True)
    provenance = dict(identity,batch_size=1,runner_sha256=sha256_file(__file__),
                      batch8_cache_sha256=sha256_file(args.batch8_cache),
                      batch8_predictions_sha256=sha256_file(args.batch8_predictions))
    write_json(out/'status.json',dict(status='running',provenance=provenance))
    cache = extract_raw_logit_cache(model=model,
        dataloader=DataLoader(dataset,batch_size=1,shuffle=False,num_workers=0,collate_fn=cslt_collate_fn),
        device=torch.device('cuda'),provenance=provenance,expected_sample_ids=dataset.sample_ids,
        vocabulary=prior['vocabulary'],
        progress=lambda done,total: print(f'Single Dev {done}/{total}',flush=True) if done%100==0 or done==total else None)
    save_raw_logit_cache(cache,out/'dev_batch1_raw.pt')
    del prior, model
    torch.cuda.empty_cache()
    run_search(cache,[dict(BASELINE)],out/'decode',nbest_size=8,
        progress=lambda label,done,total: print(f'Decode {done}/{total}',flush=True))
    predictions = [json.loads(line)['top1'] for line in
                   (out/'decode/baseline.nbest.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    comparison = compare_predictions(baseline,predictions)
    comparison['scope'] = 'Full Dev FP32; batch-1 versus batch-8 with identical weights and decoder; not phone validation'
    comparison['changed_hypotheses'] = sum(a['hypothesis_ids']!=b['hypothesis_ids'] for a,b in zip(baseline,predictions))
    write_json(out/'paired.json',comparison)
    write_json(out/'status.json',dict(status='completed',provenance=provenance))


if __name__ == '__main__':
    main()
