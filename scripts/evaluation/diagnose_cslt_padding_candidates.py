"""Read-only model diagnostics on Dev; references never enter inference/search."""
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
from src.student_model.evaluate_cslt import prepare_evaluation_input, calibrate_ctc_logits
from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_decode
from src.student_model.evaluation.error_analysis import sentence_errors, summarize_errors, compare_predictions
from src.student_model.tools.cslt_logit_cache import extract_model_state_dict, extract_raw_logit_cache, save_raw_logit_cache, sha256_file
from src.student_model.tools.cslt_decode_diagnostics import BASELINE, run_search, write_json
from src.student_model.tools.cslt_padding_probe import probe_padding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--expected-predictions', required=True)
    parser.add_argument('--probe-count', type=int, default=32)
    args = parser.parse_args()
    if args.probe_count < 1:
        parser.error('probe-count must be positive')
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this full Dev diagnostic')
    torch.cuda.set_per_process_memory_fraction(.7)
    device = torch.device('cuda')
    index = ROOT/'data/csl_daily/vocabularies/global_index.json'
    vocabpath = ROOT/'data/csl_daily/vocabularies/gloss_vocab.json'
    vocab = json.loads(vocabpath.read_text(encoding='utf-8'))
    # The project vocabulary stores token-to-ID entries.
    vocabulary = {int(v): k for k,v in vocab['vocab'].items()}
    dataset = CSLTDataset(global_index_path=str(index), subset='dev', load_teacher=False,
                          expected_num_points=42, cache_limit=0, num_prefetch_threads=1)
    provenance = dict(checkpoint_sha256=sha256_file(args.checkpoint),
                      index_sha256=sha256_file(index), vocabulary_sha256=sha256_file(vocabpath),
                      subset='dev', precision='fp32', batch_size=8,
                      skeletons={sid: sha256_file(ROOT/dataset.global_index[sid]['skeleton'])
                                 for sid in dataset.sample_ids},
                      sources={str(p.relative_to(ROOT)): sha256_file(p) for p in
                               [Path(__file__), ROOT/'src/student_model/tools/cslt_padding_probe.py',
                                ROOT/'src/student_model/architecture/cslt_model.py',
                                ROOT/'src/student_model/architecture/st_gcn.py',
                                ROOT/'src/common/datasets/cslt_dataset.py']})
    write_json(out/'status.json', dict(status='running', stage='loading', provenance=provenance))
    encoder = MultiStreamSTGCN(num_class=10, in_channels=3,
                              graph_args={'layout':'openpose','strategy':'spatial'},
                              edge_importance_weighting=True)
    model = CSLTModel(encoder=encoder).to(device)
    model.load_state_dict(extract_model_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True)), strict=True)
    model.eval()
    expected = json.loads(Path(args.expected_predictions).read_text(encoding='utf-8'))
    def progress(done,total):
        if done%80 == 0 or done == total:
            print(f'Cache Dev {done}/{total}', flush=True)
    cache = extract_raw_logit_cache(model=model,
        dataloader=DataLoader(dataset,batch_size=8,shuffle=False,num_workers=0,collate_fn=cslt_collate_fn),
        device=device,provenance=provenance,expected_sample_ids=dataset.sample_ids,
        vocabulary=vocabulary,progress=progress)
    save_raw_logit_cache(cache,out/'dev_batch8_raw.pt')
    run_search(cache,[dict(BASELINE),dict(BASELINE,beam_width=50)],out/'candidates',
               nbest_size=8, reference_predictions=expected,
               progress=lambda label,done,total: print(f'{label} {done}/{total}',flush=True))
    # Choose probes by input-length quantiles, independent of prediction errors.
    order = sorted(range(len(dataset)), key=lambda i:(cache['records'][i]['input_frames'], i))
    longest = order[-1]
    count = min(args.probe_count,len(order)-1)
    chosen = [order[i*(len(order)-2)//max(1,count-1)] for i in range(count)]
    def streams(i):
        batch = cslt_collate_fn([dataset[i]])
        j,b,m,*_ = prepare_evaluation_input(batch,device)
        return dict(joints=j,bones=b,motion=m)
    partner = streams(longest)
    results=[]
    for i in chosen:
        result = probe_padding(model,streams(i),partner)
        logits=result.pop('logits');sid=dataset.sample_ids[i]
        result.update(sample_id=sid,partner_id=dataset.sample_ids[longest])
        result['predictions']={}
        for label,raw in logits.items():
            calibrated=calibrate_ctc_logits(raw,blank_id=2004,temperature=1.9,blank_bias=-.12)
            hyp=ctc_prefix_beam_decode(calibrated,blank_id=2004,beam_width=10,token_top_k=12)
            result['predictions'][label]=sentence_errors(sid,dataset.global_index[sid]['gloss_ids'],hyp,vocabulary)
        results.append(result)
        print(f'Padding probe {len(results)}/{count}',flush=True)
    summary={label:summarize_errors([r['predictions'][label] for r in results]) for label in ['single','padded','paired']}
    summary.update(probe_count=count,selection='Dev input-length quantiles; longest Dev partner',
                   scope='Diagnostic subset only; not full Dev or Android accuracy',
                   padding_changed_hypotheses=sum(r['predictions']['single']['hypothesis_ids']!=r['predictions']['padded']['hypothesis_ids'] for r in results),
                   partner_changed_hypotheses=sum(r['predictions']['padded']['hypothesis_ids']!=r['predictions']['paired']['hypothesis_ids'] for r in results),
                   rows=results)
    write_json(out/'padding.json',summary)
    write_json(out/'status.json',dict(status='completed',provenance=provenance))
    print('Completed',flush=True)


if __name__ == '__main__':
    main()
