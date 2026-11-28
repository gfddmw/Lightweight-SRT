"""Fine-tune a pinned pretrained Chinese T5 on clean/actual noisy Train pairs.

All selection uses Dev only. Test is never tokenized or evaluated here.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".tools/sentence-training-libs"))
sys.path.insert(0, str(ROOT))
if os.name == "nt":
    _dll_directory = os.add_dll_directory(str(Path(sys.executable).resolve().parent))
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import T5ForConditionalGeneration, Adafactor
from src.common.sentence_training_data import load_tokenizer, training_examples, encode_source, encode_target, token_loss_weights
from src.student_model.evaluation.sentence_semantics import score_critical_facts, validate_critical_meaning
from scripts.evaluation.run_local_sentence_evaluation import summarize_sentences
from scripts.feature_extraction.cache_sentence_recognition import json_digest, select_samples, stratified_subset


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_recognition(path, split, annotations, *, root=ROOT):
    """Verify cache provenance and actual selected inputs before consuming rows.

    CUDA extraction is permitted when its original checkpoint is mapped to the
    deployed PTL by the pinned manifest and recorded CPU parity audit.
    """
    path, root = Path(path), Path(root)
    cache = json.loads(path.read_text(encoding="utf-8"))
    if cache.get("complete") is not True:
        raise ValueError("Recognition cache is incomplete")
    identity, rows = cache.get("identity", {}), cache["records"]
    if split not in ('train', 'dev') or identity.get('split') != split:
        raise ValueError('Recognition split mismatch')
    if identity.get('schema_version') != 1:
        raise ValueError('Unsupported recognition cache identity schema')
    ids = identity.get('selection_ids', [])
    if (len(ids) != len(set(ids)) or any(k not in annotations or annotations[k]['split'] != split for k in ids)):
        raise ValueError('Recognition selection contains duplicate or forbidden split IDs')
    if (identity.get('samples') != len(rows) or len(ids) != len(rows) or
            [r['sample_id'] for r in rows] != ids or identity.get('selection_sha256') != json_digest(ids)):
        raise ValueError('Recognition count/selection mismatch')
    selected = select_samples(annotations, split)
    if identity.get('full_selection_samples') != len(selected):
        raise ValueError('Recognition full selection count mismatch')
    stratified_limit, pilot_limit = identity.get('stratified_limit', 0), identity.get('pilot_limit', 0)
    if not isinstance(stratified_limit, int) or not isinstance(pilot_limit, int) or min(stratified_limit, pilot_limit) < 0:
        raise ValueError('Invalid recognition selection limits')
    if stratified_limit:
        selected = stratified_subset(selected, stratified_limit)
    if pilot_limit:
        selected = selected[:pilot_limit]
    if ids != [k for k, _ in selected]:
        raise ValueError('Recognition selection does not match declared sampling policy')
    assets = root / 'android/app/src/main/assets'
    model = assets / 'csl_daily_holistic77_residual020_v1.ptl'
    manifest_path = model.with_suffix('.ptl.manifest.json')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    expected = {'annotations_sha256': sha256(root / 'data/CSL/csl-daily.json'),
                'model_sha256': sha256(model), 'vocabulary_sha256': sha256(assets / 'csl_daily_gloss_vocab.txt'),
                'calibration_manifest_sha256': sha256(manifest_path), 'decoder': manifest['decoder']}
    for key, value in expected.items():
        if identity.get(key) != value:
            raise ValueError('Recognition identity mismatch: ' + key)
    if manifest['output_sha256'] != expected['model_sha256']:
        raise ValueError('Recognition deployed model manifest/hash mismatch')
    source_hash = identity.get('source_checkpoint_sha256')
    if source_hash:
        if source_hash != manifest.get('source_checkpoint_sha256'):
            raise ValueError('Recognition source checkpoint/model mismatch')
        source_path = manifest.get('source_checkpoint')
        if source_path and Path(source_path).is_file() and sha256(source_path) != source_hash:
            raise ValueError('Recognition original source checkpoint hash mismatch')
        # Cache v1 stores the audit hash rather than its location. Retain support
        # for the existing pinned audit location, plus adjacent portable audits.
        parity_paths = [path.parent / 'runtime-parity.json',
                        root / 'work_dir/sentence_pretrained_recognition_20261031/runtime-parity.json']
        if identity.get('runtime_parity_path'):
            parity_paths.insert(0, Path(identity['runtime_parity_path']))
        parity_path = next((p for p in parity_paths if p.is_file() and sha256(p) == identity.get('runtime_parity_sha256')), None)
        if parity_path is None:
            raise ValueError('Recognition source model requires its hash-verified runtime parity report')
        parity = json.loads(parity_path.read_text(encoding='utf-8'))
        parity_records = parity.get('records', [])
        first_dev_ids = [k for k, _ in select_samples(annotations, 'dev')[:20]]
        if (parity.get('checkpoint_sha256') != source_hash or parity.get('deployed_ptl_sha256') != expected['model_sha256'] or
                parity.get('parity_samples', 0) < 20 or parity.get('top1_mismatches') != 0 or parity.get('top3_mismatches') != 0 or
                [r['sample_id'] for r in parity_records[:20]] != first_dev_ids or len(parity_records) < 20 or
                any(not r.get('top1_equal') or not r.get('top3_token_ids_equal') for r in parity_records)):
            raise ValueError('Recognition runtime parity/model mapping mismatch')
    elif identity.get('device') != 'cpu' or not identity.get('torch_runtime', '').startswith('1.13.1'):
        raise ValueError('Recognition PTL cache requires CPU 1.13.1 or audited source checkpoint provenance')
    entries = []
    for row in rows:
        if row.get("split") != split:
            raise ValueError("Recognition split mismatch")
        metadata = annotations[row['sample_id']]
        if (row["reference_text"] != "".join(metadata["char"].split()) or
                row.get('reference_gloss') != ' '.join(metadata['gloss'].split())):
            raise ValueError("Recognition reference mismatch")
        feature_hash = sha256(root / 'processed/csl_daily/skeletons77' / (row['sample_id'] + '.npy'))
        if row.get('feature_sha256') != feature_hash:
            raise ValueError('Recognition feature hash mismatch: ' + row['sample_id'])
        entries.append((row['sample_id'], feature_hash))
    if identity.get('features_sha256') != json_digest(entries):
        raise ValueError('Recognition aggregate feature identity mismatch')
    return rows


def build_run_identity(args, annotations_path, clean_ids, dev_ids, device, initial_checkpoint=None):
    """Content identity for epoch-boundary continuation, independent of output path."""
    pretrained_files = ['pytorch_model.bin', 'config.json', 'vocab.txt', 'tokenizer_config.json', 'special_tokens_map.json']
    settings = {key: getattr(args, key) for key in ('clean_epochs', 'noise_epochs', 'batch_size', 'accumulation',
                'learning_rate', 'max_source', 'max_target', 'train_limit', 'dev_limit')}
    settings.update(source_format=getattr(args,'source_format','boundaries'),
                    augmentation_ratio=getattr(args,'augmentation_ratio',0.),
                    recognition_input=getattr(args,'recognition_input','n_best'))
    return {'schema_version': 1, 'pretrained_revision': '17b148003055516673e35e99aa367e4a5f3fdd5c',
            'pretrained_files': {name: sha256(args.pretrained / name) if (args.pretrained / name).is_file() else None for name in pretrained_files},
            'annotations_sha256': sha256(annotations_path), 'settings': settings, 'initial_checkpoint': initial_checkpoint,
            'augmentation_sha256': sha256(args.augmentation_file) if getattr(args,'augmentation_file',None) else None,
            'clean_selection_ids': list(clean_ids), 'dev_selection_ids': list(dev_ids),
            'recognition_caches': {key: {'sha256': sha256(getattr(args, key)),
                'identity': json.loads(getattr(args, key).read_text(encoding='utf-8')).get('identity')}
                if getattr(args, key) else None for key in ('noise_cache', 'dev_cache')},
            'recipe': {'seed': 43, 'critical_token_weight': 1.8, 'noise_error_sampling_weight': 3,
                       'noise_draws': 'len(clean)', 'noise_learning_rate_divisor': 3, 'optimizer': 'Adafactor fixed LR',
                       'weight_decay': .01, 'gradient_clip': 1., 'clean_phase_end_epoch': args.clean_epochs},
            'source_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in (Path(__file__),
                ROOT / 'src/common/sentence_training_data.py', ROOT / 'src/common/sentence_pair_augmentation.py',
                ROOT / 'src/student_model/evaluation/sentence_semantics.py')},
            'runtime': {'torch': torch.__version__, 'python': sys.version, 'device': str(device),
                        'cuda_devices': torch.cuda.device_count() if device.type == 'cuda' else 0}}


def capture_rng_state(include_cuda=None):
    if include_cuda is None:
        include_cuda = torch.cuda.is_initialized()
    return {'python': random.getstate(), 'torch_cpu': torch.get_rng_state().clone(),
            'torch_cuda': [state.cpu().clone() for state in torch.cuda.get_rng_state_all()] if include_cuda else []}


def restore_rng_state(state):
    if not isinstance(state, dict) or not all(k in state for k in ('python', 'torch_cpu', 'torch_cuda')):
        raise ValueError('Unsupported legacy checkpoint: complete Python/Torch RNG states are required')
    random.setstate(state['python'])
    torch.set_rng_state(state['torch_cpu'].cpu())
    if state['torch_cuda']:
        if not torch.cuda.is_available() or len(state['torch_cuda']) != torch.cuda.device_count():
            raise ValueError('Checkpoint CUDA RNG device count mismatch')
        torch.cuda.set_rng_state_all(state['torch_cuda'])


def read_resume_checkpoint(output_dir, identity):
    """Read/validate before mkdir, tokenizer.save_pretrained or any manifest write."""
    output_dir = Path(output_dir)
    last = torch.load(output_dir / 'last.pt', map_location='cpu', weights_only=False)
    if 'run_input_identity' not in last or 'rng_state' not in last:
        raise ValueError('Unsupported legacy checkpoint: run identity and complete RNG state are missing; use a new run directory')
    identity_path = output_dir / 'run-input-identity.json'
    if (not identity_path.is_file() or json.loads(identity_path.read_text(encoding='utf-8')) != identity or
            last['run_input_identity'] != identity):
        raise ValueError('Resume input/configuration identity mismatch; existing outputs were not modified')
    state = last['rng_state']
    if not isinstance(state, dict) or not all(k in state for k in ('python', 'torch_cpu', 'torch_cuda')):
        raise ValueError('Unsupported legacy checkpoint: incomplete RNG state')
    try:
        random.Random().setstate(state['python'])
        cpu = state['torch_cpu']
        if not isinstance(cpu, torch.Tensor) or cpu.dtype != torch.uint8 or cpu.shape != torch.get_rng_state().shape:
            raise ValueError('Invalid CPU RNG state')
        cuda = state['torch_cuda']
        if not isinstance(cuda, list) or len(cuda) != identity['runtime']['cuda_devices']:
            raise ValueError('CUDA RNG state/device count mismatch')
        if any(not isinstance(s, torch.Tensor) or s.dtype != torch.uint8 or s.ndim != 1 for s in cuda):
            raise ValueError('Invalid CUDA RNG state')
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError('Unsupported checkpoint RNG state: ' + str(error)) from error
    return last


def load_initial_checkpoint(model, path, configuration):
    """Warm start weights only; intentionally retain fresh optimizer/history/RNG."""
    path = Path(path)
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    parent_config = checkpoint.get('config')
    if not isinstance(parent_config, dict):
        raise ValueError('Initial checkpoint lacks a verifiable model configuration')
    for key in ('vocab_size', 'd_model', 'num_layers', 'num_decoder_layers', 'num_heads', 'd_kv', 'd_ff',
                'feed_forward_proj', 'relative_attention_num_buckets', 'relative_attention_max_distance',
                'tie_word_embeddings', 'eos_token_id', 'decoder_start_token_id', 'pad_token_id'):
        if parent_config.get(key) != configuration.get(key):
            raise ValueError('Initial checkpoint configuration/token compatibility mismatch: ' + key)
    model.load_state_dict(checkpoint['model'], strict=True)
    return {'path': str(path.resolve()), 'sha256': sha256(path), 'parent_epoch': checkpoint.get('epoch'),
            'parent_phase': checkpoint.get('phase'), 'mode': 'weights only; fresh optimizer/history/RNG'}


def tokenize(rows, tokenizer, max_source, max_target, *, source_format='boundaries',use_alternatives=True):
    result = []
    for row in rows:
        if row.get('kind') == 'recognized_dev' and not row['gloss'].strip():
            result.append(dict(row))
            continue
        source = encode_source(row["gloss"], row.get("candidates", []) if use_alternatives else [], tokenizer, max_source,source_format=source_format)
        target = encode_target(row["target"], tokenizer, max_target)
        weights = token_loss_weights(tokenizer.convert_ids_to_tokens(target))
        result.append(dict(row, source_ids=source, target_ids=target, weights=weights))
    return result


def collate(rows):
    source = pad_sequence([torch.tensor(r["source_ids"], dtype=torch.long) for r in rows], batch_first=True, padding_value=0)
    target = pad_sequence([torch.tensor(r["target_ids"], dtype=torch.long) for r in rows], batch_first=True, padding_value=-100)
    weights = pad_sequence([torch.tensor(r["weights"], dtype=torch.float) for r in rows], batch_first=True, padding_value=0)
    return source, source.ne(0), target, weights


def sample_augmented_clean(clean,augmented,ratio):
    """Replace a bounded fraction, keeping total epoch/optimizer budget fixed."""
    if not 0<=ratio<=1:raise ValueError('Augmentation replacement ratio outside 0..1')
    if not augmented or not ratio:return list(clean)
    from collections import Counter
    count=int(len(clean)*ratio)
    frequency=Counter(r['transform']['kind'] for r in augmented)
    return random.sample(clean,len(clean)-count)+random.choices(augmented,
        weights=[1/math.sqrt(frequency[r['transform']['kind']]) for r in augmented],k=count)


def decode(ids, tokenizer):
    ids = [int(x) for x in ids]
    if ids and ids[0] == 101:
        ids = ids[1:]
    if 102 not in ids:
        return ""
    ids = ids[:ids.index(102)]
    if not ids or 100 in ids:
        return ""
    # Bert's detokenizer inserts spaces between Chinese characters. Remove those
    # spaces while preserving the vocabulary's subword joining for Latin text.
    return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=True).replace(" ", "").strip()


@torch.inference_mode()
def evaluate(model, rows, tokenizer, device, suppressed, batch_size=24, max_target=96):
    model.eval()
    records = [None] * len(rows)
    pending = []
    for index, row in enumerate(rows):
        if row['gloss'].strip():
            pending.append((index, row))
        else:
            records[index] = {'sample_id': row['sample_id'], 'reference_text': row['target'], 'input_gloss': row['gloss'],
                              'candidates': row.get('candidates', []), 'sentence': '', 'status': 'empty_recognition',
                              'guard_failure': 'EmptyRecognition'}
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    for offset in range(0, len(pending), batch_size):
        indexed_batch = pending[offset:offset+batch_size]
        batch = [row for _, row in indexed_batch]
        source, mask, _, _ = collate(batch)
        with amp():
            generated = model.generate(input_ids=source.to(device), attention_mask=mask.to(device), use_cache=True,
                                       max_new_tokens=max_target, do_sample=False, num_beams=1, suppress_tokens=suppressed)
        for (index, row), ids in zip(indexed_batch, generated.cpu().tolist()):
            text = decode(ids, tokenizer)
            alternatives = [(c["gloss"], c.get("relative_weight", 0)) for c in row.get("candidates", [])]
            guard = validate_critical_meaning(row["gloss"], text, alternatives) if text else "IncompleteOutput"
            records[index] = {"sample_id": row["sample_id"], "reference_text": row["target"], "input_gloss": row["gloss"],
                            "candidates": row.get("candidates", []), "sentence": text,
                            "status": "success" if text else "incomplete", "guard_failure": guard}
    summary = summarize_sentences(records)
    summary["critical_facts"] = score_critical_facts([r["reference_text"] for r in records], [r["sentence"] for r in records])
    guarded = [dict(r, status="success" if not r["guard_failure"] else "rejected", sentence=r["sentence"] if not r["guard_failure"] else "") for r in records]
    summary["guarded_all_samples"] = summarize_sentences(guarded)
    summary['guarded_all_samples']['critical_facts'] = score_critical_facts(
        [r['reference_text'] for r in guarded], [r['sentence'] for r in guarded])
    summary["guard_accepted"] = sum(not r["guard_failure"] for r in records)
    summary["guard_coverage"] = summary["guard_accepted"] / len(rows) if rows else 0.
    return summary, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained", type=Path, default=ROOT / "pretrained/chinese_t5_small_17b1480")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--noise-cache", type=Path)
    parser.add_argument("--dev-cache", type=Path)
    parser.add_argument("--clean-epochs", type=int, default=6)
    parser.add_argument("--noise-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--max-source", type=int, default=256)
    parser.add_argument("--max-target", type=int, default=96)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--dev-limit", type=int, default=0)
    parser.add_argument('--source-format',choices=['boundaries','plain'],default='boundaries')
    parser.add_argument('--recognition-input',choices=['n_best','best_only'],default='n_best')
    parser.add_argument('--augmentation-file',type=Path)
    parser.add_argument('--augmentation-ratio',type=float,default=0.,help='Fraction of clean rows replaced by synthetic draws, bounded 0..1')
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument("--resume", action="store_true")
    continuation.add_argument('--initial-checkpoint', type=Path, help='Warm start model weights; fresh optimizer/history in a new output directory')
    args = parser.parse_args()
    if min(args.clean_epochs, args.noise_epochs, args.train_limit, args.dev_limit) < 0 or min(args.batch_size, args.accumulation, args.max_source, args.max_target) <= 0:
        parser.error('Epochs/limits must be nonnegative; batch, accumulation and token limits must be positive')
    if not 0<=args.augmentation_ratio<=1 or (args.augmentation_ratio and not args.augmentation_file):
        parser.error('Augmentation ratio must be in 0..1 and nonzero ratio requires its dataset')
    torch.set_num_threads(2)
    random.seed(43); torch.manual_seed(43)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.35)
        torch.backends.cuda.matmul.allow_tf32 = False
    annotations_path = ROOT / "data/CSL/csl-daily.json"
    annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
    clean = training_examples(annotations)
    if args.train_limit:
        clean = clean[:args.train_limit]
    # Cache/identity validation is deliberately before any run-directory writes.
    # Record even clean-phase cache inputs so a later phase cannot silently swap.
    noise_rows = read_recognition(args.noise_cache, 'train', annotations) if args.noise_cache else None
    dev_rows = read_recognition(args.dev_cache, 'dev', annotations) if args.dev_cache else None
    augmented=[]
    if args.augmentation_file:
        from src.common.sentence_pair_augmentation import validate_augmented_pairs
        payload=json.loads(args.augmentation_file.read_text(encoding='utf8'))
        if (payload.get('complete') is not True or payload.get('split')!='train' or payload.get('test_used') is not False or
                payload.get('annotations_sha256')!=sha256(annotations_path) or
                payload.get('generator_sha256')!=sha256(ROOT/'src/common/sentence_pair_augmentation.py')):
            raise ValueError('Augmentation dataset provenance/hash mismatch')
        augmented=validate_augmented_pairs(payload['records'],annotations)
        # A limited experiment cannot receive synthetic parents outside its Train selection.
        parent_ids={r['sample_id'] for r in clean}
        augmented=[r for r in augmented if r['parent_id'] in parent_ids]
    tokenizer = load_tokenizer(args.pretrained)
    encode_rows=lambda rows:tokenize(rows,tokenizer,args.max_source,args.max_target,
        source_format=args.source_format,use_alternatives=args.recognition_input=='n_best')
    clean = encode_rows(clean)
    augmented=encode_rows(augmented)
    dev = [{"sample_id": k, "gloss": " ".join(v["gloss"].split()), "target": "".join(v["char"].split()), "candidates": [], "kind": "dev"}
           for k, v in sorted(annotations.items()) if v["split"] == "dev"]
    if args.dev_limit:
        dev = dev[:args.dev_limit]
    dev = encode_rows(dev)
    suppressed = [i for i, token in enumerate(tokenizer.convert_ids_to_tokens(list(range(tokenizer.vocab_size))))
                  if token.startswith("[unused") or token.startswith("extra") or token in ["[PAD]", "[CLS]", "[UNK]", "[MASK]"]]
    model = T5ForConditionalGeneration.from_pretrained(str(args.pretrained), local_files_only=True)
    model.config.eos_token_id = 102
    model.config.decoder_start_token_id = 101
    model.config.pad_token_id = 0
    model.config.use_cache = False
    model.generation_config.eos_token_id = 102
    model.generation_config.decoder_start_token_id = 101
    model.generation_config.pad_token_id = 0
    model.gradient_checkpointing_enable()
    configuration = model.config.to_dict()
    configuration.update(max_source_tokens=args.max_source, max_target_tokens=args.max_target, suppressed_token_ids=suppressed,
        source_format=args.source_format,use_recognition_alternatives=args.recognition_input=='n_best')
    initial_checkpoint = None
    if args.initial_checkpoint:
        initial_checkpoint = load_initial_checkpoint(model, args.initial_checkpoint, configuration)
    elif args.resume:
        identity_path = args.output_dir / 'run-input-identity.json'
        if identity_path.is_file():
            initial_checkpoint = json.loads(identity_path.read_text(encoding='utf-8')).get('initial_checkpoint')
            if initial_checkpoint and sha256(initial_checkpoint['path']) != initial_checkpoint['sha256']:
                raise ValueError('Resume initial checkpoint identity mismatch')
    run_identity = build_run_identity(args, annotations_path, [r['sample_id'] for r in clean],
                                      [r['sample_id'] for r in dev], device, initial_checkpoint)
    last = read_resume_checkpoint(args.output_dir, run_identity) if args.resume else None
    if not args.resume and any((args.output_dir / name).exists() for name in ('last.pt', 'best.pt', 'training-manifest.json', 'run-input-identity.json')):
        raise ValueError('Output directory already contains a training run; use --resume or a new output directory')
    model.to(device)
    optimizer = Adafactor(model.parameters(), lr=args.learning_rate, relative_step=False, scale_parameter=False,
                          warmup_init=False, weight_decay=.01)
    history, best, start_epoch = [], -1., 1
    if args.resume:
        model.load_state_dict(last["model"]); optimizer.load_state_dict(last["optimizer"])
        history, best, start_epoch = last["history"], last["best"], last["epoch"] + 1
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(args.output_dir / "tokenizer"))
    write_json(args.output_dir / "config.json", configuration)
    write_json(args.output_dir / 'run-input-identity.json', run_identity)
    manifest = {"pretrained_revision": "17b148003055516673e35e99aa367e4a5f3fdd5c", "pretrained_sha256": sha256(args.pretrained / "pytorch_model.bin"),
                "annotations_sha256": sha256(annotations_path), "parameters": sum(p.numel() for p in model.parameters()),
                "clean_train_unique_pairs": len(clean), "dev_samples": len(dev), "test_used": False, "seed": 43,
                "critical_token_weight": 1.8, "optimizer": "Adafactor fixed LR", "learning_rate": args.learning_rate,
                "batch_size": args.batch_size, "gradient_accumulation": args.accumulation, "device": str(device),
                "mixed_precision": "bfloat16" if device.type == "cuda" else "float32", "configuration": configuration,
                "selection": "Dev mean(0.65 * normalized character BLEU4 + 35 * lexical critical exact rate); clean and recognized when available",
                'run_input_identity': run_identity, 'initial_checkpoint': initial_checkpoint,
                "scope": "lexical critical metrics are proxies, not human semantic accuracy; Train CTC cache is in-sample"}
    manifest.update(source_format=args.source_format,recognition_input=args.recognition_input,augmentation_pairs=len(augmented),
        augmentation_ratio=args.augmentation_ratio,augmentation_sampling='inverse sqrt category frequency; replace clean fraction, fixed epoch budget',
        augmentation_sha256=sha256(args.augmentation_file) if args.augmentation_file else None)
    write_json(args.output_dir / "training-manifest.json", manifest)
    print(json.dumps({"event": "training_start", "parameters": manifest["parameters"], "clean_pairs": len(clean), "dev": len(dev), "device": str(device)}), flush=True)
    noise, recognized_dev = None, []
    started = time.perf_counter()
    if last is not None:
        restore_rng_state(last['rng_state'])
    for epoch in range(start_epoch, args.clean_epochs + args.noise_epochs + 1):
        phase = "clean" if epoch <= args.clean_epochs else "recognized_mix"
        if phase == "recognized_mix" and noise is None:
            if not args.noise_cache or not args.dev_cache:
                raise ValueError("Noise phase requires real Train and Dev recognition caches")
            noise = encode_rows([r for r in training_examples(annotations, noise_rows) if r["kind"] == "recognized"])
            recognized_dev = encode_rows([{"sample_id": r["sample_id"], "gloss": r["predicted_gloss"], "target": r["reference_text"],
                                       "candidates": r.get("candidates", []), "kind": "recognized_dev"} for r in dev_rows])
            manifest.update(train_recognition_sha256=sha256(args.noise_cache), dev_recognition_sha256=sha256(args.dev_cache),
                            recognized_train_pairs=len(noise), recognized_dev_samples=len(recognized_dev),
                            recognition_error_sampling_weight=3, noise_phase_learning_rate=args.learning_rate/3)
            write_json(args.output_dir / "training-manifest.json", manifest)
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate / 3
            # Clean-only and noisy-Dev scores have different selection populations.
            # Re-select among noise-trained checkpoints; retain clean best separately.
            if not any(r["phase"] == "recognized_mix" for r in history):
                best = -1.
                if (args.output_dir / "best.pt").exists():
                    (args.output_dir / "best.pt").replace(args.output_dir / "best-clean.pt")
        rows = sample_augmented_clean(clean,augmented,args.augmentation_ratio)
        if noise:
            noise_weights = [3 if r["gloss"].split() != annotations[r["sample_id"]]["gloss"].split() else 1 for r in noise]
            rows += random.choices(noise, weights=noise_weights, k=len(clean))
        random.shuffle(rows)
        model.train(); optimizer.zero_grad(set_to_none=True)
        total, loss_sum, epoch_start = 0, 0., time.perf_counter()
        for offset in range(0, len(rows), args.batch_size):
            batch = rows[offset:offset+args.batch_size]
            source, mask, target, weights = [t.to(device) for t in collate(batch)]
            with torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext():
                output = model(input_ids=source, attention_mask=mask, labels=target, use_cache=False)
                losses = torch.nn.functional.cross_entropy(output.logits.float().reshape(-1, output.logits.size(-1)), target.reshape(-1), ignore_index=-100, reduction="none").reshape_as(target)
                loss = (losses * weights).sum() / weights.sum().clamp(min=1)
            (loss / args.accumulation).backward()
            if ((offset // args.batch_size + 1) % args.accumulation == 0) or offset + args.batch_size >= len(rows):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
            total += len(batch); loss_sum += float(loss.detach()) * len(batch)
            if total % (args.batch_size * 100) < args.batch_size:
                print(json.dumps({"event": "batch", "phase": phase, "epoch": epoch, "samples": total, "total": len(rows), "loss": loss_sum/total,
                                  "gpu_peak_mb": torch.cuda.max_memory_allocated()/1024**2 if device.type == "cuda" else 0}), flush=True)
        metrics, predictions = evaluate(model, dev, tokenizer, device, suppressed, max_target=args.max_target)
        observed, observed_predictions = (evaluate(model, recognized_dev, tokenizer, device, suppressed, max_target=args.max_target) if recognized_dev else (None, []))
        populations = [m for m in [metrics, observed] if m]
        score = sum(.65*m["character_bleu4"] + 35*(m["critical_facts"]["critical_exact_rate"] or 0) for m in populations)/len(populations)
        record = {"epoch": epoch, "phase": phase, "loss": loss_sum/total, "dev": metrics, "recognized_dev": observed, "selection_score": score, "seconds": time.perf_counter()-epoch_start}
        history.append(record)
        if score > best:
            best = score
            torch.save({"model": {k: v.detach().cpu() for k,v in model.state_dict().items()}, "config": configuration,
                        "epoch": epoch, "phase": phase, "metrics": metrics, "recognized_dev": observed, "selection_score": score}, args.output_dir / "best.pt")
            write_json(args.output_dir / "best-dev-predictions.json", predictions)
            write_json(args.output_dir / "best-recognized-dev-predictions.json", observed_predictions)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "history": history, "best": best,
                    'run_input_identity': run_identity, 'rng_state': capture_rng_state()}, args.output_dir / "last.pt")
        write_json(args.output_dir / "history.json", history)
        print(json.dumps({"event": "epoch_done", "epoch": epoch, "phase": phase, "train_loss": loss_sum/total, "dev_bleu4": metrics["character_bleu4"],
                          "dev_critical_exact": metrics["critical_facts"]["critical_exact_rate"], "recognized_dev_bleu4": observed["character_bleu4"] if observed else None,
                          "selection_score": score, "seconds": record["seconds"]}), flush=True)
    write_json(args.output_dir / "training-complete.json", {"complete": True, "epochs": len(history), "best_selection_score": best,
                                                            "wall_seconds": time.perf_counter()-started, "test_used": False})
    print("TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
