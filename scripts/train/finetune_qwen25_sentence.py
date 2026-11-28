"""LoRA fine-tune Qwen2.5-0.5B-Instruct for CSL-Daily gloss-to-Chinese sentence translation.

Trained jointly on clean gold glosses + realistic Stage D5 recognized glosses so the
model learns both accurate sign-order reordering and robust recognition error correction.
Uses an ultra-short prompt (`手语词：{gloss}`) for <25ms mobile prefill latency.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QWEN_LIBS = PROJECT_ROOT / ".tools" / "qwen-training-libs"
if str(QWEN_LIBS) not in sys.path:
    sys.path.insert(0, str(QWEN_LIBS))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, TaskType, get_peft_model

from src.student_model.evaluation.cslt_metrics import calculate_corpus_bleu, calculate_wer


BASE_MODEL = PROJECT_ROOT / "pretrained" / "qwen2_5_0_5b_instruct"
DATA_DIR = PROJECT_ROOT / "output" / "qwen25-sentence-data-20261128"
VIVO_50_RESULTS = PROJECT_ROOT / "output" / "p2-vivos50-e2e-sentences-20261128" / "results.json"
DEFAULT_WORK_DIR = PROJECT_ROOT / "work_dir" / "sentence_qwen25_0_5b_20261128"

PROMPT_TEMPLATE = "<|im_start|>user\n将手语词忠实译成中文：{gloss}<|im_end|>\n<|im_start|>assistant\n"
EOS_SUFFIX = "<|im_end|>"


def build_training_examples(train_rows: list[dict], seed: int = 42, max_noisy_wer: float = 0.25) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    examples: list[tuple[str, str]] = []
    seen_clean: set[tuple[str, str]] = set()

    # 1. All unique clean gold gloss -> Chinese sentence pairs (anchor exact grammar/facts)
    for r in train_rows:
        g = r["reference_gloss"].strip()
        s = r["reference_sentence"].strip()
        if g and s and (g, s) not in seen_clean:
            seen_clean.add((g, s))
            examples.append((g, s))

    # 2. Unique light-noise Stage D5 perturbed-recognition pairs (0 < WER <= max_noisy_wer)
    #    Teaches real D5 typo/boundary repair WITHOUT rewarding hallucination of dropped clauses!
    kept_noisy = 0
    dropped_noisy = 0
    seen_noisy: set[tuple[str, str]] = set()
    wers_kept: list[float] = []
    for r in train_rows:
        ref_g = r["reference_gloss"].strip()
        rec_g = r["recognized_gloss"].strip()
        s = r["reference_sentence"].strip()
        if not rec_g or not s or rec_g == ref_g:
            continue
        key = (rec_g, s)
        if key in seen_noisy or key in seen_clean:
            continue
        ref_toks = ref_g.split()
        rec_toks = rec_g.split()
        wer = calculate_wer([ref_toks], [rec_toks]) / 100.0
        has_overlap = bool(set(ref_toks) & set(rec_toks))
        if 0.0 < wer <= max_noisy_wer and has_overlap:
            seen_noisy.add(key)
            examples.append((rec_g, s))
            kept_noisy += 1
            wers_kept.append(wer)
        else:
            dropped_noisy += 1

    mean_noisy_wer = (sum(wers_kept) / len(wers_kept) * 100.0) if wers_kept else 0.0
    print(
        f"Training mix: clean_unique={len(seen_clean)} + light_noisy_d5={kept_noisy} "
        f"(mean_noisy_wer={mean_noisy_wer:.1f}%, max_noisy_wer={max_noisy_wer:.2f}, dropped={dropped_noisy})",
        flush=True,
    )
    rng.shuffle(examples)
    return examples


class GlossSentenceDataset(Dataset):
    def __init__(self, pairs: list[tuple[str, str]], tokenizer, max_len: int = 112):
        self.samples = []
        eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        for gloss, sent in pairs:
            prompt = PROMPT_TEMPLATE.format(gloss=gloss)
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            target_ids = tokenizer.encode(sent, add_special_tokens=False) + [eos_id]
            input_ids = prompt_ids + target_ids
            if len(input_ids) > max_len:
                continue
            labels = [-100] * len(prompt_ids) + target_ids
            self.samples.append((input_ids, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def make_collate(pad_id: int):
    def collate(batch):
        max_l = max(len(x[0]) for x in batch)
        input_ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_l), dtype=torch.long)
        labels = torch.full((len(batch), max_l), -100, dtype=torch.long)
        for i, (ids, lbs) in enumerate(batch):
            L = len(ids)
            input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i, :L] = torch.tensor(lbs, dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
    return collate


def load_vivo50() -> list[dict]:
    raw = VIVO_50_RESULTS.read_bytes()
    txt = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
    return json.loads(txt)["records"]


@torch.inference_mode()
def evaluate_samples(model, tokenizer, rows: list[dict], gloss_key: str, device: torch.device, batch_size: int = 16) -> tuple[float, list[dict]]:
    model.eval()
    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    preds = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        prompts = [PROMPT_TEMPLATE.format(gloss=r[gloss_key].strip()) for r in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=64,
            do_sample=False,
            use_cache=True,
            eos_token_id=eos_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        for j, seq in enumerate(out):
            gen_ids = seq[in_len:].tolist()
            if eos_id in gen_ids:
                gen_ids = gen_ids[: gen_ids.index(eos_id)]
            txt = tokenizer.decode(gen_ids, skip_special_tokens=True).strip().replace("\n", "")
            preds.append(txt)

    tokenizer.padding_side = orig_padding_side
    refs_chars = [list(r["reference_sentence"].strip()) for r in rows]
    hyps_chars = [list(p) for p in preds]
    bleu4 = float(calculate_corpus_bleu(refs_chars, hyps_chars))
    detailed = [
        {
            "sample_id": r["sample_id"],
            "reference_sentence": r["reference_sentence"],
            "input_gloss": r[gloss_key],
            "prediction": p,
        }
        for r, p in zip(rows, preds)
    ]
    return bleu4, detailed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-noisy-wer", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL), trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_rows = json.loads((DATA_DIR / "train_d5_pairs.json").read_text(encoding="utf-8"))
    dev_rows = json.loads((DATA_DIR / "dev_d5_pairs.json").read_text(encoding="utf-8"))
    vivo50 = load_vivo50()
    dev_eval_200 = [dev_rows[int(i * (len(dev_rows) - 1) / 199)] for i in range(200)]

    pairs = build_training_examples(train_rows, seed=args.seed, max_noisy_wer=args.max_noisy_wer)
    dataset = GlossSentenceDataset(pairs, tokenizer, max_len=112)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=make_collate(tokenizer.pad_token_id),
        num_workers=0,
        pin_memory=True,
    )
    print(f"Training dataset: {len(dataset)} pairs ({len(loader)} batches/epoch)", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL),
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.config.use_cache = False

    # Zero-shot check on vivo-50 before LoRA
    zs_bleu, zs_det = evaluate_samples(model, tokenizer, vivo50, "predicted_gloss", device)
    print(f"Zero-shot Qwen2.5-0.5B on vivo-50 char BLEU-4: {zs_bleu:.2f}", flush=True)
    (args.work_dir / "vivo50_zeroshot.json").write_text(json.dumps(zs_det, ensure_ascii=False, indent=2), encoding="utf-8")

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.10,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    total_steps = math.ceil(len(loader) / args.grad_accum) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.10), total_steps)

    best_bleu = -1.0
    best_adapter = args.work_dir / "best_lora_adapter"
    history = []
    half_step = len(loader) // 2

    def run_eval_checkpoint(tag: str, loss_val: float, elapsed_s: float) -> None:
        nonlocal best_bleu
        dev200_bleu, _ = evaluate_samples(model, tokenizer, dev_eval_200, "recognized_gloss", device)
        v50_bleu, v50_det = evaluate_samples(model, tokenizer, vivo50, "predicted_gloss", device)
        v50_gold_bleu, _ = evaluate_samples(model, tokenizer, vivo50, "reference_gloss", device)
        rec = {
            "checkpoint": tag,
            "train_loss": loss_val,
            "dev200_rec_bleu4": dev200_bleu,
            "vivo50_rec_bleu4": v50_bleu,
            "vivo50_gold_bleu4": v50_gold_bleu,
            "seconds": elapsed_s,
        }
        history.append(rec)
        print(
            f"==> Checkpoint {tag} ({elapsed_s:.1f}s): dev200_rec_BLEU4={dev200_bleu:.2f} | "
            f"vivo50_rec_BLEU4={v50_bleu:.2f} | vivo50_gold_BLEU4={v50_gold_bleu:.2f}",
            flush=True,
        )
        if dev200_bleu > best_bleu:
            best_bleu = dev200_bleu
            model.save_pretrained(str(best_adapter))
            (args.work_dir / "vivo50_best.json").write_text(json.dumps(v50_det, ensure_ascii=False, indent=2), encoding="utf-8")
        model.train()

    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        running_loss = 0.0
        steps_in_ep = 0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(loader, 1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss / args.grad_accum
            loss.backward()
            running_loss += loss.item() * args.grad_accum
            steps_in_ep += 1

            if step % args.grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % 200 == 0 or step == len(loader):
                peak_mb = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0
                print(
                    f"  Epoch {epoch}/{args.epochs} step {step}/{len(loader)} "
                    f"loss={running_loss/steps_in_ep:.4f} lr={scheduler.get_last_lr()[0]:.2e} peak_vram={peak_mb:.0f}MB",
                    flush=True,
                )
            if step == half_step:
                run_eval_checkpoint(f"e{epoch}_half", running_loss / max(1, steps_in_ep), time.perf_counter() - t_ep)

        run_eval_checkpoint(f"e{epoch}_end", running_loss / max(1, steps_in_ep), time.perf_counter() - t_ep)

    # Merge best LoRA into standalone BF16/FP32 HF checkpoint for ONNX INT4 export
    print("\nMerging best LoRA adapter into standalone model...", flush=True)
    del model
    torch.cuda.empty_cache()
    base_clean = AutoModelForCausalLM.from_pretrained(str(BASE_MODEL), torch_dtype=torch.float32)
    from peft import PeftModel
    merged = PeftModel.from_pretrained(base_clean, str(best_adapter)).merge_and_unload()
    merged_dir = args.work_dir / "merged_model"
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))

    (args.work_dir / "training_summary.json").write_text(
        json.dumps({"zeroshot_vivo50_bleu4": zs_bleu, "best_dev200_bleu4": best_bleu, "history": history}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"DONE! Merged model saved to {merged_dir}", flush=True)


if __name__ == "__main__":
    main()
