"""Train a compact offline Chinese sentence generator; select on Dev, never Test."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from src.student_model.architecture.gloss_sentence_model import GlossSentenceModel, prepare_sentence_pairs
from src.student_model.evaluation import cslt_metrics


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def collate(rows, corrupt=False, vocab_size=0):
    inputs = []
    for row in rows:
        ids = list(row["source_ids"])
        if corrupt and random.random() < 0.5:
            noisy = []
            for token in ids[:-1]:
                chance = random.random()
                if chance < 0.04:
                    continue
                noisy.append(random.randrange(4, vocab_size) if chance < 0.055 else token)
                if chance > 0.98:
                    noisy.append(token)
            ids = (noisy or ids[:-1]) + [2]
        inputs.append(torch.tensor(ids, dtype=torch.long))
    source = pad_sequence(inputs, batch_first=True)
    target = pad_sequence([torch.tensor(r["target_ids"], dtype=torch.long) for r in rows], batch_first=True)
    return source, target, rows


@torch.inference_mode()
def evaluate(model, rows, target_vocab, device, batch_size=96):
    model.eval()
    references, predictions, records = [], [], []
    total_loss, tokens = 0.0, 0
    for start in range(0, len(rows), batch_size):
        source, target, batch = collate(rows[start:start + batch_size])
        source, target = source.to(device), target.to(device)
        logits = model(source, target[:, :-1])
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), target[:, 1:].reshape(-1), ignore_index=0, reduction="sum")
        total_loss += float(loss)
        tokens += int(target[:, 1:].ne(0).sum())
        output = model.generate(source, 64).cpu().tolist()
        for row, ids in zip(batch, output):
            text = target_vocab.decode_characters(ids)
            references.append(list(row["text"]))
            predictions.append(list(text))
            records.append({"sample_id": row["sample_id"], "gloss": row["gloss"], "reference": row["text"], "prediction": text})
    return {
        "loss": total_loss / max(tokens, 1), "samples": len(rows),
        "exact_sentence_accuracy": sum(a == b for a, b in zip(references, predictions)) / len(rows),
        "character_bleu4": cslt_metrics.calculate_corpus_bleu(references, predictions),
        "character_rouge_l": cslt_metrics.calculate_corpus_rouge_l(references, predictions),
        "character_error_rate": cslt_metrics.calculate_wer(references, predictions) / 100,
    }, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--embedding-dim", type=int, default=192)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--copy-attention", action="store_true")
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.30)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
    annotation_path = ROOT / "data/CSL/csl-daily.json"
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    source_vocab, target_vocab, pairs = prepare_sentence_pairs(annotations, source_characters=args.copy_attention)
    configuration = {"source_vocab_size": len(source_vocab.tokens), "target_vocab_size": len(target_vocab.tokens),
                     "embedding_dim": args.embedding_dim, "hidden_dim": args.hidden_dim, "dropout": 0.15,
                     "copy_attention": args.copy_attention}
    vocabulary = {"schema_version": 1, "source_tokens": source_vocab.tokens, "target_tokens": target_vocab.tokens,
                  "pad_id": 0, "bos_id": 1, "eos_id": 2, "unk_id": 3, "max_source_tokens": 128 if args.copy_attention else 64, "max_target_tokens": 64,
                  "source_mode": "characters" if args.copy_attention else "gloss", "boundary_token": "<sep>" if args.copy_attention else None}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.output_dir / "vocabulary.json", vocabulary)
    train_pairs = {(r["gloss"], r["text"]) for r in pairs["train"]}
    audit = {"annotations_sha256": hashlib.sha256(annotation_path.read_bytes()).hexdigest(),
             "splits": {s: len(rows) for s, rows in pairs.items()},
             "exact_pair_overlap_with_train": {s: sum((r["gloss"], r["text"]) in train_pairs for r in pairs[s]) for s in ["dev", "test"]},
             "unseen_target_character_count": {s: sum(c not in target_vocab.indices for r in pairs[s] for c in r["text"]) for s in ["dev", "test"]},
             "configuration": configuration, "seed": args.seed, "device": str(device),
             "selection": "highest Dev character BLEU-4; no Test selection", "training_input_corruption": "50% examples: 4% delete, 1.5% substitute, 2% repeat"}
    model = GlossSentenceModel(**configuration).to(device)
    audit["parameters"] = sum(p.numel() for p in model.parameters())
    save_json(args.output_dir / "training-manifest.json", audit)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(pairs["train"]) / args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min((step + 1) / 200, 1.0) * (0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * min(step, total_steps) / total_steps))))
    history, best, stale, start_epoch = [], -1.0, 0, 1
    if args.resume and (args.output_dir / "last.pt").is_file():
        state = torch.load(args.output_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"]); scheduler.load_state_dict(state["scheduler"])
        history, best, stale, start_epoch = state["history"], state["best"], state["stale"], state["epoch"] + 1
    print(json.dumps({"event": "training_start", **audit}, ensure_ascii=True), flush=True)
    wall_start = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        indices = list(range(len(pairs["train"]))); random.shuffle(indices)
        train_loss, count = 0.0, 0
        epoch_start = time.perf_counter()
        for offset in range(0, len(indices), args.batch_size):
            batch = [pairs["train"][i] for i in indices[offset:offset + args.batch_size]]
            source, target, _ = collate(batch, corrupt=True, vocab_size=len(source_vocab.tokens))
            source, target = source.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(source, target[:, :-1])
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), target[:, 1:].reshape(-1), ignore_index=0, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step()
            train_loss += float(loss) * len(batch); count += len(batch)
            if count % (args.batch_size * 50) < args.batch_size:
                print(json.dumps({"event": "batch", "epoch": epoch, "samples": count, "total": len(indices), "loss": train_loss / count,
                                  "gpu_peak_mb": torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0}), flush=True)
        dev, predictions = evaluate(model, pairs["dev"], target_vocab, device)
        record = {"epoch": epoch, "train_loss": train_loss / count, "dev": dev, "epoch_seconds": time.perf_counter() - epoch_start}
        history.append(record)
        if dev["character_bleu4"] > best:
            best, stale = dev["character_bleu4"], 0
            torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "config": configuration, "epoch": epoch, "dev": dev}, args.output_dir / "best.pt")
            save_json(args.output_dir / "best-dev-predictions.json", predictions)
        else:
            stale += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "config": configuration, "epoch": epoch, "history": history, "best": best, "stale": stale}, args.output_dir / "last.pt")
        save_json(args.output_dir / "history.json", history)
        print(json.dumps({"event": "epoch_done", **record, "best_dev_bleu4": best}, ensure_ascii=True), flush=True)
        if stale >= args.patience:
            break
    save_json(args.output_dir / "training-complete.json", {"complete": True, "epochs": len(history), "selected_on": "dev_character_bleu4", "best_dev_bleu4": best, "wall_seconds": time.perf_counter() - wall_start})
    print("TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
