"""Train-only sentence pairs and the identical Python/Android source format."""
from pathlib import Path
import re
import sys

BOUNDARY_TOKENS = ["[unused1]", "[unused2]", "[unused3]", "[unused4]", "[unused5]"]
PREFIX = "手语译文："


def token_loss_weights(tokens, multiplier=1.8):
    """Soft emphasis on lexical critical tokens; not a semantic span parser."""
    critical = re.compile(r"[0-9零〇一二两三四五六七八九十百千万亿不没未无别勿我你他她们今昨明前后早晚午]")
    return [0.0 if token == "[PAD]" else multiplier if critical.search(token) else 1.0 for token in tokens]


def load_tokenizer(directory):
    root = Path(__file__).resolve().parents[2]
    libraries = root / ".tools/sentence-training-libs"
    if libraries.is_dir() and str(libraries) not in sys.path:
        sys.path.insert(0, str(libraries))
    from transformers import BertTokenizer
    tokenizer = BertTokenizer.from_pretrained(str(directory), local_files_only=True, do_lower_case=False)
    tokenizer.add_special_tokens({"additional_special_tokens": BOUNDARY_TOKENS})
    return tokenizer


def format_source(gloss, candidates=None, *, source_format='boundaries'):
    if source_format not in ('boundaries', 'plain'):
        raise ValueError('Unsupported source format: ' + source_format)
    separator = ' [unused1] ' if source_format == 'boundaries' else ' '
    primary = " ".join(gloss.split())
    if not primary:
        raise ValueError("Empty primary recognition")
    value = PREFIX + separator.join(primary.split())
    candidates = candidates or []
    alternatives = []
    for candidate in candidates:
        text = " ".join(candidate["gloss"].split())
        if text and text != primary and text not in alternatives:
            alternatives.append(text)
    if candidates:
        for text in alternatives[:2]:
            value += " [unused2] " + separator.join(text.split())
        weight = next((float(c.get("relative_weight", 0)) for c in candidates if " ".join(c["gloss"].split()) == primary), 0)
        marker = "[unused3]" if weight >= .7 else "[unused4]" if weight >= .45 else "[unused5]"
        value += " " + marker
    return value


def encode_source(gloss, candidates, tokenizer, max_length=256, *, source_format='boundaries'):
    primary = tokenizer.encode(format_source(gloss, source_format=source_format), add_special_tokens=True)
    if len(primary) > max_length:
        raise ValueError("Primary utterance exceeds model input length")
    choices = list(candidates or [])
    while choices:
        encoded = tokenizer.encode(format_source(gloss, choices, source_format=source_format), add_special_tokens=True)
        if len(encoded) <= max_length:
            return encoded
        alternatives = [c for c in choices if " ".join(c["gloss"].split()) != " ".join(gloss.split())]
        if alternatives:
            choices.remove(alternatives[-1])
        else:
            choices = []
    return primary


def encode_target(text, tokenizer, max_length=96):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids or len(ids) + 1 > max_length:
        raise ValueError("Target exceeds bound or is empty")
    return ids + [tokenizer.sep_token_id]


def training_examples(annotations, noise_rows=None):
    rows, seen = [], set()
    for sample_id in sorted(annotations):
        sample = annotations[sample_id]
        if sample["split"] != "train":
            continue
        gloss, text = " ".join(sample["gloss"].split()), "".join(sample["char"].split())
        if (gloss, text) not in seen:
            seen.add((gloss, text))
            rows.append({"sample_id": sample_id, "gloss": gloss, "target": text, "candidates": [], "kind": "clean"})
    for noisy in noise_rows or []:
        sample = annotations.get(noisy["sample_id"])
        if sample is None or sample["split"] != "train" or noisy.get("split", "train") != "train":
            raise ValueError("Only verified Train recognition may enter fine-tuning")
        target = "".join(sample["char"].split())
        if noisy.get("reference_text", target) != target:
            raise ValueError("Recognition target mismatch")
        if noisy["predicted_gloss"].strip():
            rows.append({"sample_id": noisy["sample_id"], "gloss": noisy["predicted_gloss"], "target": target,
                         "candidates": noisy.get("candidates", []), "kind": "recognized"})
    return rows
