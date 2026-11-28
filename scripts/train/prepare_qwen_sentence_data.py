"""Generate realistic Stage D5 recognized glosses on CSL-Daily Train/Dev for Qwen2.5-0.5B fine-tuning.

To avoid overfitting to Stage D5's low training WER (~4.7%), we run D5 on Train with
eval-mode BatchNorm + sequence-head dropout and mild keypoint/temporal perturbation,
producing realistic ~25-35% WER sign-recognition confusions directly from D5's weights.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.deploy.csl_daily_contract import CONTRACT
from scripts.deploy.export_for_android import (
    CslDailyAndroidWrapper,
    _build_model,
    _detect_sequence_head_config,
    _load_weights,
)
from src.student_model.evaluation.cslt_metrics import calculate_wer


OUT_DIR = PROJECT_ROOT / "output" / "qwen25-sentence-data-20261128"


def load_gloss_vocab() -> dict[int, str]:
    vocab_path = PROJECT_ROOT / "android" / "app" / "src" / "main" / "assets" / "csl_daily_gloss_vocab.txt"
    mapping: dict[int, str] = {}
    for idx, line in enumerate(vocab_path.read_text(encoding="utf-8").splitlines()):
        tok = line.strip()
        if idx >= CONTRACT.token_min_id and idx <= CONTRACT.token_max_id and tok:
            mapping[idx] = tok
    return mapping


def decode_calibrated_greedy(logits_2d: np.ndarray, id2gloss: dict[int, str]) -> str:
    """Fast calibrated CTC greedy decoding matching CONTRACT temperature & blank_bias."""
    scaled = logits_2d.astype(np.float32) / float(CONTRACT.temperature)
    scaled[:, CONTRACT.blank_id] += float(CONTRACT.blank_bias)
    ids = scaled.argmax(axis=-1).tolist()
    tokens: list[str] = []
    prev = -1
    for i in ids:
        if i != CONTRACT.blank_id and i != prev:
            word = id2gloss.get(i)
            if word:
                tokens.append(word)
        prev = i
    return " ".join(tokens)


def enable_mc_dropout_only(model: nn.Module) -> None:
    """Keep BatchNorm in eval mode while enabling Dropout layers for realistic Train noise."""
    model.eval()
    for mod in model.modules():
        if isinstance(mod, (nn.Dropout, nn.Dropout1d, nn.Dropout2d)):
            mod.train()


def perturb_joints(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Apply mild realistic camera-like keypoint noise + frame drop to simulate Dev/phone WER."""
    # x: [1, 3, T, 77, 1]
    out = x.clone()
    T = out.shape[2]
    # 1. Mild Gaussian coordinate jitter (simulates MediaPipe tracking noise)
    noise_std = float(rng.uniform(0.008, 0.022))
    mask_nonzero = (out[:, :2].abs().sum(dim=1, keepdim=True) > 1e-6).to(out.dtype)
    jitter = torch.randn_like(out[:, :2]) * noise_std * mask_nonzero
    out[:, :2] = out[:, :2] + jitter
    # 2. Random short hand-dropout / temporal masking (1-2 blocks of 4-10% frames)
    n_masks = int(rng.integers(1, 3))
    for _ in range(n_masks):
        span = max(2, int(T * rng.uniform(0.05, 0.14)))
        if span < T:
            start = int(rng.integers(0, T - span))
            out[:, :, start : start + span, 9:51, :] = 0.0
    # 3. Mild temporal resampling (0.85x - 1.15x)
    scale = float(rng.uniform(0.85, 1.15))
    new_t = max(16, int(round(T * scale)))
    if new_t != T:
        out_2d = out.squeeze(4)  # [1, 3, T, 77]
        out_2d = torch.nn.functional.interpolate(out_2d, size=(new_t, 77), mode="bilinear", align_corners=False)
        out = out_2d.unsqueeze(4)
    return out


@torch.inference_mode()
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    id2gloss = load_gloss_vocab()
    global_idx = json.loads((PROJECT_ROOT / "data/csl_daily/vocabularies/global_index.json").read_text(encoding="utf-8"))
    skel_dir = PROJECT_ROOT / "processed/csl_daily/skeletons77"

    raw = torch.load(CONTRACT.checkpoint_path, map_location="cpu", weights_only=False)
    state = {k.removeprefix("module."): v for k, v in (raw.get("model_state_dict") or raw.get("state_dict") or raw).items()}
    model = _build_model(**_detect_sequence_head_config(state))
    _load_weights(model, CONTRACT.checkpoint_path)
    wrapper = CslDailyAndroidWrapper(model).to(device)

    rng = np.random.default_rng(20261128)
    train_items = [(sid, meta) for sid, meta in sorted(global_idx.items()) if meta.get("subset") == "train" and (skel_dir / f"{sid}.npy").is_file()]
    dev_items = [(sid, meta) for sid, meta in sorted(global_idx.items()) if meta.get("subset") == "dev" and (skel_dir / f"{sid}.npy").is_file()]
    print(f"Found train={len(train_items)} dev={len(dev_items)}", flush=True)

    # 1. Generate realistic noisy D5 glosses on Train (MC-Dropout + keypoint perturbation)
    enable_mc_dropout_only(wrapper)
    train_rows = []
    t0 = time.perf_counter()
    for idx_i, (sid, meta) in enumerate(train_items):
        arr = np.load(skel_dir / f"{sid}.npy")
        x = torch.from_numpy(np.ascontiguousarray(arr[:, :, :3].transpose(2, 0, 1))).unsqueeze(0).unsqueeze(-1).float()
        x = perturb_joints(x, rng).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = wrapper(x)[0].float().cpu().numpy()
        pred_gloss = decode_calibrated_greedy(logits, id2gloss)
        ref_gloss = str(meta.get("gloss_text", "")).strip()
        ref_sent = str(meta.get("sentence_text", "")).replace(" ", "").strip()
        train_rows.append({
            "sample_id": sid,
            "reference_gloss": ref_gloss,
            "recognized_gloss": pred_gloss,
            "reference_sentence": ref_sent,
        })
        if (idx_i + 1) % 2000 == 0 or idx_i == len(train_items) - 1:
            elapsed = time.perf_counter() - t0
            print(f"  Train {idx_i+1}/{len(train_items)} ({elapsed:.1f}s)", flush=True)

    train_wer = calculate_wer(
        [r["reference_gloss"].split() for r in train_rows],
        [r["recognized_gloss"].split() for r in train_rows],
    )
    print(f"Perturbed Train D5 WER: {train_wer:.2f}% (target ~20-35%)", flush=True)

    # 2. Generate clean eval-mode D5 glosses on Dev-1077
    wrapper.eval()
    dev_rows = []
    t1 = time.perf_counter()
    for idx_i, (sid, meta) in enumerate(dev_items):
        arr = np.load(skel_dir / f"{sid}.npy")
        x = torch.from_numpy(np.ascontiguousarray(arr[:, :, :3].transpose(2, 0, 1))).unsqueeze(0).unsqueeze(-1).float().to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = wrapper(x)[0].float().cpu().numpy()
        pred_gloss = decode_calibrated_greedy(logits, id2gloss)
        ref_gloss = str(meta.get("gloss_text", "")).strip()
        ref_sent = str(meta.get("sentence_text", "")).replace(" ", "").strip()
        dev_rows.append({
            "sample_id": sid,
            "reference_gloss": ref_gloss,
            "recognized_gloss": pred_gloss,
            "reference_sentence": ref_sent,
        })
    dev_wer = calculate_wer(
        [r["reference_gloss"].split() for r in dev_rows],
        [r["recognized_gloss"].split() for r in dev_rows],
    )
    print(f"Eval Dev-1077 D5 greedy WER: {dev_wer:.2f}% ({time.perf_counter()-t1:.1f}s)", flush=True)

    (OUT_DIR / "train_d5_pairs.json").write_text(json.dumps(train_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "dev_d5_pairs.json").write_text(json.dumps(dev_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "summary.json").write_text(
        json.dumps(
            {
                "train_samples": len(train_rows),
                "dev_samples": len(dev_rows),
                "train_perturbed_wer": float(train_wer),
                "dev_eval_greedy_wer": float(dev_wer),
                "seconds": time.perf_counter() - t0,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Saved datasets to", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
