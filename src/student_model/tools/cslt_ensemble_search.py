"""Offline search utilities for cached CSLT CTC log-probabilities."""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

import torch

from src.common.ensemble_weight_search import generate_simplex_grid
from src.student_model.evaluation import cslt_metrics
from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_decode


def normalize_weights(weights: Sequence[float]) -> torch.Tensor:
    """Return finite non-negative weights normalized to sum to one."""
    tensor = torch.as_tensor(weights, dtype=torch.float32)
    if tensor.ndim != 1 or tensor.numel() == 0:
        raise ValueError("weights must be a non-empty one-dimensional sequence")
    if not torch.isfinite(tensor).all():
        raise ValueError("weights must be finite")
    if (tensor < 0).any():
        raise ValueError("weights must be non-negative")
    total = tensor.sum()
    if float(total) <= 0:
        raise ValueError("at least one weight must be positive")
    return tensor / total


def fuse_log_probabilities(
    member_log_probs: torch.Tensor,
    weights: Sequence[float],
) -> torch.Tensor:
    """Fuse a ``[member, time, class]`` tensor by weighted log-probability."""
    tensor = torch.as_tensor(member_log_probs)
    if tensor.ndim != 3:
        raise ValueError(
            "member_log_probs must have shape [member, time, class]"
        )
    normalized = normalize_weights(weights).to(
        device=tensor.device,
        dtype=torch.float32,
    )
    if tensor.size(0) != normalized.numel():
        raise ValueError("one weight is required per ensemble member")
    return (
        tensor.float()
        * normalized.view(normalized.numel(), 1, 1)
    ).sum(dim=0)


def calibrate_log_probabilities(
    log_probs: torch.Tensor,
    *,
    blank_id: int,
    blank_bias: float = 0.0,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Apply temperature and a blank-class bias, then renormalize."""
    temperature = float(temperature)
    blank_bias = float(blank_bias)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not math.isfinite(blank_bias):
        raise ValueError("blank_bias must be finite")
    scores = torch.as_tensor(log_probs, dtype=torch.float32).clone()
    if scores.ndim != 2:
        raise ValueError("log_probs must have shape [time, class]")
    if not 0 <= int(blank_id) < scores.size(1):
        raise ValueError("blank_id is outside the class dimension")
    scores.div_(temperature)
    scores[:, int(blank_id)].add_(blank_bias)
    return torch.log_softmax(scores, dim=-1)


def greedy_ctc_decode(
    log_probs: torch.Tensor,
    *,
    blank_id: int,
) -> list[int]:
    """Collapse a single cached CTC path into output token IDs."""
    path = torch.as_tensor(log_probs).argmax(dim=-1).tolist()
    decoded = []
    previous = None
    for value in path:
        value = int(value)
        if value != previous and value != int(blank_id):
            decoded.append(value)
        previous = value
    return decoded


def validate_cache_compatibility(
    caches: Iterable[Mapping],
) -> Mapping:
    """Validate that caches share references and tensor geometry."""
    caches = list(caches)
    if not caches:
        raise ValueError("at least one cache is required")
    baseline = caches[0]
    required = {
        "schema_version",
        "blank_id",
        "num_classes",
        "references",
        "log_probs",
    }
    missing = required.difference(baseline)
    if missing:
        raise ValueError(f"cache is missing fields: {sorted(missing)}")
    references = baseline["references"]
    log_probs = baseline["log_probs"]
    if len(references) != len(log_probs):
        raise ValueError("cache references and log_probs lengths differ")

    for index, cache in enumerate(caches):
        if required.difference(cache):
            raise ValueError(f"cache {index} is missing required fields")
        for key in ("schema_version", "blank_id", "num_classes"):
            if cache[key] != baseline[key]:
                raise ValueError(f"cache {index} has incompatible {key}")
        if cache["references"] != references:
            raise ValueError(f"cache {index} references do not match")
        if len(cache["log_probs"]) != len(log_probs):
            raise ValueError(f"cache {index} sample count does not match")
        for sample_index, (candidate, origin) in enumerate(
            zip(cache["log_probs"], log_probs)
        ):
            candidate_shape = tuple(torch.as_tensor(candidate).shape)
            origin_shape = tuple(torch.as_tensor(origin).shape)
            if candidate_shape != origin_shape:
                raise ValueError(
                    f"cache {index} sample {sample_index} shape does not match"
                )
            if (
                len(candidate_shape) != 2
                or candidate_shape[1] != int(baseline["num_classes"])
            ):
                raise ValueError(
                    f"cache {index} sample {sample_index} has invalid shape"
                )
    return baseline


def evaluate_greedy_candidate(
    caches: Sequence[Mapping],
    *,
    weights: Sequence[float],
    id_to_gloss: Mapping[int, str],
    blank_bias: float = 0.0,
    temperature: float = 1.0,
) -> dict:
    """Evaluate one cached ensemble candidate with greedy CTC decoding."""
    baseline = validate_cache_compatibility(caches)
    normalized = normalize_weights(weights)
    if normalized.numel() != len(caches):
        raise ValueError("one weight is required per cache")

    hypotheses = []
    for sample_index in range(len(baseline["references"])):
        members = torch.stack(
            [
                torch.as_tensor(cache["log_probs"][sample_index])
                for cache in caches
            ],
            dim=0,
        )
        fused = fuse_log_probabilities(members, normalized)
        calibrated = calibrate_log_probabilities(
            fused,
            blank_id=int(baseline["blank_id"]),
            blank_bias=blank_bias,
            temperature=temperature,
        )
        hypotheses.append(
            greedy_ctc_decode(
                calibrated,
                blank_id=int(baseline["blank_id"]),
            )
        )

    references = baseline["references"]
    reference_words = [
        [id_to_gloss.get(int(token), "<UNK>") for token in sequence]
        for sequence in references
    ]
    hypothesis_words = [
        [id_to_gloss.get(int(token), "<UNK>") for token in sequence]
        for sequence in hypotheses
    ]
    return {
        "wer": cslt_metrics.calculate_wer(references, hypotheses),
        "bleu_4": cslt_metrics.calculate_corpus_bleu(
            reference_words,
            hypothesis_words,
        ),
        "rouge_l": cslt_metrics.calculate_corpus_rouge_l(
            reference_words,
            hypothesis_words,
        ),
        "num_sentences": len(references),
    }


def generate_simplex_weight_candidates(
    *,
    member_count: int,
    step: float,
) -> list[tuple[float, ...]]:
    """Generate deterministic normalized weight candidates."""
    return generate_simplex_grid(
        step=step,
        dimensions=int(member_count),
    )


def select_best_record(records: Sequence[Mapping]) -> Mapping:
    """Select minimum WER, breaking ties by higher BLEU-4 and ROUGE-L."""
    if not records:
        raise ValueError("at least one result record is required")
    return min(
        records,
        key=lambda record: (
            float(record["wer"]),
            -float(record.get("bleu_4", 0.0)),
            -float(record.get("rouge_l", 0.0)),
        ),
    )


def evaluate_beam_candidate(
    caches: Sequence[Mapping],
    *,
    weights: Sequence[float],
    id_to_gloss: Mapping[int, str],
    blank_bias: float = 0.0,
    temperature: float = 1.0,
    beam_width: int = 10,
    token_top_k: int = 25,
    allowed_token_ids=None,
    language_model=None,
    lm_weight: float = 0.0,
    word_bonus: float = 0.0,
) -> dict:
    """Evaluate one cached ensemble with CTC prefix beam search."""
    baseline = validate_cache_compatibility(caches)
    normalized = normalize_weights(weights)
    if normalized.numel() != len(caches):
        raise ValueError("one weight is required per cache")

    hypotheses = []
    for sample_index in range(len(baseline["references"])):
        members = torch.stack(
            [
                torch.as_tensor(cache["log_probs"][sample_index])
                for cache in caches
            ],
            dim=0,
        )
        fused = fuse_log_probabilities(members, normalized)
        calibrated = calibrate_log_probabilities(
            fused,
            blank_id=int(baseline["blank_id"]),
            blank_bias=blank_bias,
            temperature=temperature,
        )
        hypotheses.append(
            ctc_prefix_beam_decode(
                calibrated,
                blank_id=int(baseline["blank_id"]),
                beam_width=beam_width,
                token_top_k=token_top_k,
                allowed_token_ids=allowed_token_ids,
                language_model=language_model,
                lm_weight=lm_weight,
                word_bonus=word_bonus,
            )
        )

    references = baseline["references"]
    reference_words = [
        [id_to_gloss.get(int(token), "<UNK>") for token in sequence]
        for sequence in references
    ]
    hypothesis_words = [
        [id_to_gloss.get(int(token), "<UNK>") for token in sequence]
        for sequence in hypotheses
    ]
    return {
        "wer": cslt_metrics.calculate_wer(references, hypotheses),
        "bleu_4": cslt_metrics.calculate_corpus_bleu(
            reference_words,
            hypothesis_words,
        ),
        "rouge_l": cslt_metrics.calculate_corpus_rouge_l(
            reference_words,
            hypothesis_words,
        ),
        "num_sentences": len(references),
    }
