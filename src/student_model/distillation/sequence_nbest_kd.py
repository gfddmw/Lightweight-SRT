"""Confidence-filtered N-best sequence-level knowledge distillation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.teacher_cache import edit_distance


NBEST_CACHE_SCHEMA_VERSION = 1


def normalized_edit_similarity(reference: Sequence[int], hypothesis: Sequence[int]) -> float:
    """Return edit similarity in ``[0, 1]`` with symmetric length normalization."""
    denominator = max(len(reference), len(hypothesis), 1)
    similarity = 1.0 - edit_distance(reference, hypothesis) / denominator
    return float(max(0.0, min(1.0, similarity)))


def _rejected_record(reason: str, **diagnostics: Any) -> dict[str, Any]:
    return {
        "accepted": False,
        "reason": str(reason),
        "hypotheses": [],
        "sample_weight": 0.0,
        **diagnostics,
    }


def build_confidence_filtered_record(
    nbest: Sequence[Mapping[str, Any]],
    *,
    target_student_ids: Sequence[int],
    teacher_to_student_map: Sequence[int] | torch.Tensor,
    teacher_length: int,
    posterior_temperature: float = 1.0,
    min_top1_posterior: float = 0.5,
    min_score_margin: float = 0.0,
    min_target_similarity: float = 0.75,
    min_hypothesis_posterior: float = 0.05,
    student_blank_id: int = 2004,
) -> dict[str, Any]:
    """Map and filter one teacher N-best list into a compact training record.

    The N-best posterior is conditional on the returned beam candidates. The
    score-margin gate is normalized by the teacher output length so thresholds
    transfer across clips of different duration.
    """
    if posterior_temperature <= 0:
        raise ValueError("posterior_temperature must be positive")
    if teacher_length <= 0:
        raise ValueError("teacher_length must be positive")
    for name, value in (
        ("min_top1_posterior", min_top1_posterior),
        ("min_target_similarity", min_target_similarity),
        ("min_hypothesis_posterior", min_hypothesis_posterior),
    ):
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    if min_score_margin < 0:
        raise ValueError("min_score_margin must be non-negative")
    if not nbest:
        return _rejected_record("empty_nbest")

    class_map = torch.as_tensor(teacher_to_student_map, dtype=torch.long).cpu()
    if class_map.ndim != 1 or class_map.numel() == 0:
        raise ValueError("teacher_to_student_map must be a non-empty 1D sequence")

    mapped: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()
    for item in nbest:
        teacher_tokens = [int(token) for token in item["tokens"]]
        score = float(item["score"])
        if not math.isfinite(score):
            raise ValueError("N-best scores must be finite")
        if any(token < 0 or token >= class_map.numel() for token in teacher_tokens):
            raise ValueError("N-best hypothesis contains an unmapped teacher token")
        student_tokens = tuple(int(class_map[token]) for token in teacher_tokens)
        if not student_tokens or student_blank_id in student_tokens:
            continue
        if student_tokens in seen:
            continue
        seen.add(student_tokens)
        mapped.append({"tokens": list(student_tokens), "score": score})

    if not mapped:
        return _rejected_record("empty_mapped_nbest")
    mapped.sort(key=lambda item: item["score"], reverse=True)
    score_tensor = torch.tensor(
        [item["score"] for item in mapped], dtype=torch.float64
    )
    posterior = torch.softmax(score_tensor / posterior_temperature, dim=0)
    top1_posterior = float(posterior[0])
    normalized_margin = (
        float((score_tensor[0] - score_tensor[1]).item()) / teacher_length
        if len(mapped) > 1
        else 1.0e9
    )
    target_similarity = normalized_edit_similarity(
        [int(token) for token in target_student_ids], mapped[0]["tokens"]
    )
    diagnostics = {
        "top1_posterior": top1_posterior,
        "normalized_margin": normalized_margin,
        "target_similarity": target_similarity,
        "candidate_count": len(mapped),
    }
    if top1_posterior < min_top1_posterior:
        return _rejected_record("top1_posterior", **diagnostics)
    if normalized_margin < min_score_margin:
        return _rejected_record("score_margin", **diagnostics)
    if target_similarity < min_target_similarity:
        return _rejected_record("target_similarity", **diagnostics)

    keep = posterior >= float(min_hypothesis_posterior)
    if not bool(keep.any()):
        return _rejected_record("hypothesis_posterior", **diagnostics)
    retained_posterior = posterior[keep]
    retained_posterior = retained_posterior / retained_posterior.sum()
    retained = []
    retained_indices = torch.nonzero(keep, as_tuple=False).flatten().tolist()
    for output_probability, index in zip(retained_posterior.tolist(), retained_indices):
        retained.append(
            {
                "tokens": mapped[index]["tokens"],
                "score": mapped[index]["score"],
                "probability": float(output_probability),
            }
        )

    sample_weight = top1_posterior * target_similarity
    if sample_weight <= 0:
        return _rejected_record("zero_sample_weight", **diagnostics)
    return {
        "accepted": True,
        "reason": "accepted",
        "hypotheses": retained,
        "sample_weight": float(sample_weight),
        **diagnostics,
    }


def _merge_weighted_hypotheses(
    teachers: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    merged: dict[tuple[int, ...], float] = {}
    total_teacher_weight = sum(float(item["weight"]) for item in teachers)
    if total_teacher_weight <= 0:
        return []
    for teacher in teachers:
        teacher_weight = float(teacher["weight"]) / total_teacher_weight
        hypotheses = teacher.get("hypotheses", [])
        hypothesis_total = sum(float(item["probability"]) for item in hypotheses)
        if hypothesis_total <= 0:
            continue
        for hypothesis in hypotheses:
            tokens = tuple(int(token) for token in hypothesis["tokens"])
            probability = float(hypothesis["probability"]) / hypothesis_total
            if not tokens or probability <= 0 or not math.isfinite(probability):
                continue
            merged[tokens] = merged.get(tokens, 0.0) + teacher_weight * probability
    total_probability = sum(merged.values())
    if total_probability <= 0:
        return []
    return [
        {
            "tokens": list(tokens),
            "probability": probability / total_probability,
        }
        for tokens, probability in sorted(
            merged.items(), key=lambda item: (-item[1], item[0])
        )
    ]


def combine_teacher_nbest_records(
    records_by_teacher: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compose accepted teacher candidates without averaging frame logits."""
    teachers: list[dict[str, Any]] = []
    for name, record in records_by_teacher.items():
        name = str(name).strip()
        if not name:
            raise ValueError("teacher names must be non-empty")
        if not bool(record.get("accepted", False)) or not record.get("hypotheses"):
            continue
        quality = float(record.get("sample_weight", 0.0))
        similarity = float(record.get("target_similarity", 0.0))
        if (
            quality <= 0
            or not math.isfinite(quality)
            or not 0.0 <= similarity <= 1.0
        ):
            continue
        teachers.append(
            {
                "name": name,
                "weight": quality,
                "sample_weight": quality,
                "target_similarity": similarity,
                "top1_posterior": float(record.get("top1_posterior", 0.0)),
                "hypotheses": [dict(item) for item in record["hypotheses"]],
            }
        )
    if not teachers:
        return _rejected_record("no_accepted_teacher", teachers=[])

    total_quality = sum(item["weight"] for item in teachers)
    for item in teachers:
        item["weight"] /= total_quality
    hypotheses = _merge_weighted_hypotheses(teachers)
    if not hypotheses:
        return _rejected_record("no_valid_teacher_hypothesis", teachers=teachers)
    sample_weight = sum(
        item["weight"] * item["sample_weight"] for item in teachers
    )
    return {
        "accepted": True,
        "reason": "accepted",
        "teachers": teachers,
        "hypotheses": hypotheses,
        "sample_weight": sample_weight,
        "target_similarity": max(item["target_similarity"] for item in teachers),
        "top1_posterior": max(item["top1_posterior"] for item in teachers),
    }


def _minimum_ctc_steps(tokens: Sequence[int]) -> int:
    repeated_neighbours = sum(
        left == right for left, right in zip(tokens, tokens[1:])
    )
    return len(tokens) + repeated_neighbours


class ConfidenceFilteredNBestKDLoss(nn.Module):
    """Expected student CTC NLL under cached teacher sequence hypotheses."""

    def __init__(
        self,
        blank_id: int = 2004,
        min_teacher_advantage: float | None = None,
    ):
        super().__init__()
        self.blank_id = int(blank_id)
        self.min_teacher_advantage = (
            None
            if min_teacher_advantage is None
            else float(min_teacher_advantage)
        )
        if (
            self.min_teacher_advantage is not None
            and self.min_teacher_advantage < 0
        ):
            raise ValueError("min_teacher_advantage must be non-negative")
        self.last_diagnostics: dict[str, int] = {}

    def _greedy_tokens(self, logits: torch.Tensor) -> list[int]:
        collapsed: list[int] = []
        previous = None
        for token in logits.detach().argmax(dim=-1).cpu().tolist():
            token = int(token)
            if token != previous and token != self.blank_id:
                collapsed.append(token)
            previous = token
        return collapsed

    @staticmethod
    def _teacher_entries(record: Mapping[str, Any]) -> list[dict[str, Any]]:
        if isinstance(record.get("teachers"), list):
            return [dict(item) for item in record["teachers"]]
        return [
            {
                "name": "teacher",
                "weight": 1.0,
                "sample_weight": float(record.get("sample_weight", 1.0)),
                "target_similarity": float(record.get("target_similarity", 0.0)),
                "hypotheses": record.get("hypotheses", []),
            }
        ]

    def forward(
        self,
        student_logits: torch.Tensor,
        student_lengths: torch.Tensor,
        records: Sequence[Mapping[str, Any]],
        *,
        target_ids: torch.Tensor | None = None,
        target_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if student_logits.ndim != 3:
            raise ValueError("student_logits must have shape [B, T, C]")
        batch_size, max_steps, num_classes = student_logits.shape
        if not 0 <= self.blank_id < num_classes:
            raise ValueError("blank_id is outside the student vocabulary")
        if len(records) != batch_size or student_lengths.numel() != batch_size:
            raise ValueError("records and student_lengths must match the batch size")
        if self.min_teacher_advantage is not None:
            if target_ids is None or target_lengths is None:
                raise ValueError(
                    "target_ids and target_lengths are required for teacher-advantage gating"
                )
            if target_ids.size(0) != batch_size or target_lengths.numel() != batch_size:
                raise ValueError("target tensors must match the batch size")

        log_probs = F.log_softmax(student_logits.float(), dim=-1)
        weighted_losses: list[torch.Tensor] = []
        sample_weights: list[float] = []
        accepted_samples = 0
        rejected_samples = 0
        valid_hypotheses = 0
        invalid_hypotheses = 0
        eligible_teachers = 0
        advantage_rejected_teachers = 0

        for batch_index, record in enumerate(records):
            if not bool(record.get("accepted", False)):
                rejected_samples += 1
                continue
            input_length = int(student_lengths[batch_index].item())
            if input_length <= 0 or input_length > max_steps:
                raise ValueError("student length is outside the logit time dimension")
            teachers = self._teacher_entries(record)
            if self.min_teacher_advantage is not None:
                target_length = int(target_lengths[batch_index].item())
                target = [
                    int(token)
                    for token in target_ids[batch_index, :target_length].detach().cpu().tolist()
                ]
                student_tokens = self._greedy_tokens(
                    student_logits[batch_index, :input_length]
                )
                student_similarity = normalized_edit_similarity(target, student_tokens)
                eligible = []
                for teacher in teachers:
                    teacher_similarity = float(teacher.get("target_similarity", 0.0))
                    if (
                        teacher_similarity - student_similarity
                        > self.min_teacher_advantage
                    ):
                        eligible.append(teacher)
                        eligible_teachers += 1
                    else:
                        advantage_rejected_teachers += 1
                teachers = eligible
            else:
                eligible_teachers += len(teachers)
            hypotheses = _merge_weighted_hypotheses(teachers)
            if not hypotheses:
                rejected_samples += 1
                continue
            valid_losses: list[torch.Tensor] = []
            valid_probabilities: list[float] = []
            for hypothesis in hypotheses:
                tokens = [int(token) for token in hypothesis["tokens"]]
                probability = float(hypothesis["probability"])
                if (
                    not tokens
                    or probability <= 0
                    or self.blank_id in tokens
                    or min(tokens) < 0
                    or max(tokens) >= num_classes
                    or _minimum_ctc_steps(tokens) > input_length
                ):
                    invalid_hypotheses += 1
                    continue
                target = torch.tensor(tokens, dtype=torch.long, device=student_logits.device)
                nll = F.ctc_loss(
                    log_probs[batch_index, :input_length].unsqueeze(1),
                    target,
                    torch.tensor([input_length], dtype=torch.long),
                    torch.tensor([len(tokens)], dtype=torch.long),
                    blank=self.blank_id,
                    reduction="none",
                    zero_infinity=True,
                )[0]
                valid_losses.append(nll / max(len(tokens), 1))
                valid_probabilities.append(probability)
                valid_hypotheses += 1
            if not valid_losses:
                rejected_samples += 1
                continue
            probability_tensor = student_logits.new_tensor(valid_probabilities)
            probability_tensor = probability_tensor / probability_tensor.sum()
            expected_nll = torch.sum(torch.stack(valid_losses) * probability_tensor)
            total_teacher_weight = sum(float(item["weight"]) for item in teachers)
            sample_weight = (
                sum(
                    float(item["weight"])
                    * float(item.get("sample_weight", 1.0))
                    for item in teachers
                )
                / total_teacher_weight
                if total_teacher_weight > 0
                else 0.0
            )
            if sample_weight <= 0 or not math.isfinite(sample_weight):
                rejected_samples += 1
                continue
            weighted_losses.append(expected_nll * sample_weight)
            sample_weights.append(sample_weight)
            accepted_samples += 1

        self.last_diagnostics = {
            "accepted_samples": accepted_samples,
            "rejected_samples": rejected_samples,
            "valid_hypotheses": valid_hypotheses,
            "invalid_hypotheses": invalid_hypotheses,
            "eligible_teachers": eligible_teachers,
            "advantage_rejected_teachers": advantage_rejected_teachers,
        }
        if not weighted_losses:
            return student_logits.sum() * 0.0
        return torch.stack(weighted_losses).sum() / sum(sample_weights)


def _validate_record(record: Any, sample_id: str) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise RuntimeError(f"Invalid N-best record for {sample_id}: expected object")
    if not isinstance(record.get("accepted"), bool):
        raise RuntimeError(f"Invalid N-best record for {sample_id}: missing accepted flag")
    hypotheses = record.get("hypotheses")
    if not isinstance(hypotheses, list):
        raise RuntimeError(f"Invalid N-best record for {sample_id}: hypotheses must be a list")
    if record["accepted"] and not hypotheses:
        raise RuntimeError(f"Invalid N-best record for {sample_id}: accepted list is empty")
    return record


class SequenceNBestCache:
    """Fail-closed, memoized reader for a completed sequence N-best cache."""

    def __init__(
        self,
        root: str | Path,
        required_sample_ids: Sequence[str],
        *,
        expected_source_manifest_sha256: str | None = None,
        expected_student_vocab_sha256: str | None = None,
        expected_student_blank_id: int | None = None,
    ):
        self.root = Path(root).resolve()
        self.samples_dir = self.root / "samples"
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file() or not self.samples_dir.is_dir():
            raise FileNotFoundError(
                f"N-best cache requires manifest.json and samples/: {self.root}"
            )
        with manifest_path.open("r", encoding="utf-8") as stream:
            self.manifest = json.load(stream)
        if self.manifest.get("schema_version") != NBEST_CACHE_SCHEMA_VERSION:
            raise RuntimeError("Unsupported N-best cache schema version")
        if self.manifest.get("status") != "complete":
            raise RuntimeError("N-best cache is not complete")
        if (
            expected_source_manifest_sha256 is not None
            and self.manifest.get("source_teacher_manifest_sha256")
            != expected_source_manifest_sha256
        ):
            raise RuntimeError("N-best cache source teacher manifest does not match")
        build_config = self.manifest.get("build_config", {})
        if (
            expected_student_vocab_sha256 is not None
            and build_config.get("student_vocab_sha256")
            != expected_student_vocab_sha256
        ):
            raise RuntimeError("N-best cache student vocabulary does not match")
        if (
            expected_student_blank_id is not None
            and build_config.get("student_blank_id")
            != int(expected_student_blank_id)
        ):
            raise RuntimeError("N-best cache student blank id does not match")
        cached_ids = set(self.manifest.get("sample_ids", []))
        missing = [sample_id for sample_id in required_sample_ids if sample_id not in cached_ids]
        if missing:
            raise RuntimeError(
                f"N-best cache is missing {len(missing)} required samples; first={missing[0]}"
            )
        missing_files = [
            sample_id
            for sample_id in required_sample_ids
            if not (self.samples_dir / f"{sample_id}.json").is_file()
        ]
        if missing_files:
            raise RuntimeError(
                f"N-best cache files are missing for {len(missing_files)} samples; "
                f"first={missing_files[0]}"
            )
        self._records: dict[str, dict[str, Any]] = {}

    def get(self, sample_id: str) -> dict[str, Any]:
        sample_id = str(sample_id)
        if sample_id not in self._records:
            if Path(sample_id).name != sample_id:
                raise ValueError(f"Invalid sample id: {sample_id!r}")
            path = self.samples_dir / f"{sample_id}.json"
            if not path.is_file():
                raise FileNotFoundError(f"N-best record not found: {path}")
            with path.open("r", encoding="utf-8") as stream:
                self._records[sample_id] = _validate_record(json.load(stream), sample_id)
        return self._records[sample_id]

    def get_many(self, sample_ids: Sequence[str]) -> list[dict[str, Any]]:
        return [self.get(sample_id) for sample_id in sample_ids]
