"""Local CPU Chinese sentence similarity for Dev checkpoint selection.

BGE cosine is a continuous similarity signal, not semantic accuracy or a
probability. Its scores can be high for negation and participant-role errors;
combine it with the critical-fact guard. There is deliberately no pass threshold.
Score every sample, representing rejected outputs as empty strings, before taking
the mean. This preserves the full-sample denominator and penalizes abstentions.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List, Optional


MODEL_ID = "BAAI/bge-small-zh-v1.5"
MODEL_REVISION = "7999e1d3359715c523056ef9478215996d62a620"
MODEL_FILES = (
    "config.json", "tokenizer_config.json", "special_tokens_map.json",
    "vocab.txt", "model.safetensors", "README.md",
)


def quality_selection_score(
    text_bleu4: float,
    critical_exact_rate: Optional[float],
    semantic_cosine_mean: float,
) -> float:
    """Explicit selection heuristic, NOT an estimated semantic-accuracy metric.

    BLEU4 is on a 0--100 scale; critical exact rate is on a 0--1 scale.
    Cosine is the raw full-sample mean with rejected hypotheses scored as zero.
    A missing critical rate contributes zero, rather than dropping its weight.
    """
    return (
        0.35 * text_bleu4
        + 0.35 * 100.0 * (critical_exact_rate or 0.0)
        + 0.30 * 100.0 * semantic_cosine_mean
    )


class ChineseSentenceSimilarity:
    """Pinned BGE CLS/L2 encoder; local files only, FP32, CPU, two threads.

    Model loading is lazy, so empty outputs need no model dependencies. Sentence
    embeddings are cached for the scorer's lifetime to reuse repeated Dev refs.
    No query instruction is prepended for symmetric sentence similarity.
    """

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir).resolve()
        self._tokenizer = None
        self._model = None
        self._embeddings = {}
        self._hashes_verified = False

    def _manifest(self):
        manifest = json.loads(
            (self.model_dir / "sha256_manifest.json").read_text(encoding="utf-8")
        )
        if manifest.get("model_id") != MODEL_ID or manifest.get("revision") != MODEL_REVISION:
            raise ValueError("Local model manifest does not identify the pinned BGE revision")
        if set(manifest.get("files", {})) != set(MODEL_FILES):
            raise ValueError("Local model manifest must contain exactly the six pinned artifacts")
        return manifest

    @property
    def metadata(self):
        manifest = self._manifest()
        return {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "artifact_sha256": {name: item["sha256"] for name, item in manifest["files"].items()},
            "artifact_hashes_verified": self._hashes_verified,
            "pooling": "CLS",
            "normalization": "L2",
            "device": "cpu",
            "dtype": "float32",
            "torch_threads": 2,
            "max_length": 512,
            "query_instruction": None,
            "scope": "continuous Chinese sentence cosine similarity; not accuracy or probability",
            "blank_pair_score": 0.0,
            "aggregation": "mean over all samples; rejected hypotheses must be empty strings",
            "selection_heuristic": "0.35*BLEU4 + 0.35*100*(critical_exact_rate or 0) + 0.30*100*cosine_mean",
            "limitations": "negation and participant-role errors can score high; combine with critical-fact guard",
        }

    def _load(self):
        if self._model is not None:
            return
        manifest = self._manifest()
        for name, record in manifest["files"].items():
            path = self.model_dir / name
            digest = hashlib.sha256()
            with path.open("rb") as artifact:
                for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
                    digest.update(chunk)
            if path.stat().st_size != record["bytes"] or digest.hexdigest() != record["sha256"]:
                raise ValueError(f"Local model artifact hash mismatch: {name}")
        self._hashes_verified = True

        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(2)
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir), local_files_only=True, trust_remote_code=False,
            use_fast=False,
        )
        self._model = AutoModel.from_pretrained(
            str(self.model_dir), local_files_only=True, trust_remote_code=False,
            # Transformers 4.26 selects the sole model.safetensors artifact
            # automatically; later releases additionally expose use_safetensors.
            torch_dtype=torch.float32,
        ).to(device="cpu", dtype=torch.float32).eval()

    def _encode_missing(self, sentences, batch_size):
        self._load()
        import torch
        import torch.nn.functional as functional

        missing = list(dict.fromkeys(text for text in sentences if text not in self._embeddings))
        with torch.inference_mode():
            for start in range(0, len(missing), batch_size):
                texts = missing[start:start + batch_size]
                tokens = self._tokenizer(
                    texts, padding=True, truncation=True, max_length=512,
                    return_tensors="pt",
                )
                cls = self._model(**tokens).last_hidden_state[:, 0, :]
                embeddings = functional.normalize(cls, p=2, dim=1)
                for text, embedding in zip(texts, embeddings):
                    self._embeddings[text] = embedding.clone()

    def score_pairs(
        self, references: List[str], hypotheses: List[str], batch_size: int = 32,
    ) -> List[float]:
        """Return one raw cosine per pair; any blank side always scores zero."""
        if len(references) != len(hypotheses):
            raise ValueError("references and hypotheses must have the same length")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        pairs = [(reference.strip(), hypothesis.strip()) for reference, hypothesis in zip(references, hypotheses)]
        active = [text for reference, hypothesis in pairs if reference and hypothesis for text in (reference, hypothesis)]
        if not active:
            return [0.0] * len(pairs)
        self._encode_missing(active, batch_size)
        return [
            max(-1.0, min(1.0, float(self._embeddings[reference].dot(self._embeddings[hypothesis]))))
            if reference and hypothesis else 0.0
            for reference, hypothesis in pairs
        ]
