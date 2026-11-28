#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compact Train-only Causal Transformer Gloss LM for N-best CTC beam rescoring."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class NeuralGlossLM(nn.Module):
    """Lightweight Pre-LN Causal Transformer LM over CSL-Daily gloss IDs.

    Token IDs ``0..vocab_size-1`` match the student gloss vocabulary; two extra
    internal IDs ``BOS_ID = vocab_size`` and ``EOS_ID = vocab_size + 1`` mark
    sentence boundaries so valid gloss IDs never collide with LM sentinels.
    """

    def __init__(
        self,
        vocab_size: int = 2005,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 768,
        dropout: float = 0.25,
        max_len: int = 128,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.bos_id = self.vocab_size
        self.eos_id = self.vocab_size + 1
        self.pad_id = 0
        self.total_vocab = self.vocab_size + 2
        self.d_model = int(d_model)
        self.max_len = int(max_len)

        self.token_emb = nn.Embedding(self.total_vocab, self.d_model, padding_idx=self.pad_id)
        self.pos_emb = nn.Embedding(self.max_len, self.d_model)
        self.emb_drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(nhead),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=int(num_layers))
        self.final_norm = nn.LayerNorm(self.d_model)
        self.lm_head = nn.Linear(self.d_model, self.total_vocab, bias=False)
        # Weight tying cuts parameters and sharply improves rare-word generalization
        self.lm_head.weight = self.token_emb.weight

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.token_emb.weight[self.pad_id].zero_()
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute next-token logits ``[B, L, total_vocab]`` with strict causal masking."""
        bsz, seq_len = input_ids.shape
        if seq_len > self.max_len:
            input_ids = input_ids[:, : self.max_len]
            seq_len = self.max_len
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.emb_drop(self.token_emb(input_ids) * math.sqrt(self.d_model) + self.pos_emb(pos))
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=input_ids.device)
        pad_mask = input_ids.eq(self.pad_id)
        h = self.blocks(x, mask=causal_mask, src_key_padding_mask=pad_mask)
        return self.lm_head(self.final_norm(h))

    @torch.no_grad()
    def score_sequences(self, sequences: list[list[int]], device: torch.device) -> list[float]:
        """Return exact log P(BOS -> y_1 ... y_m -> EOS) for a batch of gloss sequences."""
        if not sequences:
            return []
        self.eval()
        max_body = max((len(seq) for seq in sequences), default=0)
        seq_len = min(max_body + 1, self.max_len)  # [BOS, y_1, ..., y_m]
        inp = torch.full((len(sequences), seq_len), self.pad_id, dtype=torch.long, device=device)
        tgt = torch.full((len(sequences), seq_len), self.pad_id, dtype=torch.long, device=device)
        lengths = []
        for i, seq in enumerate(sequences):
            clipped = [int(t) for t in seq[: seq_len - 1]]
            inp[i, 0] = self.bos_id
            for j, tok in enumerate(clipped):
                inp[i, j + 1] = tok
                tgt[i, j] = tok
            tgt[i, len(clipped)] = self.eos_id
            lengths.append(len(clipped) + 1)

        logits = self.forward(inp)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        scores = []
        for i, l_len in enumerate(lengths):
            tok_lp = log_probs[i, :l_len].gather(1, tgt[i, :l_len].unsqueeze(1)).squeeze(1)
            scores.append(float(tok_lp.sum().item()))
        return scores


def rescore_nbest_hypotheses(
    nbest_list: list[dict],
    lm_scores: list[float],
    *,
    lm_weight: float = 0.15,
    word_bonus: float = 0.0,
) -> list[int]:
    """Select best hypothesis maximizing ``ctc_score + lm_weight * lm_logp + word_bonus * len``."""
    if len(nbest_list) != len(lm_scores):
        raise ValueError("nbest_list and lm_scores length mismatch")
    best_idx = 0
    best_score = -math.inf
    for idx, (cand, lm_lp) in enumerate(zip(nbest_list, lm_scores)):
        total = float(cand["score"]) + float(lm_weight) * float(lm_lp) + float(word_bonus) * len(cand["tokens"])
        if total > best_score:
            best_score = total
            best_idx = idx
    return list(nbest_list[best_idx]["tokens"])


def levenshtein_distance(seq_a: list[int], seq_b: list[int]) -> int:
    """Exact token-level Levenshtein edit distance between two gloss sequences."""
    la, lb = len(seq_a), len(seq_b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        seq_a, seq_b = seq_b, seq_a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        ai = seq_a[i - 1]
        curr = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def precompute_nbest_edit_distances(nbest_list: list[dict]) -> list[list[int]]:
    """Precompute symmetric pairwise edit distance matrix ``[N, N]`` for one sample's N-best list."""
    n = len(nbest_list)
    mat = [[0] * n for _ in range(n)]
    seqs = [cand["tokens"] for cand in nbest_list]
    for i in range(n):
        si = seqs[i]
        for j in range(i + 1, n):
            d = levenshtein_distance(si, seqs[j])
            mat[i][j] = d
            mat[j][i] = d
    return mat


def rescore_nbest_mbr(
    nbest_list: list[dict],
    lm_scores: list[float],
    edit_dist_matrix: list[list[int]] | None = None,
    *,
    lm_weight: float = 0.15,
    word_bonus: float = 0.0,
    posterior_scale: float = 1.0,
) -> list[int]:
    """Minimum Bayes Risk (MBR) decoding over CTC N-best hypotheses.

    Combines acoustic CTC log-score, Neural Gloss LM log-probability, and length
    bonus into candidate posterior ``P(h_j | x) = softmax(posterior_scale * s_j)``,
    then picks ``argmin_i sum_j P(h_j | x) * edit_distance(h_i, h_j)``.
    When ``posterior_scale <= 0`` (or ``len == 1``), reduces to MAP rescoring.
    """
    n = len(nbest_list)
    if n != len(lm_scores):
        raise ValueError("nbest_list and lm_scores length mismatch")
    if n == 0:
        return []
    if n == 1 or posterior_scale <= 0.0:
        return rescore_nbest_hypotheses(
            nbest_list, lm_scores, lm_weight=lm_weight, word_bonus=word_bonus
        )

    scores = [
        float(cand["score"]) + float(lm_weight) * float(lm_lp) + float(word_bonus) * len(cand["tokens"])
        for cand, lm_lp in zip(nbest_list, lm_scores)
    ]
    scaled = [float(posterior_scale) * s for s in scores]
    max_s = max(scaled)
    exps = [math.exp(max(s - max_s, -700.0)) for s in scaled]
    z = sum(exps)
    probs = [e / z for e in exps]

    dist = edit_dist_matrix if edit_dist_matrix is not None else precompute_nbest_edit_distances(nbest_list)
    best_idx = 0
    best_risk = math.inf
    for i in range(n):
        row = dist[i]
        risk = 0.0
        for j in range(n):
            risk += probs[j] * row[j]
        # Tie-break by higher combined MAP score
        if risk < best_risk - 1e-12 or (abs(risk - best_risk) <= 1e-12 and scores[i] > scores[best_idx]):
            best_risk = risk
            best_idx = i
    return list(nbest_list[best_idx]["tokens"])
