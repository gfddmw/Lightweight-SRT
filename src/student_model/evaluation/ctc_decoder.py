"""Dependency-free CTC prefix beam search with an optional n-gram LM."""

import math
from collections import Counter, defaultdict

import numpy as np
import torch


def _log_add(*values):
    finite = [value for value in values if value != -math.inf]
    if not finite:
        return -math.inf
    maximum = max(finite)
    return maximum + math.log(sum(math.exp(value - maximum) for value in finite))


class NGramLanguageModel:
    """Additively-smoothed token n-gram model trained from gloss sequences."""

    BOS = -1
    EOS = -2

    def __init__(self, order, alpha, vocabulary, counts, context_counts):
        if order < 1:
            raise ValueError("n-gram order must be at least 1")
        if alpha <= 0:
            raise ValueError("n-gram smoothing alpha must be positive")
        self.order = int(order)
        self.alpha = float(alpha)
        self.vocabulary = frozenset(int(token) for token in vocabulary)
        self.counts = counts
        self.context_counts = context_counts
        self.prediction_vocabulary_size = len(self.vocabulary) + 1  # EOS

    @classmethod
    def from_sequences(cls, sequences, order=2, alpha=0.1):
        sequences = [tuple(int(token) for token in sequence) for sequence in sequences]
        vocabulary = {token for sequence in sequences for token in sequence}
        if not vocabulary:
            raise ValueError("language-model training sequences cannot be empty")
        counts = Counter()
        context_counts = Counter()
        context_size = int(order) - 1
        for sequence in sequences:
            history = [cls.BOS] * context_size + list(sequence)
            targets = list(sequence) + [cls.EOS]
            for index, target in enumerate(targets):
                context = tuple(history[index:index + context_size]) if context_size else ()
                counts[(context, target)] += 1
                context_counts[context] += 1
        return cls(order, alpha, vocabulary, counts, context_counts)

    def _context(self, prefix):
        context_size = self.order - 1
        if context_size == 0:
            return ()
        padded = [self.BOS] * context_size + [int(token) for token in prefix]
        return tuple(padded[-context_size:])

    def log_prob(self, prefix, token):
        token = int(token)
        context = self._context(prefix)
        numerator = self.counts[(context, token)] + self.alpha
        denominator = (
            self.context_counts[context]
            + self.alpha * self.prediction_vocabulary_size
        )
        return math.log(numerator / denominator)

    def end_log_prob(self, prefix):
        context = self._context(prefix)
        numerator = self.counts[(context, self.EOS)] + self.alpha
        denominator = (
            self.context_counts[context]
            + self.alpha * self.prediction_vocabulary_size
        )
        return math.log(numerator / denominator)


def ctc_prefix_beam_decode(
    logits,
    *,
    blank_id,
    beam_width=10,
    token_top_k=50,
    allowed_token_ids=None,
    language_model=None,
    lm_weight=0.0,
    word_bonus=0.0,
):
    """Decode one ``[T, C]`` logit sequence with CTC prefix beam search."""
    nbest = ctc_prefix_beam_nbest_decode(
        logits,
        blank_id=blank_id,
        beam_width=beam_width,
        nbest_size=1,
        token_top_k=token_top_k,
        allowed_token_ids=allowed_token_ids,
        language_model=language_model,
        lm_weight=lm_weight,
        word_bonus=word_bonus,
    )
    return nbest[0]["tokens"]


def ctc_prefix_beam_nbest_decode(
    logits,
    *,
    blank_id,
    beam_width=10,
    nbest_size=4,
    token_top_k=50,
    allowed_token_ids=None,
    language_model=None,
    lm_weight=0.0,
    word_bonus=0.0,
):
    """Return ranked unique CTC hypotheses for one ``[T, C]`` sequence.

    Each returned item has JSON-serializable ``tokens`` and a log-domain
    ``score``. The score includes the optional language-model and word-bonus
    terms, exactly as used for beam pruning and final ranking.
    """
    if beam_width <= 0:
        raise ValueError("beam_width must be positive")
    if nbest_size <= 0:
        raise ValueError("nbest_size must be positive")
    if nbest_size > beam_width:
        raise ValueError("nbest_size cannot exceed beam_width")
    if token_top_k is not None and token_top_k <= 0:
        raise ValueError("token_top_k must be positive when provided")
    if lm_weight < 0:
        raise ValueError("lm_weight must be non-negative")

    tensor = torch.as_tensor(logits, dtype=torch.float32)
    if tensor.ndim != 2:
        raise ValueError("logits must have shape [T, C]")
    if not 0 <= int(blank_id) < tensor.size(1):
        raise ValueError("blank_id is outside the logit vocabulary")
    log_probs = torch.log_softmax(tensor, dim=-1).cpu().numpy()

    if allowed_token_ids is None:
        allowed = np.arange(tensor.size(1), dtype=np.int64)
    else:
        allowed_set = {int(token) for token in allowed_token_ids}
        allowed_set.add(int(blank_id))
        allowed = np.asarray(sorted(allowed_set), dtype=np.int64)
        if allowed.size == 0 or allowed.min() < 0 or allowed.max() >= tensor.size(1):
            raise ValueError("allowed_token_ids contains an invalid class id")

    beams = {(): (0.0, -math.inf)}
    for frame in log_probs:
        if token_top_k is None or token_top_k >= allowed.size:
            token_ids = allowed
        else:
            allowed_scores = frame[allowed]
            selected = np.argpartition(allowed_scores, -token_top_k)[-token_top_k:]
            token_ids = allowed[selected]
            if blank_id not in token_ids:
                token_ids = np.append(token_ids, blank_id)

        next_beams = defaultdict(lambda: [-math.inf, -math.inf])
        for prefix, (prob_blank, prob_non_blank) in beams.items():
            for token_value in token_ids:
                token = int(token_value)
                acoustic = float(frame[token])
                if token == blank_id:
                    next_beams[prefix][0] = _log_add(
                        next_beams[prefix][0],
                        prob_blank + acoustic,
                        prob_non_blank + acoustic,
                    )
                    continue

                end_token = prefix[-1] if prefix else None
                extended = prefix + (token,)
                lm_score = 0.0
                if language_model is not None and lm_weight > 0:
                    lm_score = lm_weight * language_model.log_prob(prefix, token)
                extension_score = acoustic + lm_score + float(word_bonus)

                if token == end_token:
                    next_beams[prefix][1] = _log_add(
                        next_beams[prefix][1],
                        prob_non_blank + acoustic,
                    )
                    next_beams[extended][1] = _log_add(
                        next_beams[extended][1],
                        prob_blank + extension_score,
                    )
                else:
                    next_beams[extended][1] = _log_add(
                        next_beams[extended][1],
                        prob_blank + extension_score,
                        prob_non_blank + extension_score,
                    )

        ranked = sorted(
            next_beams.items(),
            key=lambda item: _log_add(item[1][0], item[1][1]),
            reverse=True,
        )[:beam_width]
        beams = {prefix: (scores[0], scores[1]) for prefix, scores in ranked}

    def final_score(item):
        prefix, scores = item
        score = _log_add(scores[0], scores[1])
        if language_model is not None and lm_weight > 0:
            score += lm_weight * language_model.end_log_prob(prefix)
        return score

    ranked_final = sorted(beams.items(), key=final_score, reverse=True)
    return [
        {"tokens": list(prefix), "score": float(final_score((prefix, scores)))}
        for prefix, scores in ranked_final[:nbest_size]
    ]
