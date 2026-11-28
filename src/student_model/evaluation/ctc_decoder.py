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


class KneserNeyLanguageModel:
    """Interpolated Kneser-Ney backoff n-gram LM trained strictly on gloss sequences.

    Uses interpolated absolute discounting across orders ``2..N`` backed off to
    Kneser-Ney bigram continuation probabilities at order ``1`` and a uniform
    floor over ``vocabulary U {EOS}`` so unseen valid gloss tokens remain
    strictly normalized (sum_w P(w | context) == 1).
    """

    BOS = -1
    EOS = -2

    def __init__(
        self,
        order,
        discount,
        vocabulary,
        ngram_counts,
        context_counts,
        continuation_counts,
        unigram_counts,
    ):
        if int(order) < 1:
            raise ValueError("n-gram order must be at least 1")
        if not (0.0 < float(discount) < 1.0) or not math.isfinite(float(discount)):
            raise ValueError("Kneser-Ney discount must be finite and in (0, 1)")
        self.order = int(order)
        self.discount = float(discount)
        self.vocabulary = frozenset(int(token) for token in vocabulary)
        if not self.vocabulary:
            raise ValueError("vocabulary cannot be empty")
        if self.BOS in self.vocabulary or self.EOS in self.vocabulary:
            raise ValueError("vocabulary cannot contain BOS/EOS sentinels")

        self.prediction_vocabulary_size = len(self.vocabulary) + 1  # + EOS
        self._uniform_prob = 1.0 / self.prediction_vocabulary_size
        self.ngram_counts = ngram_counts
        self.context_counts = context_counts
        self.continuation_counts = continuation_counts
        self.unigram_counts = unigram_counts

        # Precompute order-1 distribution stats (continuation counts if order >= 2, else unigram)
        base_counts = unigram_counts if self.order == 1 else continuation_counts
        self._base_counts = base_counts
        self._base_total = sum(base_counts.values())
        self._base_unique = sum(1 for v in base_counts.values() if v > 0)
        if self._base_total <= 0:
            raise ValueError("base unigram/continuation total must be positive")
        self._cache = {}
        self._end_cache = {}

    @classmethod
    def from_sequences(cls, sequences, order=3, discount=0.75, vocab_tokens=None):
        order = int(order)
        if order < 1:
            raise ValueError("n-gram order must be at least 1")
        sequences = [tuple(int(token) for token in seq) for seq in sequences]
        if not sequences:
            raise ValueError("language-model training sequences cannot be empty")
        vocabulary = {token for seq in sequences for token in seq}
        if vocab_tokens is not None:
            vocabulary.update(int(token) for token in vocab_tokens)
        if not vocabulary:
            raise ValueError("language-model vocabulary cannot be empty")

        # ngram_counts[k][(context_tuple, token)] for k in 1..order
        ngram_counts = {k: Counter() for k in range(1, order + 1)}
        context_counts = {k: defaultdict(lambda: [0, 0]) for k in range(2, order + 1)}
        # context_counts[k][ctx] = [total_count, unique_continuations]
        unique_left_contexts = defaultdict(set)
        unigram_counts = Counter()

        for seq in sequences:
            targets = list(seq) + [cls.EOS]
            for target in targets:
                unigram_counts[target] += 1
            if order >= 2:
                prev = cls.BOS
                for target in targets:
                    unique_left_contexts[target].add(prev)
                    prev = target
            for k in range(2, order + 1):
                ctx_len = k - 1
                padded = [cls.BOS] * ctx_len + list(seq)
                for idx, target in enumerate(targets):
                    ctx = tuple(padded[idx:idx + ctx_len])
                    pair = (ctx, target)
                    prev_count = ngram_counts[k][pair]
                    ngram_counts[k][pair] = prev_count + 1
                    entry = context_counts[k][ctx]
                    entry[0] += 1
                    if prev_count == 0:
                        entry[1] += 1

        continuation_counts = {
            token: len(left_set) for token, left_set in unique_left_contexts.items()
        }
        frozen_ctx = {
            k: {ctx: (vals[0], vals[1]) for ctx, vals in ctx_map.items()}
            for k, ctx_map in context_counts.items()
        }
        return cls(
            order=order,
            discount=discount,
            vocabulary=vocabulary,
            ngram_counts=ngram_counts,
            context_counts=frozen_ctx,
            continuation_counts=continuation_counts,
            unigram_counts=dict(unigram_counts),
        )

    def _context(self, prefix):
        ctx_len = self.order - 1
        if ctx_len <= 0:
            return ()
        n = len(prefix)
        if n >= ctx_len:
            return tuple(int(t) for t in prefix[-ctx_len:])
        return (self.BOS,) * (ctx_len - n) + tuple(int(t) for t in prefix)

    def _prob_order1(self, token):
        c = self._base_counts.get(token, 0)
        d = self.discount
        discounted = (c - d) if c > d else 0.0
        backoff_weight = (d * self._base_unique) / self._base_total
        p0 = self._uniform_prob if (token == self.EOS or token in self.vocabulary) else 0.0
        return (discounted / self._base_total) + backoff_weight * p0

    def _prob_recursive(self, k, context, token):
        if k <= 1:
            return self._prob_order1(token)
        ctx_stats = self.context_counts[k].get(context)
        if ctx_stats is None:
            return self._prob_recursive(k - 1, context[1:], token)
        total_count, unique_cont = ctx_stats
        c = self.ngram_counts[k].get((context, token), 0)
        d = self.discount
        discounted = (c - d) if c > d else 0.0
        lower = self._prob_recursive(k - 1, context[1:], token)
        return (discounted + d * unique_cont * lower) / total_count

    def prob(self, prefix, token):
        token = int(token)
        context = self._context(prefix)
        return self._prob_recursive(self.order, context, token)

    def log_prob(self, prefix, token):
        token = int(token)
        context = self._context(prefix)
        key = (context, token)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        p = self._prob_recursive(self.order, context, token)
        val = math.log(max(p, 1e-30))
        if len(self._cache) < 500_000:
            self._cache[key] = val
        return val

    def end_log_prob(self, prefix):
        context = self._context(prefix)
        cached = self._end_cache.get(context)
        if cached is not None:
            return cached
        p = self._prob_recursive(self.order, context, self.EOS)
        val = math.log(max(p, 1e-30))
        if len(self._end_cache) < 200_000:
            self._end_cache[context] = val
        return val

    def to_dict(self):
        return {
            "format": "kneser_ney_gloss_lm_v1",
            "order": self.order,
            "discount": self.discount,
            "vocabulary": sorted(self.vocabulary),
            "unigram_counts": {str(k): int(v) for k, v in self.unigram_counts.items()},
            "continuation_counts": {str(k): int(v) for k, v in self.continuation_counts.items()},
            "ngram_counts": {
                str(k): [
                    [list(ctx), int(tok), int(cnt)]
                    for (ctx, tok), cnt in sorted(cmap.items())
                ]
                for k, cmap in self.ngram_counts.items()
                if k >= 2
            },
        }

    @classmethod
    def from_dict(cls, payload):
        if payload.get("format") != "kneser_ney_gloss_lm_v1":
            raise ValueError(f"Unsupported LM format: {payload.get('format')}")
        order = int(payload["order"])
        discount = float(payload["discount"])
        vocabulary = [int(x) for x in payload["vocabulary"]]
        unigram_counts = {int(k): int(v) for k, v in payload["unigram_counts"].items()}
        continuation_counts = {int(k): int(v) for k, v in payload["continuation_counts"].items()}
        ngram_counts = {1: Counter()}
        context_counts = {}
        for k in range(2, order + 1):
            cmap = Counter()
            ctx_acc = defaultdict(lambda: [0, 0])
            for ctx_list, tok, cnt in payload["ngram_counts"].get(str(k), []):
                ctx = tuple(int(x) for x in ctx_list)
                tok = int(tok)
                cnt = int(cnt)
                cmap[(ctx, tok)] = cnt
                ctx_acc[ctx][0] += cnt
                ctx_acc[ctx][1] += 1
            ngram_counts[k] = cmap
            context_counts[k] = {ctx: (v[0], v[1]) for ctx, v in ctx_acc.items()}
        return cls(
            order=order,
            discount=discount,
            vocabulary=vocabulary,
            ngram_counts=ngram_counts,
            context_counts=context_counts,
            continuation_counts=continuation_counts,
            unigram_counts=unigram_counts,
        )


def build_train_gloss_lm(
    global_index,
    *,
    order=3,
    smoothing="kneser_ney",
    discount=0.75,
    alpha=0.1,
    vocab_tokens=None,
):
    """Build a gloss n-gram LM strictly from ``subset == 'train'`` entries."""
    if not isinstance(global_index, dict) or not global_index:
        raise ValueError("global_index must be a non-empty dictionary")
    train_sequences = []
    skipped_non_train = 0
    for sample_id in sorted(global_index.keys()):
        meta = global_index[sample_id]
        subset = meta.get("subset")
        if subset == "train":
            seq = meta.get("gloss_ids")
            if seq:
                train_sequences.append(seq)
        else:
            skipped_non_train += 1
    if not train_sequences:
        raise ValueError("No non-empty train gloss sequences found in global_index")
    if smoothing == "kneser_ney":
        return KneserNeyLanguageModel.from_sequences(
            train_sequences,
            order=order,
            discount=discount,
            vocab_tokens=vocab_tokens,
        )
    if smoothing == "additive":
        return NGramLanguageModel.from_sequences(
            train_sequences,
            order=order,
            alpha=alpha,
        )
    raise ValueError(f"Unsupported LM smoothing: {smoothing}")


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
