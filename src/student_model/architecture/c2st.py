"""Cross-modal contextualized sequence transduction for CSLR.

This is the full sequence-transduction path used by C2ST rather than an
autoregressive CE side head:

* a causal gloss-prefix language model,
* cross-modal contextualization for every ``(visual time, emitted count)``
  state,
* exact conditional transduction dynamic programming,
* sequence-level calibration over beam alternatives,
* chunk/video consistency, and
* prefix-conditioned beam inference.

The visual backbone remains supplied by the surrounding lightweight CSLT
model.  The language encoder is deliberately compact and can load a separately
pretrained gloss-LM checkpoint.
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def _validate_lengths(lengths, batch_size, max_length, name, allow_zero=False):
    if lengths.ndim != 1 or lengths.numel() != batch_size:
        raise ValueError(f"{name} must contain one value per batch item")
    lengths = lengths.to(dtype=torch.long)
    lower_bound = 0 if allow_zero else 1
    if torch.any(lengths < lower_bound):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {qualifier}")
    if torch.any(lengths > max_length):
        raise ValueError(f"{name} exceeds the padded sequence length")
    return lengths


def _safe_logsumexp(terms, reference):
    if not terms:
        return reference.new_tensor(float("-inf"))
    stacked = torch.stack(terms)
    maximum = stacked.max()
    reachable = torch.isfinite(maximum)
    safe_maximum = torch.where(
        reachable,
        maximum,
        torch.zeros_like(maximum),
    )
    exponential_sum = torch.exp(stacked - safe_maximum).sum()
    safe_value = safe_maximum + torch.log(
        exponential_sum.clamp_min(torch.finfo(stacked.dtype).tiny)
    )
    return torch.where(
        reachable,
        safe_value,
        torch.full_like(safe_value, float("-inf")),
    )


def _vector_logsumexp(stacked, dim):
    """Stable vector reduction that preserves unreachable ``-inf`` states."""
    maximum = stacked.max(dim=dim).values
    reachable = torch.isfinite(maximum)
    safe_maximum = torch.where(
        reachable,
        maximum,
        torch.zeros_like(maximum),
    )
    exponential_sum = torch.exp(
        stacked - safe_maximum.unsqueeze(dim)
    ).sum(dim=dim)
    safe_value = safe_maximum + torch.log(
        exponential_sum.clamp_min(torch.finfo(stacked.dtype).tiny)
    )
    return torch.where(
        reachable,
        safe_value,
        torch.full_like(safe_value, float("-inf")),
    )


def conditional_transduction_log_likelihood(
    lattice_log_probs,
    targets,
    blank_id,
):
    """Sum all monotonic blank/next-target alignments in log space.

    ``lattice_log_probs[t, u]`` is conditioned on the first ``u`` emitted
    ground-truth glosses.  A transition either emits blank and keeps ``u`` or
    emits ``targets[u]`` and advances it.  This is the two-dimensional C2ST
    conditional gloss decoder recurrence.
    """
    if lattice_log_probs.ndim != 3:
        raise ValueError("lattice_log_probs must have shape [T, U+1, C]")
    if targets.ndim != 1:
        raise ValueError("targets must have shape [U]")
    time_steps, prefix_states, num_classes = lattice_log_probs.shape
    target_length = targets.numel()
    if time_steps <= 0:
        raise ValueError("the lattice must contain at least one time step")
    if prefix_states < target_length + 1:
        raise ValueError("the lattice is missing target-prefix states")
    if not 0 <= int(blank_id) < num_classes:
        raise ValueError("blank_id is outside the lattice classes")
    if target_length > time_steps:
        return lattice_log_probs.new_tensor(float("-inf"))
    if target_length and (
        torch.any(targets < 0)
        or torch.any(targets >= num_classes)
        or torch.any(targets == int(blank_id))
    ):
        raise ValueError("targets must contain valid non-blank class ids")

    negative_inf = lattice_log_probs.new_tensor(float("-inf"))
    previous = torch.cat(
        [
            lattice_log_probs.new_zeros(1),
            negative_inf.expand(target_length),
        ]
    )
    target_emission_ids = targets.to(
        device=lattice_log_probs.device,
        dtype=torch.long,
    )
    for time_index in range(time_steps):
        blank_scores = (
            previous
            + lattice_log_probs[
                time_index,
                : target_length + 1,
                int(blank_id),
            ]
        )
        if target_length:
            target_scores = lattice_log_probs[
                time_index,
                torch.arange(
                    target_length,
                    device=lattice_log_probs.device,
                ),
                target_emission_ids,
            ]
            emit_scores = torch.cat(
                [
                    negative_inf.expand(1),
                    previous[:-1] + target_scores,
                ]
            )
        else:
            emit_scores = negative_inf.expand(1)
        previous = _vector_logsumexp(
            torch.stack([blank_scores, emit_scores], dim=0),
            dim=0,
        )
    return previous[target_length]


def _edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for left_index, left_token in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_token in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1]
                    + (left_token != right_token),
                )
            )
        previous = current
    return previous[-1]


def _sequence_edit_risk(
    ground_truth_log_likelihood,
    beam_states,
    target,
):
    """Expected normalized edit distance over GT and decoded alternatives."""
    target_tuple = tuple(int(value) for value in target.tolist())
    scores = [ground_truth_log_likelihood]
    costs = [0.0]
    normalization = max(len(target_tuple), 1)
    for prefix, log_probability in beam_states.items():
        if prefix == target_tuple:
            continue
        scores.append(log_probability)
        costs.append(
            _edit_distance(prefix, target_tuple) / normalization
        )
    if len(scores) == 1:
        return ground_truth_log_likelihood.new_zeros(())
    score_tensor = torch.stack(scores)
    cost_tensor = score_tensor.new_tensor(costs)
    posterior = F.softmax(score_tensor, dim=0)
    return (posterior * cost_tensor).sum()


def _merge_candidate(candidate_scores, prefix, score):
    if prefix in candidate_scores:
        candidate_scores[prefix] = torch.logaddexp(
            candidate_scores[prefix],
            score,
        )
    else:
        candidate_scores[prefix] = score


def _beam_states(
    step_log_probs,
    *,
    num_steps,
    blank_id,
    beam_width,
    token_top_k,
    allowed_token_ids,
    max_output_length,
    batched_step_log_probs=None,
):
    if int(num_steps) <= 0:
        return {(): torch.tensor(0.0)}
    if int(beam_width) <= 0 or int(token_top_k) <= 0:
        raise ValueError("beam_width and token_top_k must be positive")
    allowed_token_ids = tuple(
        int(token_id)
        for token_id in allowed_token_ids
        if int(token_id) != int(blank_id)
    )
    if not allowed_token_ids:
        raise ValueError("allowed_token_ids must contain a non-blank class")

    states = None
    allowed = None
    for time_index in range(int(num_steps)):
        prefixes = [()] if states is None else list(states)
        if batched_step_log_probs is None:
            log_probs_batch = torch.stack(
                [
                    step_log_probs(time_index, prefix)
                    for prefix in prefixes
                ],
                dim=0,
            )
        else:
            log_probs_batch = batched_step_log_probs(
                time_index,
                prefixes,
            )
        if (
            log_probs_batch.ndim != 2
            or log_probs_batch.size(0) != len(prefixes)
        ):
            raise ValueError(
                "batched step probabilities must have shape [beam, classes]"
            )
        if states is None:
            states = {(): log_probs_batch.new_zeros(())}
        candidates = {}
        if allowed is None:
            allowed = torch.as_tensor(
                allowed_token_ids,
                dtype=torch.long,
                device=log_probs_batch.device,
            )
        if not 0 <= int(blank_id) < log_probs_batch.size(1):
            raise ValueError("blank_id is outside step probabilities")
        allowed_scores = log_probs_batch.index_select(1, allowed)
        top_count = min(int(token_top_k), allowed_scores.size(1))
        top_positions_batch = torch.topk(
            allowed_scores,
            k=top_count,
            dim=1,
        ).indices.tolist()
        for row_index, prefix in enumerate(prefixes):
            prefix_score = states[prefix]
            log_probs = log_probs_batch[row_index]
            _merge_candidate(
                candidates,
                prefix,
                prefix_score + log_probs[int(blank_id)],
            )
            if len(prefix) >= int(max_output_length):
                continue
            for position in top_positions_batch[row_index]:
                token_id = allowed_token_ids[position]
                _merge_candidate(
                    candidates,
                    prefix + (token_id,),
                    prefix_score + log_probs[token_id],
                )
        candidate_items = list(candidates.items())
        candidate_scores = torch.stack(
            [score for _, score in candidate_items]
        )
        selected_count = min(int(beam_width), len(candidate_items))
        selected_indices = torch.topk(
            candidate_scores.detach(),
            k=selected_count,
            sorted=True,
        ).indices.tolist()
        states = {
            candidate_items[index][0]: candidate_items[index][1]
            for index in selected_indices
        }
    return states


def conditional_prefix_beam_search(
    step_log_probs,
    *,
    num_steps,
    blank_id,
    beam_width=5,
    token_top_k=5,
    allowed_token_ids=None,
    max_output_length=64,
):
    """Decode a prefix-conditioned transducer with monotonic beam search."""
    if allowed_token_ids is None:
        probe = step_log_probs(0, ())
        allowed_token_ids = tuple(
            token_id
            for token_id in range(probe.numel())
            if token_id != int(blank_id)
        )
    states = _beam_states(
        step_log_probs,
        num_steps=num_steps,
        blank_id=blank_id,
        beam_width=beam_width,
        token_top_k=token_top_k,
        allowed_token_ids=allowed_token_ids,
        max_output_length=max_output_length,
    )
    best_prefix = max(
        states.items(),
        key=lambda item: float(item[1].detach().cpu()),
    )[0]
    return list(best_prefix)


class CausalGlossLanguageModel(nn.Module):
    """Causal GRU language encoder returning every gloss-prefix context."""

    def __init__(
        self,
        num_classes,
        d_model,
        num_layers=2,
        dropout=0.1,
    ):
        super().__init__()
        if int(num_classes) <= 1 or int(d_model) <= 0 or int(num_layers) <= 0:
            raise ValueError("language-model dimensions must be positive")
        self.num_classes = int(num_classes)
        self.d_model = int(d_model)
        self.bos_id = self.num_classes
        self.pad_id = self.num_classes + 1
        self.token_embedding = nn.Embedding(
            self.num_classes + 2,
            self.d_model,
            padding_idx=self.pad_id,
        )
        self.encoder = nn.GRU(
            input_size=self.d_model,
            hidden_size=self.d_model,
            num_layers=int(num_layers),
            dropout=float(dropout) if int(num_layers) > 1 else 0.0,
            batch_first=True,
        )
        self.output_norm = nn.LayerNorm(self.d_model)

    def forward(self, targets, target_lengths):
        if targets.ndim != 2:
            raise ValueError("targets must have shape [B, G]")
        lengths = _validate_lengths(
            target_lengths,
            targets.size(0),
            targets.size(1),
            "target_lengths",
            allow_zero=True,
        ).to(targets.device)
        valid_mask = (
            torch.arange(targets.size(1), device=targets.device).unsqueeze(0)
            < lengths.unsqueeze(1)
        )
        if bool(
            (
                ((targets < 0) | (targets >= self.num_classes))
                & valid_mask
            )
            .any()
            .item()
        ):
            raise ValueError("valid targets are outside the gloss vocabulary")
        input_ids = torch.full(
            (targets.size(0), targets.size(1) + 1),
            self.pad_id,
            dtype=torch.long,
            device=targets.device,
        )
        input_ids[:, 0] = self.bos_id
        if targets.size(1):
            sanitized_targets = targets.clamp(0, self.num_classes - 1)
            input_ids[:, 1:] = torch.where(
                valid_mask,
                sanitized_targets,
                torch.full_like(sanitized_targets, self.pad_id),
            )
        embedded = self.token_embedding(input_ids)
        packed = pack_padded_sequence(
            embedded,
            (lengths + 1).detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.encoder(packed)
        output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=input_ids.size(1),
        )
        return self.output_norm(output)

    def encode_prefix(self, prefix, device):
        prefix_tensor = torch.as_tensor(
            prefix,
            dtype=torch.long,
            device=device,
        ).reshape(1, -1)
        lengths = torch.tensor(
            [prefix_tensor.size(1)],
            dtype=torch.long,
            device=device,
        )
        return self(prefix_tensor, lengths)[0, prefix_tensor.size(1)]


class CrossModalContextualizer(nn.Module):
    """Gated visual/language interaction shared by lattice and beam paths."""

    def __init__(self, d_model):
        super().__init__()
        self.visual_gate = nn.Linear(d_model, d_model)
        self.language_gate = nn.Linear(d_model, d_model, bias=False)
        self.candidate = nn.Linear(d_model * 2, d_model)
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, visual_context, language_context):
        if visual_context.ndim != 3 or language_context.ndim != 3:
            raise ValueError("visual and language contexts must be rank three")
        visual = visual_context.unsqueeze(2)
        language = language_context.unsqueeze(1)
        gate = torch.sigmoid(
            self.visual_gate(visual) + self.language_gate(language)
        )
        expanded_visual = visual.expand(
            -1,
            -1,
            language_context.size(1),
            -1,
        )
        expanded_language = language.expand(
            -1,
            visual_context.size(1),
            -1,
            -1,
        )
        candidate = torch.tanh(
            self.candidate(
                torch.cat([expanded_visual, expanded_language], dim=-1)
            )
        )
        return self.output_norm(expanded_visual + gate * candidate)

    def step(self, visual_context, language_context):
        gate = torch.sigmoid(
            self.visual_gate(visual_context)
            + self.language_gate(language_context)
        )
        candidate = torch.tanh(
            self.candidate(
                torch.cat([visual_context, language_context], dim=-1)
            )
        )
        return self.output_norm(visual_context + gate * candidate)


class C2STContextualTransducer(nn.Module):
    """Chunk/video contextual sequence transducer with calibrated CST loss."""

    def __init__(
        self,
        *,
        local_visual_dim,
        global_visual_dim,
        num_classes,
        blank_id,
        d_model=256,
        language_num_layers=2,
        dropout=0.1,
        consistency_weight=1.0,
        sequence_calibration_weight=1.0,
        calibration_beam_width=4,
        calibration_token_top_k=4,
        max_target_length=64,
        gloss_token_min_id=0,
        language_model_checkpoint=None,
        freeze_language_model=False,
    ):
        super().__init__()
        for name, value in {
            "local_visual_dim": local_visual_dim,
            "global_visual_dim": global_visual_dim,
            "num_classes": num_classes,
            "d_model": d_model,
            "language_num_layers": language_num_layers,
            "max_target_length": max_target_length,
        }.items():
            if int(value) <= 0:
                raise ValueError(f"{name} must be positive")
        if int(d_model) % 2:
            raise ValueError("d_model must be even for bidirectional context")
        if not 0 <= int(blank_id) < int(num_classes):
            raise ValueError("blank_id is outside num_classes")
        if not 0 <= float(dropout) < 1:
            raise ValueError("dropout must be in [0, 1)")
        if float(consistency_weight) < 0:
            raise ValueError("consistency_weight must be non-negative")
        if not 0 <= float(sequence_calibration_weight) <= 1:
            raise ValueError(
                "sequence_calibration_weight must be in [0, 1]"
            )
        if int(calibration_beam_width) < 0:
            raise ValueError("calibration_beam_width must be non-negative")
        if int(calibration_token_top_k) <= 0:
            raise ValueError("calibration_token_top_k must be positive")
        if not 0 <= int(gloss_token_min_id) < int(num_classes):
            raise ValueError("gloss_token_min_id is outside num_classes")

        self.num_classes = int(num_classes)
        self.blank_id = int(blank_id)
        self.d_model = int(d_model)
        self.consistency_weight = float(consistency_weight)
        self.sequence_calibration_weight = float(
            sequence_calibration_weight
        )
        self.calibration_beam_width = int(calibration_beam_width)
        self.calibration_token_top_k = int(calibration_token_top_k)
        self.max_target_length = int(max_target_length)
        self.gloss_token_min_id = int(gloss_token_min_id)
        self.allowed_token_ids = tuple(
            token_id
            for token_id in range(
                self.gloss_token_min_id,
                self.num_classes,
            )
            if token_id != self.blank_id
        )

        self.language_model = CausalGlossLanguageModel(
            num_classes=self.num_classes,
            d_model=self.d_model,
            num_layers=int(language_num_layers),
            dropout=float(dropout),
        )
        self.language_adapter = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.local_projection = nn.Linear(
            int(local_visual_dim),
            self.d_model,
        )
        self.local_temporal = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=3,
            padding=1,
            groups=self.d_model,
        )
        self.global_projection = nn.Linear(
            int(global_visual_dim),
            self.d_model,
        )
        self.global_encoder = nn.GRU(
            input_size=self.d_model,
            hidden_size=self.d_model // 2,
            batch_first=True,
            bidirectional=True,
        )
        self.chunk_contextualizer = CrossModalContextualizer(self.d_model)
        self.video_contextualizer = CrossModalContextualizer(self.d_model)
        self.classifier = nn.Linear(self.d_model, self.num_classes)
        self.dropout = nn.Dropout(float(dropout))
        self.last_diagnostics = {}

        if language_model_checkpoint is not None:
            self.load_language_model(language_model_checkpoint)
        if freeze_language_model:
            for parameter in self.language_model.parameters():
                parameter.requires_grad = False

    def load_language_model(self, checkpoint_path):
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"gloss language-model checkpoint not found: {checkpoint_path}"
            )
        try:
            state = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )
        except TypeError:
            state = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state, dict):
            for key in (
                "language_model_state_dict",
                "model_state_dict",
                "state_dict",
            ):
                if key in state:
                    state = state[key]
                    break
        self.language_model.load_state_dict(state, strict=True)

    def _encode_visual(
        self,
        local_features,
        global_features,
        visual_lengths,
    ):
        if local_features.ndim != 3 or global_features.ndim != 3:
            raise ValueError("visual features must have shape [B, T, C]")
        if local_features.shape[:2] != global_features.shape[:2]:
            raise ValueError("local/global visual timelines must match")
        lengths = _validate_lengths(
            visual_lengths,
            local_features.size(0),
            local_features.size(1),
            "visual_lengths",
        ).to(local_features.device)
        local = self.local_projection(local_features)
        local = local + self.local_temporal(
            local.transpose(1, 2)
        ).transpose(1, 2)
        local = self.dropout(local)

        projected_global = self.global_projection(global_features)
        packed = pack_padded_sequence(
            projected_global,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_global, _ = self.global_encoder(packed)
        global_context, _ = pad_packed_sequence(
            packed_global,
            batch_first=True,
            total_length=global_features.size(1),
        )
        return local, self.dropout(global_context), lengths

    def _teacher_forced_lattices(
        self,
        local_context,
        global_context,
        targets,
        target_lengths,
    ):
        language_context = self.language_adapter(
            self.language_model(targets, target_lengths)
        )
        chunk_states = self.chunk_contextualizer(
            local_context,
            language_context,
        )
        video_states = self.video_contextualizer(
            global_context,
            language_context,
        )
        return (
            self.classifier(self.dropout(chunk_states)),
            self.classifier(self.dropout(video_states)),
        )

    def _prefix_language_context(self, prefix, device):
        encoded = self.language_model.encode_prefix(prefix, device=device)
        return self.language_adapter(encoded)

    def _prefix_language_context_batch(self, prefixes, device):
        prefixes = [tuple(prefix) for prefix in prefixes]
        if not prefixes:
            raise ValueError("prefix batch cannot be empty")
        lengths = torch.tensor(
            [len(prefix) for prefix in prefixes],
            dtype=torch.long,
            device=device,
        )
        max_length = max(len(prefix) for prefix in prefixes)
        targets = torch.zeros(
            len(prefixes),
            max_length,
            dtype=torch.long,
            device=device,
        )
        for row_index, prefix in enumerate(prefixes):
            if prefix:
                targets[row_index, : len(prefix)] = torch.as_tensor(
                    prefix,
                    dtype=torch.long,
                    device=device,
                )
        encoded = self.language_model(targets, lengths)
        final_context = encoded[
            torch.arange(len(prefixes), device=device),
            lengths,
        ]
        return self.language_adapter(final_context)

    def _branch_step_log_probs(
        self,
        visual_context,
        time_index,
        prefix,
        contextualizer,
    ):
        language_context = self._prefix_language_context(
            prefix,
            visual_context.device,
        )
        state = contextualizer.step(
            visual_context[time_index],
            language_context,
        )
        return F.log_softmax(self.classifier(state), dim=-1)

    def _branch_step_log_probs_batch(
        self,
        visual_context,
        time_index,
        prefixes,
        contextualizer,
        prefix_context_cache,
    ):
        missing_prefixes = []
        for prefix in prefixes:
            prefix = tuple(prefix)
            if prefix not in prefix_context_cache:
                missing_prefixes.append(prefix)
        if missing_prefixes:
            encoded_missing = self._prefix_language_context_batch(
                missing_prefixes,
                visual_context.device,
            )
            for prefix, context in zip(
                missing_prefixes,
                encoded_missing.unbind(0),
            ):
                prefix_context_cache[prefix] = context
        language_contexts = [
            prefix_context_cache[tuple(prefix)]
            for prefix in prefixes
        ]
        language_context = torch.stack(language_contexts, dim=0)
        visual_step = visual_context[time_index].unsqueeze(0).expand(
            len(prefixes),
            -1,
        )
        state = contextualizer.step(visual_step, language_context)
        return F.log_softmax(self.classifier(state), dim=-1)

    def _calibrated_branch_loss(
        self,
        *,
        ground_truth_log_likelihood,
        visual_context,
        target,
        contextualizer,
        prefix_context_cache,
    ):
        zero = ground_truth_log_likelihood.new_zeros(())
        ground_truth_nll = -ground_truth_log_likelihood
        if (
            self.calibration_beam_width == 0
            or self.sequence_calibration_weight == 0
        ):
            return ground_truth_nll, zero

        def step_log_probs(time_index, prefix):
            return self._branch_step_log_probs_batch(
                visual_context,
                time_index,
                [prefix],
                contextualizer,
                prefix_context_cache,
            )[0]

        def batched_step_log_probs(time_index, prefixes):
            return self._branch_step_log_probs_batch(
                visual_context,
                time_index,
                prefixes,
                contextualizer,
                prefix_context_cache,
            )

        beam_states = _beam_states(
            step_log_probs,
            num_steps=visual_context.size(0),
            blank_id=self.blank_id,
            beam_width=self.calibration_beam_width,
            token_top_k=self.calibration_token_top_k,
            allowed_token_ids=self.allowed_token_ids,
            max_output_length=self.max_target_length,
            batched_step_log_probs=batched_step_log_probs,
        )
        calibration_risk = _sequence_edit_risk(
            ground_truth_log_likelihood,
            beam_states,
            target,
        )
        calibrated_loss = (
            ground_truth_nll
            + self.sequence_calibration_weight * calibration_risk
        )
        return calibrated_loss, calibration_risk

    @staticmethod
    def _symmetric_consistency(chunk_log_probs, video_log_probs):
        chunk_probs = chunk_log_probs.exp()
        video_probs = video_log_probs.exp()
        chunk_to_video = (
            chunk_probs * (chunk_log_probs - video_log_probs)
        ).sum(dim=-1)
        video_to_chunk = (
            video_probs * (video_log_probs - chunk_log_probs)
        ).sum(dim=-1)
        return 0.5 * (chunk_to_video + video_to_chunk).mean()

    def forward(
        self,
        *,
        local_features,
        global_features,
        visual_lengths,
        targets,
        target_lengths,
    ):
        if targets.ndim != 2:
            raise ValueError("targets must have shape [B, G]")
        if targets.size(1) > self.max_target_length:
            raise ValueError("target sequence exceeds max_target_length")
        if targets.size(0) != local_features.size(0):
            raise ValueError("visual and target batch sizes must match")
        target_lengths = _validate_lengths(
            target_lengths,
            targets.size(0),
            targets.size(1),
            "target_lengths",
            allow_zero=True,
        ).to(targets.device)
        local_context, global_context, visual_lengths = self._encode_visual(
            local_features,
            global_features,
            visual_lengths,
        )
        chunk_logits, video_logits = self._teacher_forced_lattices(
            local_context,
            global_context,
            targets,
            target_lengths,
        )

        chunk_losses = []
        video_losses = []
        consistency_losses = []
        chunk_calibration_risks = []
        video_calibration_risks = []
        for sample_index in range(targets.size(0)):
            visual_length = int(visual_lengths[sample_index].item())
            target_length = int(target_lengths[sample_index].item())
            target = targets[
                sample_index,
                :target_length,
            ].to(dtype=torch.long)
            chunk_log_probs = F.log_softmax(
                chunk_logits[
                    sample_index,
                    :visual_length,
                    : target_length + 1,
                ].float(),
                dim=-1,
            )
            video_log_probs = F.log_softmax(
                video_logits[
                    sample_index,
                    :visual_length,
                    : target_length + 1,
                ].float(),
                dim=-1,
            )
            chunk_ground_truth = conditional_transduction_log_likelihood(
                chunk_log_probs,
                target,
                self.blank_id,
            )
            video_ground_truth = conditional_transduction_log_likelihood(
                video_log_probs,
                target,
                self.blank_id,
            )
            if not torch.isfinite(chunk_ground_truth) or not torch.isfinite(
                video_ground_truth
            ):
                raise ValueError(
                    "target length exceeds the valid conditional-transducer "
                    "alignment capacity"
                )
            prefix_context_cache = {}
            chunk_loss, chunk_risk = (
                self._calibrated_branch_loss(
                    ground_truth_log_likelihood=chunk_ground_truth,
                    visual_context=local_context[
                        sample_index,
                        :visual_length,
                    ],
                    target=target,
                    contextualizer=self.chunk_contextualizer,
                    prefix_context_cache=prefix_context_cache,
                )
            )
            video_loss, video_risk = (
                self._calibrated_branch_loss(
                    ground_truth_log_likelihood=video_ground_truth,
                    visual_context=global_context[
                        sample_index,
                        :visual_length,
                    ],
                    target=target,
                    contextualizer=self.video_contextualizer,
                    prefix_context_cache=prefix_context_cache,
                )
            )
            chunk_losses.append(chunk_loss)
            video_losses.append(video_loss)
            consistency_losses.append(
                self._symmetric_consistency(
                    chunk_log_probs,
                    video_log_probs,
                )
            )
            chunk_calibration_risks.append(chunk_risk)
            video_calibration_risks.append(video_risk)

        chunk_cst = torch.stack(chunk_losses).mean()
        video_cst = torch.stack(video_losses).mean()
        consistency_kl = torch.stack(consistency_losses).mean()
        total = (
            chunk_cst
            + video_cst
            + self.consistency_weight * consistency_kl
        )
        result = {
            "loss": total,
            "chunk_cst": chunk_cst,
            "video_cst": video_cst,
            "consistency_kl": consistency_kl,
            "chunk_calibration_risk": torch.stack(
                chunk_calibration_risks
            ).mean(),
            "video_calibration_risk": torch.stack(
                video_calibration_risks
            ).mean(),
        }
        self.last_diagnostics = {
            key: value.detach()
            for key, value in result.items()
            if key != "loss"
        }
        return result

    @torch.no_grad()
    def decode(
        self,
        *,
        local_features,
        global_features,
        visual_lengths,
        beam_width=5,
        token_top_k=5,
        max_output_length=None,
    ):
        """Run conditional chunk/video beam decoding for a batch."""
        local_context, global_context, visual_lengths = self._encode_visual(
            local_features,
            global_features,
            visual_lengths,
        )
        max_output_length = (
            self.max_target_length
            if max_output_length is None
            else int(max_output_length)
        )
        decoded = []
        for sample_index in range(local_context.size(0)):
            visual_length = int(visual_lengths[sample_index].item())
            local_sample = local_context[sample_index, :visual_length]
            global_sample = global_context[sample_index, :visual_length]

            def step_log_probs(time_index, prefix):
                language = self._prefix_language_context(
                    prefix,
                    local_sample.device,
                )
                chunk_state = self.chunk_contextualizer.step(
                    local_sample[time_index],
                    language,
                )
                video_state = self.video_contextualizer.step(
                    global_sample[time_index],
                    language,
                )
                combined_logits = 0.5 * (
                    self.classifier(chunk_state)
                    + self.classifier(video_state)
                )
                return F.log_softmax(combined_logits, dim=-1)

            decoded.append(
                conditional_prefix_beam_search(
                    step_log_probs,
                    num_steps=visual_length,
                    blank_id=self.blank_id,
                    beam_width=beam_width,
                    token_top_k=token_top_k,
                    allowed_token_ids=self.allowed_token_ids,
                    max_output_length=max_output_length,
                )
            )
        return decoded
