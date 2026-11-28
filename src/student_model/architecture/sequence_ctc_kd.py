"""Training-only distillation of exact CTC transcript probabilities."""

from collections.abc import Mapping
from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F


class NBestCTCKDLoss(nn.Module):
    """Cross entropy against a teacher posterior over feasible transcripts.

    ``candidate_rows`` contains one dictionary per student sample, with unique
    ``hypotheses`` (lists of non-blank token IDs) and ``teacher_log_probs``
    (detached, exact teacher CTC sequence log probabilities). Teacher probabilities
    are renormalized over hypotheses feasible on each student's valid timeline.
    An empty transcript is a legitimate CTC target, consisting entirely of blank
    paths. A row with no feasible hypotheses raises an error.

    The result is the sum of posterior-weighted, unreduced student CTC NLLs,
    divided by the batch's total ground-truth token count. It is not normalized
    by candidate lengths, candidate count, student frames, or batch size.
    All probability operations run in FP32 outside autocast. This module owns
    no parameters or buffers and is not part of the deployment model.
    """

    def __init__(self, blank=2004, num_classes=2005):
        super().__init__()
        if (not isinstance(num_classes, Integral) or isinstance(num_classes, bool)
                or num_classes <= 1):
            raise ValueError("num_classes must be an integer exceeding one")
        if (not isinstance(blank, Integral) or isinstance(blank, bool)
                or not 0 <= blank < num_classes):
            raise ValueError("blank must be an integer within num_classes")
        self.blank = int(blank)
        self.num_classes = int(num_classes)
        self.last_diagnostics = {}

    @staticmethod
    def _lengths(value, batch, name):
        if not isinstance(value, torch.Tensor) or value.shape != (batch,):
            raise ValueError(f"{name} must be a [B] tensor")
        if value.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} must contain integer lengths")
        return value.detach().cpu().long()

    @staticmethod
    def _scores(value):
        """Detach before conversion, including lists of scalar tensor scores."""
        if isinstance(value, torch.Tensor):
            scores = value.detach().to(device='cpu', dtype=torch.float64)
        elif isinstance(value, (list, tuple)):
            values = []
            for item in value:
                if isinstance(item, torch.Tensor):
                    item = item.detach().to(device='cpu', dtype=torch.float64)
                    if item.ndim != 0:
                        raise ValueError("teacher_log_probs must contain scalar log probabilities")
                    values.append(item)
                else:
                    try:
                        values.append(torch.tensor(item, dtype=torch.float64))
                    except (TypeError, ValueError, RuntimeError) as exc:
                        raise ValueError("teacher_log_probs must contain numeric log probabilities") from exc
            try:
                scores = torch.stack(values) if values else torch.empty(0, dtype=torch.float64)
            except RuntimeError as exc:
                raise ValueError("teacher_log_probs must contain scalar log probabilities") from exc
        else:
            raise ValueError("teacher_log_probs must be a list or one-dimensional tensor")
        if scores.ndim != 1:
            raise ValueError("teacher_log_probs must be one-dimensional")
        if not torch.isfinite(scores).all():
            raise ValueError("teacher_log_probs must be finite")
        if (scores > 1e-6).any():
            raise ValueError("teacher_log_probs must be log probabilities <= zero")
        return scores

    def forward(self, student_logits, student_lengths, candidate_rows, gloss_lengths):
        self.last_diagnostics = {}
        if not isinstance(student_logits, torch.Tensor) or student_logits.ndim != 3:
            raise ValueError("student_logits must have shape [B,T,C]")
        batch, time, classes = student_logits.shape
        if batch == 0 or time == 0:
            raise ValueError("student_logits must have non-empty batch and time")
        if classes != self.num_classes:
            raise ValueError("student_logits class dimension must match num_classes")
        if not student_logits.is_floating_point():
            raise ValueError("student_logits must have floating-point dtype")
        if not torch.isfinite(student_logits).all():
            raise ValueError("student_logits must be finite")
        lengths = self._lengths(student_lengths, batch, 'student_lengths')
        gt_lengths = self._lengths(gloss_lengths, batch, 'gloss_lengths')
        if ((lengths <= 0) | (lengths > time)).any():
            raise ValueError("student_lengths must be positive and <= student time")
        if (gt_lengths < 0).any():
            raise ValueError("gloss_lengths must be non-negative")
        gt_tokens = int(gt_lengths.sum())
        if gt_tokens <= 0:
            raise ValueError("total ground-truth token count must be positive")
        if not isinstance(candidate_rows, list) or len(candidate_rows) != batch:
            raise ValueError("candidate_rows must be a Python list with one row per batch sample")

        accepted = []
        filtered_count = 0
        entropy_sum = 0.0
        for sample, row in enumerate(candidate_rows):
            if not isinstance(row, Mapping) or 'hypotheses' not in row or 'teacher_log_probs' not in row:
                raise ValueError("candidate_rows require hypotheses and teacher_log_probs")
            hypotheses = row['hypotheses']
            if not isinstance(hypotheses, list) or not hypotheses:
                raise ValueError(f"sample {sample} must contain at least one candidate")
            scores = self._scores(row['teacher_log_probs'])
            if scores.numel() != len(hypotheses):
                raise ValueError("hypotheses and teacher_log_probs must have the same length")
            seen = set()
            valid_hypotheses, indices = [], []
            for candidate, hypothesis in enumerate(hypotheses):
                if not isinstance(hypothesis, list):
                    raise ValueError("hypotheses must be lists of integer token IDs")
                if any(not isinstance(token, Integral) or isinstance(token, bool) for token in hypothesis):
                    raise ValueError("hypotheses must contain integer token IDs")
                if any(token < 0 or token >= self.num_classes or token == self.blank for token in hypothesis):
                    raise ValueError("hypotheses must contain valid non-blank token IDs")
                key = tuple(int(token) for token in hypothesis)
                if key in seen:
                    raise ValueError("duplicate hypotheses are not allowed")
                seen.add(key)
                minimum_frames = len(key) + sum(a == b for a, b in zip(key, key[1:]))
                if minimum_frames > int(lengths[sample]):
                    filtered_count += 1
                    continue
                valid_hypotheses.append(key)
                indices.append(candidate)
            if not valid_hypotheses:
                raise ValueError(f"sample {sample} has no feasible CTC candidates for student length {int(lengths[sample])}")
            # Float64 normalization avoids overflow/underflow of finite cached
            # scores before subtraction of the maximum. q never has a graph.
            q = scores[indices].softmax(dim=0)
            entropy_sum += float(torch.special.entr(q).sum())
            accepted.append((valid_hypotheses, q))

        # CUDA's native CTC backward has no deterministic implementation. Fail
        # before constructing its graph when strict determinism was requested,
        # without silently transferring a training workload to the CPU.
        if (student_logits.device.type == 'cuda' and student_logits.requires_grad
                and torch.is_grad_enabled() and torch.are_deterministic_algorithms_enabled()
                and not torch.is_deterministic_algorithms_warn_only_enabled()):
            raise RuntimeError("CUDA CTC backward is nondeterministic; disable strict deterministic "
                               "algorithms for sequence KD or explicitly run this loss on CPU")

        with torch.autocast(device_type=student_logits.device.type, enabled=False):
            log_probs = student_logits.float().log_softmax(dim=-1)
            if not torch.isfinite(log_probs).all():
                raise ValueError("student log probabilities must remain finite in FP32")
            weighted_losses = []
            for sample, (hypotheses, q) in enumerate(accepted):
                count = len(hypotheses)
                valid_time = int(lengths[sample])
                # Expand after slicing so no padded frame enters the CTC graph.
                sample_probs = log_probs[sample, :valid_time].unsqueeze(1).expand(-1, count, -1)
                targets = torch.tensor([token for hypothesis in hypotheses for token in hypothesis],
                                       dtype=torch.long, device=student_logits.device)
                target_lengths = torch.tensor([len(h) for h in hypotheses], dtype=torch.long)
                input_lengths = torch.full((count,), valid_time, dtype=torch.long)
                nll = F.ctc_loss(sample_probs, targets, input_lengths, target_lengths,
                                 blank=self.blank, reduction='none', zero_infinity=False)
                if not torch.isfinite(nll).all():
                    raise ValueError(f"non-finite student CTC loss for sample {sample}")
                weighted_losses.append((q.to(device=nll.device, dtype=torch.float32) * nll).sum())
            loss = torch.stack(weighted_losses).sum() / gt_tokens

        accepted_count = sum(len(hypotheses) for hypotheses, _ in accepted)
        self.last_diagnostics = {
            'total_samples': batch,
            'total_candidates': accepted_count + filtered_count,
            'accepted_candidates': accepted_count,
            'filtered_candidates': filtered_count,
            'gt_tokens': gt_tokens,
            'candidate_entropy': entropy_sum / batch,
            'candidate_entropy_sum': entropy_sum,
        }
        return loss
