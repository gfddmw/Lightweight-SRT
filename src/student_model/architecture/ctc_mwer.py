"""Training-only minimum word error risk over current student CTC candidates."""

from collections.abc import Mapping
from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F

from src.student_model.evaluation.ctc_decoder import ctc_prefix_beam_nbest_decode


def _integer(value, name, minimum):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _logits_and_lengths(logits, lengths, num_classes=None):
    if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
        raise ValueError('logits must have shape [B,T,C]')
    batch, time, classes = logits.shape
    if batch == 0 or time == 0 or classes <= 1:
        raise ValueError('logits must have non-empty batch and time and at least two classes')
    if num_classes is not None and classes != num_classes:
        raise ValueError('logits class dimension must match num_classes')
    if not logits.is_floating_point():
        raise ValueError('logits must have floating-point dtype')
    if not torch.isfinite(logits).all():
        raise ValueError('logits must be finite')
    lengths = _lengths(lengths, batch, 'lengths')
    if ((lengths <= 0) | (lengths > time)).any():
        raise ValueError('lengths must be positive and <= logit time')
    return lengths


def _lengths(value, batch, name):
    if not isinstance(value, torch.Tensor) or value.shape != (batch,):
        raise ValueError(f'{name} must be a [B] tensor')
    if value.dtype not in (torch.int32, torch.int64):
        raise ValueError(f'{name} must contain integer lengths')
    return value.detach().cpu().long()


def _edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for index, token in enumerate(reference, start=1):
        current = [index]
        for column, candidate in enumerate(hypothesis, start=1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (token != candidate)))
        previous = current
    return previous[-1]


def generate_student_candidates(logits, lengths, *, blank=2004, beam_width=8, token_top_k=12):
    """Beam-decode detached valid raw FP32 logits, without LM or GT injection.

    Decoder beam scores are deliberately discarded: the loss recomputes exact
    full-vocabulary sequence probabilities from the current differentiable logits.
    ``lengths`` must already describe the model's output timeline.
    """
    lengths = _logits_and_lengths(logits, lengths)
    blank = _integer(blank, 'blank', 0)
    if blank >= logits.shape[-1]:
        raise ValueError('blank must be within the logit vocabulary')
    beam_width = _integer(beam_width, 'beam_width', 1)
    if token_top_k is not None:
        token_top_k = _integer(token_top_k, 'token_top_k', 1)
    result = []
    with torch.no_grad(), torch.autocast(device_type=logits.device.type, enabled=False):
        for sample, valid_time in enumerate(lengths.tolist()):
            raw_logits = logits[sample, :valid_time].detach().float()
            if not torch.isfinite(raw_logits).all():
                raise ValueError('candidate logits must remain finite in FP32')
            if not torch.isfinite(raw_logits.log_softmax(dim=-1)).all():
                raise ValueError('candidate log probabilities must remain finite in FP32')
            candidates = ctc_prefix_beam_nbest_decode(
                raw_logits, blank_id=blank, beam_width=beam_width,
                nbest_size=beam_width, token_top_k=token_top_k)
            result.append({'hypotheses': [candidate['tokens'] for candidate in candidates]})
    return result


class CTCMWERLoss(nn.Module):
    """Centered Levenshtein risk under the current student N-best posterior.

    Each row provides unique ``hypotheses`` containing non-blank integer token
    IDs. Impossible CTC targets (including repeats requiring intervening blanks)
    are removed before posterior normalization. Empty hypotheses are valid.
    All remaining hypotheses are scored with exact full-vocabulary CTC, rather
    than their approximate beam scores. The normalized posterior retains its
    gradient; risks and their unweighted, per-sample mean baseline are detached.

    The batch sum is divided only by the total valid TrainGT token count. The
    centered scalar may be negative. ``expected_errors`` is the uncentered batch
    sum for reporting. There are no parameters, buffers or deployment changes.
    """

    def __init__(self, blank=2004, num_classes=2005):
        super().__init__()
        self.num_classes = _integer(num_classes, 'num_classes', 2)
        self.blank = _integer(blank, 'blank', 0)
        if self.blank >= self.num_classes:
            raise ValueError('blank must be within num_classes')
        self.last_diagnostics = {}

    def forward(self, logits, lengths, candidate_rows, gloss_ids, gloss_lengths):
        self.last_diagnostics = {}
        lengths = _logits_and_lengths(logits, lengths, self.num_classes)
        batch = logits.shape[0]
        gt_lengths = _lengths(gloss_lengths, batch, 'gloss_lengths')
        if (not isinstance(gloss_ids, torch.Tensor) or gloss_ids.ndim != 2
                or gloss_ids.shape[0] != batch):
            raise ValueError('gloss_ids must have shape [B,U]')
        if gloss_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError('gloss_ids must contain integer token IDs')
        if ((gt_lengths < 0) | (gt_lengths > gloss_ids.shape[1])).any():
            raise ValueError('gloss_lengths must be non-negative and <= gloss_ids width')
        gt_tokens = int(gt_lengths.sum())
        if gt_tokens <= 0:
            raise ValueError('total ground-truth token count must be positive')
        if not isinstance(candidate_rows, list) or len(candidate_rows) != batch:
            raise ValueError('candidate_rows must be a Python list with one row per batch sample')

        accepted, filtered_count = [], 0
        gt = gloss_ids.detach().cpu()
        for sample, row in enumerate(candidate_rows):
            reference = gt[sample, :int(gt_lengths[sample])].tolist()
            if any(token < 0 or token >= self.num_classes or token == self.blank for token in reference):
                raise ValueError('gloss_ids must contain valid non-blank token IDs')
            if not isinstance(row, Mapping) or 'hypotheses' not in row:
                raise ValueError('candidate_rows require hypotheses')
            hypotheses = row['hypotheses']
            if not isinstance(hypotheses, list) or not hypotheses:
                raise ValueError(f'sample {sample} must contain at least one candidate')
            seen, feasible, risks = set(), [], []
            for hypothesis in hypotheses:
                if not isinstance(hypothesis, list):
                    raise ValueError('hypotheses must be lists of integer token IDs')
                if any(not isinstance(token, Integral) or isinstance(token, bool) for token in hypothesis):
                    raise ValueError('hypotheses must contain integer token IDs')
                if any(token < 0 or token >= self.num_classes or token == self.blank for token in hypothesis):
                    raise ValueError('hypotheses must contain valid non-blank token IDs')
                key = tuple(int(token) for token in hypothesis)
                if key in seen:
                    raise ValueError('duplicate hypotheses are not allowed')
                seen.add(key)
                minimum_frames = len(key) + sum(a == b for a, b in zip(key, key[1:]))
                if minimum_frames > int(lengths[sample]):
                    filtered_count += 1
                    continue
                feasible.append(key)
                risks.append(_edit_distance(reference, key))
            if not feasible:
                raise ValueError(f'sample {sample} has no feasible CTC candidates for length {int(lengths[sample])}')
            accepted.append((feasible, risks))

        if (logits.device.type == 'cuda' and logits.requires_grad and torch.is_grad_enabled()
                and torch.are_deterministic_algorithms_enabled()
                and not torch.is_deterministic_algorithms_warn_only_enabled()):
            raise RuntimeError('CUDA CTC backward is nondeterministic; disable strict deterministic '
                               'algorithms for MWER or explicitly run this loss on CPU')

        expected_errors, entropy_sum, risk_varied_samples = 0.0, 0.0, 0
        with torch.autocast(device_type=logits.device.type, enabled=False):
            log_probs = logits.float().log_softmax(dim=-1)
            if not torch.isfinite(log_probs).all():
                raise ValueError('student log probabilities must remain finite in FP32')
            losses = []
            for sample, (hypotheses, errors) in enumerate(accepted):
                count, valid_time = len(hypotheses), int(lengths[sample])
                sample_probs = log_probs[sample, :valid_time].unsqueeze(1).expand(-1, count, -1)
                targets = torch.tensor([token for h in hypotheses for token in h],
                                       dtype=torch.long, device=logits.device)
                target_lengths = torch.tensor([len(h) for h in hypotheses], dtype=torch.long)
                input_lengths = torch.full((count,), valid_time, dtype=torch.long)
                nll = F.ctc_loss(sample_probs, targets, input_lengths, target_lengths,
                                 blank=self.blank, reduction='none', zero_infinity=False)
                if not torch.isfinite(nll).all():
                    raise ValueError(f'non-finite student CTC loss for sample {sample}')
                q = (-nll).softmax(dim=0)
                risks = torch.tensor(errors, dtype=torch.float32, device=logits.device).detach()
                baseline = risks.mean().detach()
                losses.append((q * (risks - baseline)).sum())
                expected_errors += float((q.detach() * risks).sum())
                entropy_sum += float(torch.special.entr(q.detach()).sum())
                risk_varied_samples += int(max(errors) != min(errors))
            loss = torch.stack(losses).sum() / gt_tokens
            if not torch.isfinite(loss):
                raise ValueError('MWER loss must be finite')

        accepted_count = sum(len(h) for h, _ in accepted)
        self.last_diagnostics = {
            'total_samples': batch,
            'total_candidates': accepted_count + filtered_count,
            'accepted_candidates': accepted_count,
            'filtered_candidates': filtered_count,
            'risk_varied_samples': risk_varied_samples,
            'expected_errors': expected_errors,
            'entropy_sum': entropy_sum,
            'gt_tokens': gt_tokens,
        }
        return loss
