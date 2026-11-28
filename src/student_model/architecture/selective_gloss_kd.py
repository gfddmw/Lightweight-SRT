"""Train-GT gated word KD; correctness is independent of forced alignment."""
import torch
import torch.nn.functional as F

from .logit_loss import CTCGlossKDLoss, ctc_viterbi_states
from ..evaluation.error_analysis import sentence_errors


def greedy_tokens(logits, blank):
    """Uncalibrated greedy CTC decoding used only for the training gate."""
    path = logits.detach().argmax(-1).unique_consecutive().cpu().tolist()
    return [token for token in path if token != blank]


def correct_occurrences(reference, hypothesis):
    """Match flags in GT order, with diagonal/deletion/insertion tie priority."""
    result = sentence_errors('', reference, hypothesis, {})
    return [row['operation'] == 'match' for row in result['alignment']
            if row['operation'] != 'insertion']


class SelectiveGlossKDLoss(CTCGlossKDLoss):
    """Separate new-teacher and reference-preservation losses.

    Both are normalized by ALL GT words, including skipped words. Correctness
    uses decoded edit matches; Viterbi paths only locate pooling intervals.
    Reference-correct words take precedence even if the teacher is also right.
    Blank is handled by GT CTC, not by these conditional non-blank word losses.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.teacher_to_student_map.numel() != self.student_num_classes:
            raise ValueError('selective KD requires a complete vocabulary permutation')

    def forward(self, student_logits, teacher_logits, student_lengths,
                teacher_lengths, gloss_ids, gloss_lengths,
                reference_logits, reference_lengths):
        sources = (student_logits, teacher_logits, reference_logits)
        if any(x is None or x.ndim != 3 for x in sources):
            raise ValueError('student, teacher and reference logits must be [B,T,C]')
        batch, _, classes = student_logits.shape
        if any(x.size(0) != batch or x.size(2) != self.student_num_classes for x in sources):
            raise ValueError('logits do not match batch or class map')
        if gloss_ids.ndim != 2 or gloss_ids.size(0) != batch:
            raise ValueError('batch and target shapes do not match')
        lengths = (student_lengths, teacher_lengths, reference_lengths, gloss_lengths)
        if any(x is None or x.shape != (batch,) for x in lengths):
            raise ValueError('lengths must have one entry per sample')
        d = dict(total_tokens=0, teacher_correct_tokens=0, reference_correct_tokens=0,
                 teacher_gain_candidates=0, teacher_gain_tokens=0, preserved_tokens=0,
                 uncovered_tokens=0, low_confidence_tokens=0,
                 invalid_student_alignment_samples=0, invalid_teacher_alignment_samples=0,
                 invalid_reference_alignment_samples=0, teacher_confidence_sum=0.0)
        # Empty slices provide differentiable zero without touching padding.
        gain = student_logits[:, :0].sum()
        preserve = student_logits[:, :0].sum()
        teacher_logits, reference_logits = teacher_logits.detach(), reference_logits.detach()
        blank = int(self.teacher_to_student_map[self.teacher_blank])
        nonblank = torch.arange(classes, device=student_logits.device)
        nonblank = nonblank[nonblank != blank]
        for b in range(batch):
            sl, tl, rl, gl = (int(x[b]) for x in lengths)
            if any(n < 0 or n > x.size(1) for n, x in zip((sl, tl, rl), sources)):
                raise ValueError('logit lengths are outside padded tensors')
            if gl < 0 or gl > gloss_ids.size(1):
                raise ValueError('gloss length is outside target tensor')
            d['total_tokens'] += gl
            if not gl:
                continue
            target = gloss_ids[b, :gl].to(student_logits.device)
            if ((target < 0) | (target >= classes) | (target == blank)).any():
                raise ValueError('invalid non-blank student gloss IDs')
            s = student_logits[b, :sl].float()
            # Reorder teacher into student vocabulary once; reference is already native.
            t = teacher_logits[b, :tl].float().index_select(-1, self.student_to_teacher_map)
            r = reference_logits[b, :rl].float()
            if any(not torch.isfinite(x).all() for x in (s, t, r)):
                raise ValueError('non-finite selective KD logits')
            truth = target.cpu().tolist()
            tc = correct_occurrences(truth, greedy_tokens(t, blank))
            rc = correct_occurrences(truth, greedy_tokens(r, blank))
            d['teacher_correct_tokens'] += sum(tc)
            d['reference_correct_tokens'] += sum(rc)
            d['teacher_gain_candidates'] += sum(a and not c for a, c in zip(tc, rc))
            d['uncovered_tokens'] += sum(not a and not c for a, c in zip(tc, rc))
            sp = ctc_viterbi_states(s.detach().log_softmax(-1), target, blank)
            tp = ctc_viterbi_states(t.log_softmax(-1), target, blank)
            rp = ctc_viterbi_states(r.log_softmax(-1), target, blank)
            for name, path in [('student', sp), ('teacher', tp), ('reference', rp)]:
                d[f'invalid_{name}_alignment_samples'] += int(path is None)
            if sp is None:
                continue
            slog = (s / self.temperature).log_softmax(-1).index_select(-1, nonblank)
            tlog = (t / self.temperature).log_softmax(-1).index_select(-1, nonblank)
            rlog = (r / self.temperature).log_softmax(-1).index_select(-1, nonblank)
            raw_teacher = t.softmax(-1)
            for u in range(gl):
                if rc[u] and rp is not None:
                    source_log, path = rlog, rp
                    weight = 1.0
                    name = 'preserve'
                elif tc[u] and not rc[u] and tp is not None:
                    source_log, path = tlog, tp
                    ti = (tp == 2*u+1).nonzero().flatten().to(t.device)
                    weight = raw_teacher[ti, target[u]].mean()
                    if float(weight) < self.min_confidence:
                        d['low_confidence_tokens'] += 1
                        continue
                    name = 'gain'
                else:
                    continue
                si = (sp == 2*u+1).nonzero().flatten().to(s.device)
                qi = (path == 2*u+1).nonzero().flatten().to(s.device)
                student_word = slog[si].logsumexp(0).log_softmax(-1)
                source_word = source_log[qi].logsumexp(0).softmax(-1)
                value = weight * F.kl_div(student_word, source_word, reduction='sum')
                if name == 'gain':
                    gain = gain + value
                    d['teacher_gain_tokens'] += 1
                    d['teacher_confidence_sum'] += float(weight)
                else:
                    preserve = preserve + value
                    d['preserved_tokens'] += 1
        self.last_diagnostics = d
        scale = self.temperature ** 2 / max(d['total_tokens'], 1)
        return {'kd': gain * scale, 'preserve_kd': preserve * scale}
