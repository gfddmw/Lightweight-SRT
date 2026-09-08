# Confidence-filtered N-best sequence KD implementation plan

> **For Codex:** REQUIRED SUB-SKILL: Use executing-plans to implement this plan task by task.

**Goal:** Add an offline teacher N-best cache and a training-only sequence-level KD loss that filters unreliable teacher hypotheses by posterior confidence, score margin, and agreement with the ground-truth gloss sequence.

**Architecture:** CorrNet+ frame logits are decoded once into ranked sequence hypotheses and stored as compact JSON records. Training loads only accepted records, minimizes the teacher-posterior-weighted CTC negative log-likelihood of those hypotheses, and schedules this auxiliary loss independently from existing frame/feature/self KD. No student model layer or Android inference code changes.

**Tech stack:** Python, PyTorch CTC loss, dependency-free CTC prefix beam search, pytest.

---

### Task 1: Expose ranked CTC N-best decoding

**Files:**
- Modify: `src/student_model/evaluation/ctc_decoder.py`
- Test: `tests/test_ctc_decoder.py`

- [x] Add a failing test proving N-best hypotheses are unique, score-sorted, and top-1 matches the existing decoder.
- [x] Implement `ctc_prefix_beam_nbest_decode(...)` and delegate the existing top-1 API to it.
- [x] Run `python -m pytest tests/test_ctc_decoder.py -q`.

```python
nbest = ctc_prefix_beam_nbest_decode(logits, blank_id=0, beam_width=8, nbest_size=3)
assert nbest[0]["tokens"] == ctc_prefix_beam_decode(logits, blank_id=0, beam_width=8)
assert all(nbest[i]["score"] >= nbest[i + 1]["score"] for i in range(len(nbest) - 1))
```

### Task 2: Implement confidence filtering and sequence KD

**Files:**
- Create: `src/student_model/distillation/sequence_nbest_kd.py`
- Test: `tests/test_sequence_nbest_kd.py`

- [x] Add failing tests for confidence rejection, teacher-to-student token mapping, posterior renormalization, finite gradients, and an all-rejected differentiable zero.
- [x] Implement `build_confidence_filtered_record(...)` using top-1 posterior, length-normalized score margin, and target edit similarity gates.
- [x] Implement `ConfidenceFilteredNBestKDLoss`, computing the posterior-weighted, target-length-normalized CTC NLL over valid hypotheses.
- [x] Implement `SequenceNBestCache` validation and memoized batch reads.
- [x] Run `python -m pytest tests/test_sequence_nbest_kd.py -q`.

```python
sequence_loss = ConfidenceFilteredNBestKDLoss(blank_id=student_blank)
loss = sequence_loss(student_logits, student_lengths, sequence_kd_targets)
```

### Task 3: Add resumable teacher N-best cache generation

**Files:**
- Create: `scripts/cache_csl_daily_teacher_nbest.py`
- Create: `tests/test_teacher_nbest_cache_cli.py`

- [x] Add failing unit/CLI tests for parsing, record generation, and build-configuration compatibility.
- [x] Validate the source teacher cache and vocabulary mapping.
- [x] Decode train samples, apply confidence gates, atomically write per-sample JSON, and produce a manifest with retention statistics.
- [x] Support `--workers`, `--max-samples`, and safe resume with an immutable build configuration.
- [x] Run `python -m pytest tests/test_teacher_nbest_cache_cli.py -q`.

### Task 4: Integrate independently scheduled sequence KD into training

**Files:**
- Modify: `src/student_model/architecture/logit_loss.py`
- Modify: `src/student_model/train_cslt.py`
- Modify: `tests/test_train_cslt.py`

- [x] Add failing tests for the recipe, CLI flags, independent cache loading, and weight schedule.
- [x] Add `sequence_kd` to `MultiTaskLoss` without enabling raw teacher logits/features.
- [x] Load N-best records by `batch["vids"]` in both training loops.
- [x] Log loss, active weight, accepted-sample diagnostics, and include new settings in metadata/resume checks.
- [x] Add the conservative `holistic77_nbest_sequence_kd_v1` recipe.
- [x] Run focused training tests.

```python
losses = criterion(
    student_logits,
    targets,
    input_lengths,
    target_lengths,
    sequence_kd_targets=sequence_cache.get_many(batch["vids"]),
)
```

### Task 5: Document, verify, and provide launch commands

**Files:**
- Modify: `docs/kd_retraining.md`

- [x] Document gate semantics, cache command, training command, and tuning order.
- [x] Run focused tests followed by the broader KD/training regression suite.
- [x] Run `--help` smoke tests and compile checks.
- [x] Report exact cache-generation and retraining commands, emphasizing that deployment size/latency are unchanged.
