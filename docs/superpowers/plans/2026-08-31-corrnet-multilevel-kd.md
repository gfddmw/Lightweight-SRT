# CorrNet+ Multi-Level KD Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Distill CorrNet+ full frame logits, CTC path occupancy, blank/nonblank timing, gloss peak locations, action boundaries, and 1024-dimensional teacher features into the deployable Holistic77 ST-GCN student without changing its inference graph.

**Architecture:** Add one training-only `CorrNetMultiLevelKDLoss` that maps CorrNet+ classes into the student vocabulary, interpolates every sample by its valid teacher/student lengths, and combines full-frame KL, target-conditioned CTC path KL, binary blank KL, gloss temporal-peak KL, and posterior-change boundary loss. Reuse the validated all-split CorrNet+ cache and the existing training-only 1024-dimensional feature projector; expose a controlled recipe with sequence N-best KD and all unrelated auxiliary objectives disabled.

**Tech Stack:** Python, PyTorch, CTC forward-backward, NumPy teacher cache, pytest.

---

### Task 1: Multi-level posterior loss

**Files:**
- Create: `src/student_model/architecture/corrnet_multilevel_kd.py`
- Create: `tests/test_corrnet_multilevel_kd.py`

- [ ] **Step 1: Write failing tests for identical mapped posteriors**

```python
losses = CorrNetMultiLevelKDLoss(
    teacher_to_student_map=torch.tensor([4, 1, 2]),
    teacher_blank_id=0,
    student_blank_id=4,
)(student_logits, teacher_logits, targets, lengths, lengths, target_lengths)
assert set(losses) >= {"total", "frame", "path", "blank", "peak", "boundary"}
assert losses["total"].item() < 1e-5
```

- [ ] **Step 2: Run the test and verify it fails because the new module is absent**

Run: `python -m pytest tests/test_corrnet_multilevel_kd.py -q`

Expected: import failure for `corrnet_multilevel_kd`.

- [ ] **Step 3: Implement vocabulary/time alignment and cue losses**

Implement a module returning a dictionary of scalar losses. Use full mapped class KL for `frame`, the existing `CTCPathPosteriorKDLoss` for `path`, Bernoulli KL for `blank`, class-wise time-distribution KL for `peak`, and smooth-L1 distance between adjacent-frame posterior total-variation scores for `boundary`. Mask padding and detach all teacher tensors.

- [ ] **Step 4: Verify identical distributions, unequal timelines, padding invariance, cue sensitivity, and gradients**

Run: `python -m pytest tests/test_corrnet_multilevel_kd.py -q`

Expected: all tests pass.

### Task 2: MultiTaskLoss integration

**Files:**
- Modify: `src/student_model/architecture/logit_loss.py`
- Modify: `tests/test_logit_loss.py`

- [ ] **Step 1: Write a failing test for `kd_type="corrnet_multilevel"`**

The test constructs `MultiTaskLoss`, supplies CorrNet+ logits and targets, and asserts that `kd_frame`, `kd_path`, `kd_blank`, `kd_peak`, and `kd_boundary` are reported and included through the combined `kd` value.

- [ ] **Step 2: Run the focused test and verify the unsupported-KD-type failure**

Run: `python -m pytest tests/test_logit_loss.py -q`

- [ ] **Step 3: Add constructor component weights and dictionary loss handling**

Add `corrnet_frame_weight`, `corrnet_path_weight`, `corrnet_blank_weight`, `corrnet_peak_weight`, and `corrnet_boundary_weight` to `MultiTaskLoss`, construct `CorrNetMultiLevelKDLoss`, and expose its components in the returned loss dictionary while keeping `kd_weight` as the outer schedule.

- [ ] **Step 4: Run the focused tests**

Run: `python -m pytest tests/test_logit_loss.py tests/test_ctc_path_kd.py -q`

Expected: all tests pass.

### Task 3: Controlled training recipe and CLI

**Files:**
- Modify: `src/student_model/train_cslt.py`
- Modify: `tests/test_train_cslt.py`

- [ ] **Step 1: Write failing recipe/CLI tests**

Assert that `holistic77_corrnet_multilevel_kd_v1` selects `corrnet_multilevel`, enables CorrNet+ logits and 1024-dimensional cosine feature KD, disables N-best/self/UACD/C2ST objectives, and exposes all component-weight flags.

- [ ] **Step 2: Run tests and verify the recipe/flags are missing**

Run: `python -m pytest tests/test_train_cslt.py -q`

- [ ] **Step 3: Add the recipe, parser flags, validation, metadata, and loss wiring**

Use conservative initial values: outer posterior KD `0.05`, frame/path/blank/peak/boundary component weights `0.25/1.0/0.25/0.20/0.10`, feature KD `0.01`, warmup 2 epochs, decay from epoch 14 to nonzero posterior `0.02` and feature `0.003`, 20 epochs, and N-best KD disabled.

- [ ] **Step 4: Add component values to training logs and epoch metrics**

Print the five sub-losses alongside the aggregate KD so a run can prove every requested signal is active.

- [ ] **Step 5: Run training-interface regression tests**

Run: `python -m pytest tests/test_train_cslt.py tests/test_feature_kd_loss.py tests/test_teacher_cache.py -q`

Expected: all tests pass.

### Task 4: Documentation and launch command

**Files:**
- Modify: `docs/kd_retraining.md`

- [ ] **Step 1: Document prerequisites and the exact PowerShell command**

Document use of `processed/csl_daily/corrnet_plus_cache_v1_all_fp16_20260730`, the restored Holistic77 checkpoint, full-frame logits plus 1024-D features, isolated output directory, and the exact recipe command.

- [ ] **Step 2: Document verification signals**

Require a passed teacher-cache quality gate, nonzero component logs, KD/CTC gradient diagnostics, and identical decoder settings when comparing Dev WER.

### Task 5: Final verification

**Files:**
- Verify all files above.

- [ ] **Step 1: Run all relevant tests**

Run: `python -m pytest tests/test_corrnet_multilevel_kd.py tests/test_ctc_path_kd.py tests/test_logit_loss.py tests/test_feature_kd_loss.py tests/test_teacher_cache.py tests/test_train_cslt.py -q`

- [ ] **Step 2: Run diff checks**

Run: `git diff --check`

- [ ] **Step 3: Confirm the deployable graph is unchanged**

Verify that no production model/export module is modified by this feature; all new projectors and losses are training-only.

