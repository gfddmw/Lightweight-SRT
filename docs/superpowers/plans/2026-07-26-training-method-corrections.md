# Training Method Corrections Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use executing-plans to implement this plan task-by-task.

**Goal:** Correct misleading KD semantics and recipe versioning, avoid unused teacher-cache transfers, make gradient accumulation unbiased at the final window, and select/evaluate checkpoints with stable validation criteria.

**Architecture:** Keep the existing CTC student and cached-teacher pipeline. Rename the current blank-aware temporal KL objective to reflect that it is frame-level rather than SoftCTC, split the historical and decayed recipes into immutable versions, and make teacher feature/logit loading independent. Keep total-loss reporting, but choose the fallback best checkpoint by CTC loss and prefer the dev-WER checkpoint during evaluation.

**Tech Stack:** Python 3, PyTorch, NumPy, pytest/unittest

---

## Constraints

- Do not interrupt the active training process; source edits affect only future runs.
- Preserve unrelated user changes in the dirty worktree.
- Do not create commits from this shared worktree unless the user explicitly requests them.
- Use failing regression tests before each production-code change.

### Task 1: Correct KD naming, blank semantics, and immutable recipes

**Files:**

- Modify: `tests/test_sequence_soft_ctc_kd.py`
- Modify: `tests/test_train_cslt.py`
- Modify: `src/student_model/architecture/logit_loss.py`
- Modify: `src/student_model/train_cslt.py`

**Steps:**

1. Add tests requiring a `BlankAwareFrameKDLoss`, explicit rejection of unknown KD types, and accurate blank-mode metadata.
2. Add recipe tests requiring separate `blank_aware_frame_kd_v1` and `blank_aware_frame_kd_v2_decay` definitions and removal of the misleading mutable recipe name.
3. Run the focused tests and confirm they fail for the intended missing behavior.
4. Rename the loss and KD type, validate KD type values, version the recipes, and record the effective blank mode.
5. Re-run the focused tests.

### Task 2: Load only teacher tensors used by the selected objective

**Files:**

- Modify: `tests/test_cslt_dataset.py`
- Modify: `tests/test_train_cslt.py`
- Modify: `src/common/datasets/cslt_dataset.py`
- Modify: `src/student_model/train_cslt.py`

**Steps:**

1. Add logits-only and features-only dataset/collation tests.
2. Add a `prepare_input` test showing disabled teacher tensors remain on the CPU side and are returned as `None`.
3. Run the focused tests and confirm failure.
4. Introduce independent teacher-feature and teacher-logit loading flags while preserving the old combined flag as a compatibility default.
5. Pass objective-derived flags from training and conditionally transfer/cast only requested tensors.
6. Re-run the focused tests.

### Task 3: Correct final accumulation window and checkpoint selection

**Files:**

- Modify: `tests/test_train_cslt.py`
- Modify: `tests/test_evaluate_cslt.py`
- Modify: `src/student_model/train_cslt.py`
- Modify: `src/student_model/evaluate_cslt.py`

**Steps:**

1. Add tests for the accumulation divisor in full and partial windows.
2. Add checkpoint tests requiring `best_ctc_loss` while retaining legacy checkpoint compatibility.
3. Add evaluation-path tests requiring dev-WER preference, best-model fallback, and explicit override behavior.
4. Run the focused tests and confirm failure.
5. Divide loss by the actual current accumulation-window length, including when `max_train_batches` truncates an epoch.
6. Save/select `best_model.pt` by CTC loss and persist `best_ctc_loss`.
7. Resolve the default evaluation checkpoint by preferring `best_model_by_dev_wer.pt`.
8. Re-run the focused tests.

### Task 4: Verification and handoff

**Files:**

- Inspect: all modified files

**Steps:**

1. Run all focused regression tests.
2. Run `python -m pytest tests -q`.
3. Inspect `git diff --check`, the scoped diff, and active training-process status.
4. Report changes, tests, the known repository-root pytest collection issue, and the fact that the active run still uses its startup-loaded code.
