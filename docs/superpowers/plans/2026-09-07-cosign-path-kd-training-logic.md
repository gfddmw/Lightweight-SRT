# CoSign Path KD Training Logic Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use executing-plans to implement this plan task-by-task.

**Goal:** Replace fragile frame-to-frame CoSign logits matching with target-conditioned CTC path-posterior distillation and prevent early stopping before the useful KD decay phase.

**Architecture:** Keep the existing holistic-77 student, CoSign cache, and `CTCPathPosteriorKDLoss`. Add an explicit native-vocabulary path-KD mode so CoSign's 2005 classes and blank id 2004 are independent of the temporal KD objective. Add an early-stopping observation phase that still tracks the best WER but does not consume patience before a configured epoch.

**Tech Stack:** Python 3, PyTorch, NumPy, unittest/pytest

---

## Constraints

- Do not interrupt the active `native_frame` training process; edits apply only to future runs.
- Preserve unrelated changes in the dirty worktree.
- Keep CorrNet KD modes and old checkpoints compatible.
- Add failing regression tests before production changes.

### Task 1: Specify native CoSign CTC path KD

**Files:**

- Modify: `tests/test_train_cslt.py`
- Modify: `tests/test_logit_loss.py`
- Modify: `src/student_model/train_cslt.py`
- Modify: `src/student_model/architecture/logit_loss.py`

**Steps:**

1. Add tests requiring a native 2005-class identity map, native blank handling, and `CTCPathPosteriorKDLoss` selection.
2. Run the focused tests and confirm they fail for the missing KD mode.
3. Implement `native_ctc_path_posterior` without changing CorrNet semantics.
4. Re-run the focused tests.

### Task 2: Protect the KD decay phase from early stopping

**Files:**

- Modify: `tests/test_train_cslt.py`
- Modify: `src/student_model/train_cslt.py`

**Steps:**

1. Add tests for an early-stopping observation phase that tracks best WER but does not consume patience.
2. Add `--early_stopping_start_epoch`, checkpoint-compatible state, validation, metadata, and runtime logging.
3. Re-run the focused tests.

### Task 3: Add a controlled CoSign recipe and documentation

**Files:**

- Modify: `tests/test_train_cslt.py`
- Modify: `src/student_model/train_cslt.py`
- Modify: `docs/kd_retraining.md`

**Steps:**

1. Add a recipe test for weak path KD, temperature 1, a short decay-to-zero phase, and delayed early stopping.
2. Implement the immutable `holistic77_cosign_path_kd_v1` recipe.
3. Document the rationale and a restart command that uses the archived baseline and existing CoSign cache.

### Task 4: Verification and handoff

**Files:**

- Inspect: all modified files

**Steps:**

1. Run focused KD and training tests.
2. Run relevant regression tests and CLI help/preflight checks.
3. Inspect `git diff --check`, the scoped diff, and the active training-process status.
4. Report the optimized command and recommend retaining or stopping the old run based on its latest dev WER.
