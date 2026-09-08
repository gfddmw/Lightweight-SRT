# CoSign CSL-Daily Teacher Adaptation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Adapt the downloaded CoSign implementation into a trainable CSL-Daily `holistic77` teacher that exports native 2005-class logits and 1024-dimensional features for the existing KD pipeline.

**Architecture:** Keep the downloaded `src/teacher_model/CoSign` checkout unchanged and build a project-owned adapter around its ST-GCN and temporal layers. Convert the existing `[B,3,T,77,1]` MediaPipe layout into CoSign groups, derive bidirectional motion, train with sequence and convolutional CTC, and export immutable teacher caches in the repository's existing schema.

**Tech Stack:** Python, PyTorch, NumPy, pytest, existing `CSLTDataset`, existing teacher-cache utilities.

---

### Task 1: Holistic77 input contract and topology

**Files:**
- Create: `src/common/cosign_holistic77.py`
- Test: `tests/test_cosign_holistic77.py`

- [ ] **Step 1: Write failing tests**

  Test that `pack_cosign_holistic77(joints)` validates `[B,C,T,77,1]`, preserves body and hand ordering, reorders the 26 face nodes into face and mouth groups, and returns `[B,T,77,6]` containing XY coordinates plus forward/backward XY differences. Test that the first forward difference and final backward difference are zero and padded frames remain zero.

- [ ] **Step 2: Run the focused tests and verify RED**

  Run `pytest -q tests/test_cosign_holistic77.py`. Expected: import failure because `src.common.cosign_holistic77` does not exist.

- [ ] **Step 3: Implement the minimal input adapter**

  Define immutable constants for `COSIGN77_SPLITS = (9, 30, 51, 71, 77)`, modes `("body9", "hand21", "face20", "mouth6")`, face/mouth indices, parent arrays, and normalized distance-partition adjacency. Implement `pack_cosign_holistic77` without changing the cached skeleton files.

- [ ] **Step 4: Run the focused tests and verify GREEN**

  Run `pytest -q tests/test_cosign_holistic77.py`. Expected: all tests pass.

### Task 2: Native-vocabulary CoSign teacher module

**Files:**
- Create: `src/teacher_model/cosign_teacher.py`
- Test: `tests/test_cosign_teacher.py`

- [ ] **Step 1: Write failing model tests**

  Instantiate a tiny teacher and assert that a variable-length batch produces `logits`, `features`, `conv_logits`, and `lengths`; logits must be `[B,T_out,2005]`, features `[B,T_out,hidden_size]`, and lengths must equal the two-pool temporal reduction. Test CTC loss with native gloss IDs and blank `2004`, plus strict checkpoint loading.

- [ ] **Step 2: Run the focused tests and verify RED**

  Run `pytest -q tests/test_cosign_teacher.py`. Expected: import failure because the adapter module does not exist.

- [ ] **Step 3: Implement the minimal teacher**

  Reuse CoSign's `STGCN_block`, `TemporalConv`, and `BiLSTMLayer`. Build group-specific static, motion, and fusion branches using the Task 1 adjacency matrices; pool each group, project fused features to `hidden_size`, run `K3-P2-K3-P2`, a two-layer BiLSTM, and a normalized classifier over the project's native 2005 classes. Expose `cosign_ctc_loss` and checkpoint helpers.

- [ ] **Step 4: Run the focused tests and verify GREEN**

  Run `pytest -q tests/test_cosign_teacher.py`. Expected: all tests pass on CPU.

### Task 3: CSL-Daily training entry point

**Files:**
- Create: `src/teacher_model/train_cosign_csldaily.py`
- Test: `tests/test_train_cosign_csldaily.py`

- [ ] **Step 1: Write failing training-helper tests**

  Test target flattening, greedy native-blank decoding, deterministic seed setup, checkpoint payload fields, and a one-batch CPU optimization step using a tiny model configuration.

- [ ] **Step 2: Run the focused tests and verify RED**

  Run `pytest -q tests/test_train_cosign_csldaily.py`. Expected: import failure for the missing training module.

- [ ] **Step 3: Implement training and evaluation**

  Use `CSLTDataset(..., load_teacher=False, expected_num_points=77)` and `cslt_collate_fn`. Optimize sequence CTC plus configurable convolutional CTC, evaluate full Dev WER with blank `2004`, save `best_model_by_dev_wer.pt`, and support `--device`, `--fp16`, `--resume`, `--limit-train`, and `--limit-dev` for reproducible smoke runs.

- [ ] **Step 4: Run focused tests and verify GREEN**

  Run `pytest -q tests/test_train_cosign_csldaily.py`. Expected: all tests pass.

### Task 4: Immutable CoSign cache exporter

**Files:**
- Create: `scripts/feature_extraction/extract_cosign_teacher_features.py`
- Test: `tests/test_cosign_teacher_cache_cli.py`

- [ ] **Step 1: Write failing exporter tests**

  Test parser defaults, source-commit capture, output validation for `[T,1024]` features and `[T,2005]` logits, manifest teacher metadata, and single-sample cache writing with an injected fake runner.

- [ ] **Step 2: Run the focused tests and verify RED**

  Run `pytest -q tests/test_cosign_teacher_cache_cli.py`. Expected: import failure because the exporter does not exist.

- [ ] **Step 3: Implement the exporter**

  Load a strict CoSign checkpoint, iterate `CSLTDataset` without RGB decoding, save valid time steps through `atomic_save_npy`, and record the downloaded source commit, native vocabulary, blank ID, skeleton directories, and preprocessing contract in `manifest.json`.

- [ ] **Step 4: Run focused tests and verify GREEN**

  Run `pytest -q tests/test_cosign_teacher_cache_cli.py`. Expected: all tests pass.

### Task 5: Documentation and regression verification

**Files:**
- Create: `docs/cosign_teacher.md`
- Modify: `src/teacher_model/CoSign/README.md` only if an upstream correction is unavoidable; otherwise leave the checkout clean.

- [ ] **Step 1: Document exact commands**

  Document a CPU smoke command, the full training command using `processed/csl_daily/skeletons77` plus the hand42 overlay, cache export for `all`, and the existing cache quality-gate requirement before KD.

- [ ] **Step 2: Verify the complete adaptation**

  Run `pytest -q tests/test_cosign_holistic77.py tests/test_cosign_teacher.py tests/test_train_cosign_csldaily.py tests/test_cosign_teacher_cache_cli.py tests/test_cslt_dataset.py tests/test_teacher_cache.py`. Expected: zero failures.

- [ ] **Step 3: Verify CLI imports**

  Run `python src/teacher_model/train_cosign_csldaily.py --help` and `python scripts/feature_extraction/extract_cosign_teacher_features.py --help`. Expected: both exit with status 0.

Current worktree note: no commits will be created automatically because the repository already contains extensive unrelated user changes; only the files listed above are in scope.
