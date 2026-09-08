# Teacher-Advantage Multi-Teacher Sequence KD Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Retire the failed CoSign path-PCGrad run and replace frame-aligned KD with confidence-filtered, teacher-advantage-gated N-best sequence KD that combines two teachers per sample.

**Architecture:** Each teacher is decoded independently into a filtered N-best cache in the student vocabulary. A cache-composition layer retains per-teacher provenance and quality weights; at training time, only teachers whose top sequence is strictly closer to the ground truth than the student's current greedy sequence contribute, with duplicate sequence candidates merged after per-sample teacher weighting. The deployable student model and Android inference path remain unchanged.

**Tech Stack:** Python, PyTorch CTC loss, JSON cache manifests, pytest.

---

### Task 1: Archive the stopped PCGrad experiment

**Files:**
- Create: `weights/failed_experiments/holistic77_cosign_path_kd_pcgrad_v1_seed42/`
- Modify: `docs/experiment-results-archive-2026-09-07.md`

- [x] **Step 1: Verify the process is inactive and the log is stable**

Run `Get-CimInstance Win32_Process` and `nvidia-smi`; expect no Python/CUDA process for the run. Compare `train.log` size and timestamp twice; expect no change.

- [x] **Step 2: Copy immutable evidence**

Copy `run_metadata.json`, `train.log`, `best_dev_metrics.json`, and every `dev_metrics_epoch_*.json` into the failed-experiment archive. Do not copy or delete checkpoints.

- [x] **Step 3: Record the disposition and hashes**

Create `failure_summary.json` containing the stop reason, best greedy result, existing calibrated-beam result, comparison thresholds, and `checkpoint_recommendation: reject`. Create `SHA256SUMS.txt` over every archived evidence file.

- [x] **Step 4: Document the result**

Append a dated entry stating that PCGrad failed to beat the historical calibrated result and that no additional beam search is authorized before GPU release.

### Task 2: Add teacher-advantage gating and per-sample multi-teacher weighting

**Files:**
- Modify: `src/student_model/distillation/sequence_nbest_kd.py`
- Modify: `src/student_model/architecture/logit_loss.py`
- Test: `tests/test_sequence_nbest_kd.py`

- [x] **Step 1: Write failing tests**

Add tests proving: a teacher equal to or worse than the student's greedy sequence is rejected; a better teacher is accepted; two accepted teachers are quality-weighted per sample; one rejected teacher causes selection of the remaining teacher; and duplicate hypotheses are merged without changing total probability.

- [x] **Step 2: Verify RED**

Run `python -m pytest tests/test_sequence_nbest_kd.py -q`; expect failures because multi-teacher composition and teacher-advantage arguments do not exist.

- [x] **Step 3: Implement minimal behavior**

Add `combine_teacher_nbest_records(records_by_teacher)` to retain accepted per-teacher records and normalized quality weights. Extend `ConfidenceFilteredNBestKDLoss.forward` with `target_ids`, `target_lengths`, and `min_teacher_advantage`; greedily CTC-collapse detached student logits, reject any teacher unless `teacher_similarity - student_similarity > min_teacher_advantage`, then merge and renormalize eligible candidate probabilities.

- [x] **Step 4: Verify GREEN**

Run `python -m pytest tests/test_sequence_nbest_kd.py -q`; expect all tests to pass.

### Task 3: Support CoSign-native N-best generation and dual-cache composition

**Files:**
- Modify: `scripts/cache_csl_daily_teacher_nbest.py`
- Create: `scripts/merge_csl_daily_teacher_nbest.py`
- Modify: `src/student_model/distillation/sequence_nbest_kd.py`
- Test: `tests/test_teacher_nbest_cache_cli.py`

- [x] **Step 1: Write failing tests**

Add tests for `--teacher-vocab-mode native`, a configurable teacher blank ID, identity vocabulary mapping for CoSign, manifest compatibility across two source caches, and an atomic merged-cache record containing both teacher names.

- [x] **Step 2: Verify RED**

Run `python -m pytest tests/test_teacher_nbest_cache_cli.py -q`; expect parser/import failures for the new APIs.

- [x] **Step 3: Implement cache generation and merge**

Use the CoSign manifest's `teacher.blank_id` and `teacher.gloss_vocab.sha256` in native mode; keep CorrNet mapped mode as the default. The merge command accepts repeated `NAME=PATH` sources, validates identical sample IDs/student vocabulary/blank ID, writes composed records atomically, and emits a complete manifest with source-manifest hashes and acceptance statistics.

- [x] **Step 4: Verify GREEN**

Run `python -m pytest tests/test_teacher_nbest_cache_cli.py -q`; expect all tests to pass.

### Task 4: Add the pure sequence-KD training recipe

**Files:**
- Modify: `src/student_model/train_cslt.py`
- Modify: `tests/test_train_cslt.py`
- Modify: `docs/kd_retraining.md`

- [x] **Step 1: Write failing recipe/CLI tests**

Assert that `holistic77_dual_teacher_advantage_nbest_kd_v1` has `kd_weight == 0`, all frame/feature/self/auxiliary losses disabled, `sequence_kd_weight > 0`, and a strictly enforced teacher-advantage margin. Assert the CLI exposes the margin and metadata captures it.

- [x] **Step 2: Verify RED**

Run the focused tests; expect failures because the recipe and option are absent.

- [x] **Step 3: Wire the gate through training**

Pass ground-truth IDs and lengths from `MultiTaskLoss` to the sequence loss, expose `--sequence_kd_min_teacher_advantage`, include it in metadata/resume compatibility, and configure the named recipe with logits KD permanently disabled.

- [x] **Step 4: Document exact cache and training commands**

Document one CoSign native N-best command, the existing CorrNet N-best input, a two-cache merge command, and a fresh-baseline training command. Explicitly prohibit frame-logit averaging.

- [x] **Step 5: Verify the focused and regression suites**

Run `python -m pytest tests/test_sequence_nbest_kd.py tests/test_teacher_nbest_cache_cli.py tests/test_train_cslt.py -q`, compile changed Python files, and smoke-test both script help commands.
