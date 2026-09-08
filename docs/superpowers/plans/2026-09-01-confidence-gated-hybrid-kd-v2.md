# Confidence-Gated Hybrid KD V2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a reproducible CorrNet+ → ST-GCN recipe that reduces conflicting frame-level KD, rejects unreliable teacher samples, and combines the existing confidence-filtered N-best sequence targets with 1024-D feature KD.

**Architecture:** Preserve the historical `holistic77_corrnet_multilevel_kd_v1` recipe and add a new v2 recipe. CorrNet frame/path/blank/peak/boundary losses will share a sample-level gate computed from the teacher's untempered CTC confidence and greedy-sequence agreement with the ground truth. The existing offline N-best cache remains responsible for beam confidence filtering; training validates that it was generated from the same CorrNet cache.

**Tech Stack:** Python 3, PyTorch, pytest, CSL-Daily cached CorrNet+ logits/features.

---

### Task 1: Confidence and agreement gate

**Files:**
- Modify: `src/student_model/architecture/corrnet_multilevel_kd.py`
- Test: `tests/test_corrnet_multilevel_kd.py`

- [ ] **Step 1: Write failing tests**

Add tests proving that a low-confidence teacher sample and a confident teacher sequence that disagrees with the target produce differentiable zero KD, while accepted and rejected samples can coexist in one batch.

- [ ] **Step 2: Verify RED**

Run `E:\python\python.exe -m pytest tests/test_corrnet_multilevel_kd.py -q` and confirm the constructor rejects the new gate arguments or the expected diagnostics are absent.

- [ ] **Step 3: Implement the gate**

Add constructor options `min_teacher_confidence`, `min_target_similarity`, and `confidence_weighted`. Decode the mapped teacher argmax with CTC collapse, calculate mean nonblank max-probability confidence and normalized edit similarity to the target, reject below-threshold samples, apply the same accepted subset to path KD, and report accepted/rejected counts plus mean confidence/similarity.

- [ ] **Step 4: Verify GREEN**

Run `E:\python\python.exe -m pytest tests/test_corrnet_multilevel_kd.py -q` and confirm all tests pass.

### Task 2: Hybrid v2 recipe and training wiring

**Files:**
- Modify: `src/student_model/train_cslt.py`
- Modify: `src/student_model/architecture/logit_loss.py`
- Test: `tests/test_train_cslt.py`
- Test: `tests/test_logit_loss.py`

- [ ] **Step 1: Write failing tests**

Add assertions for a new `holistic77_corrnet_confidence_nbest_kd_v2` recipe: logits KD `0.0125`, five-epoch warmup, early decay, confidence/agreement thresholds, nonzero filtered N-best KD, and moderate feature KD. Add a loss-construction test proving gate options reach `CorrNetMultiLevelKDLoss`.

- [ ] **Step 2: Verify RED**

Run the selected pytest nodes and confirm failure because the recipe and constructor options do not yet exist.

- [ ] **Step 3: Implement minimal wiring**

Expose `--corrnet_min_teacher_confidence`, `--corrnet_min_target_similarity`, and `--corrnet_confidence_weighted`; include them in recipe application, run metadata, resume compatibility, validation, and `MultiTaskLoss`. Keep v1 unchanged. For hybrid runs, pass the validated CorrNet manifest hash to `SequenceNBestCache` so mismatched sequence targets fail closed.

- [ ] **Step 4: Verify GREEN**

Run the selected tests and the focused KD suite.

### Task 3: Smoke verification and launch contract

**Files:**
- Modify: `docs/kd_retraining.md`
- Test: existing focused pytest suites

- [ ] **Step 1: Validate local caches**

Confirm `processed/csl_daily/corrnet_plus_nbest_train_v1` is complete, covers all 18,401 training samples, and references the same teacher manifest as `corrnet_plus_cache_v1_all_fp16_20260730`.

- [ ] **Step 2: Run CLI/configuration smoke test**

Invoke training with the v2 recipe and `--max_train_batches 1` only if doing so cannot conflict with the active GPU training; otherwise validate argument parsing and cache construction through tests.

- [ ] **Step 3: Run regression tests**

Run `E:\python\python.exe -m pytest tests/test_train_cslt.py tests/test_logit_loss.py tests/test_corrnet_multilevel_kd.py tests/test_sequence_nbest_kd.py tests/test_feature_kd_loss.py -q`.

- [ ] **Step 4: Document the launch command**

Record a PowerShell command that starts from the unpolluted baseline `holistic77_d3_residual_phase1_seed42_20260802/best_model_by_dev_wer.pt`, uses both existing CorrNet caches, and writes to a new v2 work directory.
