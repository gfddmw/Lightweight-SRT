# CSLT Accuracy Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Recover CSLT Dev WER from 39.8385% to at most 38.6517% without the lost historical soup, then produce a single deployment checkpoint.

**Architecture:** First extract deterministic full-vocabulary FP16 Dev logits for the eleven surviving epoch checkpoints into independent cache files. Search cached frame-log-probability ensembles and CTC calibration/decoding offline, then search greedy parameter soups with BatchNorm-statistics recalibration. Only if the 38.6517% gate is not met, launch four genuinely different low-learning-rate branches from the current soup, ensemble them, and distill the accepted ensemble into one model.

**Tech Stack:** Python 3.11, PyTorch 2.7, CUDA, unittest/pytest, existing CSLT dataset/model/evaluation modules.

---

## File Structure

- Create `src/student_model/tools/cslt_logit_cache.py`: cache schema, checkpoint loading, model inference, atomic cache writing.
- Create `src/student_model/tools/cslt_ensemble_search.py`: cache validation, weighted log-probability fusion, calibration, greedy/beam decoding, metric calculation, resumable search.
- Create `scripts/cache_search_cslt_ensemble.py`: command-line orchestration for cache extraction and offline searches.
- Create `src/student_model/tools/cslt_bn_soup.py`: greedy checkpoint selection and BatchNorm-statistics recalibration.
- Create `scripts/search_cslt_bn_soup.py`: command-line BN-soup orchestration.
- Create `scripts/run_cslt_accuracy_recovery_20260730.ps1`: reproducible paths and staged execution.
- Create `tests/test_cslt_logit_cache.py`, `tests/test_cslt_ensemble_search.py`, and `tests/test_cslt_bn_soup.py`.
- Create generated artifacts under `work_dir/KD_accuracy_recovery_20260730/`.

### Task 1: Offline Cache and Ensemble Primitives

**Files:**
- Create: `tests/test_cslt_ensemble_search.py`
- Create: `src/student_model/tools/cslt_ensemble_search.py`

- [ ] **Step 1: Write failing tests**

Test that normalized non-negative ensemble weights combine cached log-probabilities, blank bias changes blank preference, temperature is validated, greedy CTC collapse removes repeats/blanks, incompatible cache references are rejected, and the best candidate is selected by minimum WER.

- [ ] **Step 2: Verify RED**

Run:

```powershell
python -m pytest tests/test_cslt_ensemble_search.py -q
```

Expected: collection fails because `cslt_ensemble_search` does not exist.

- [ ] **Step 3: Implement minimal pure functions**

Implement:

```python
def normalize_weights(weights): ...
def fuse_log_probabilities(member_log_probs, weights): ...
def calibrate_scores(log_probs, blank_id, blank_bias=0.0, temperature=1.0): ...
def greedy_decode_cached(log_probs, blank_id): ...
def validate_cache_compatibility(caches): ...
def evaluate_cached_candidate(caches, weights, ...): ...
```

- [ ] **Step 4: Verify GREEN**

Run the focused test file and confirm zero failures.

### Task 2: Deterministic Dev Logit Extraction

**Files:**
- Create: `tests/test_cslt_logit_cache.py`
- Create: `src/student_model/tools/cslt_logit_cache.py`
- Create: `scripts/cache_search_cslt_ensemble.py`

- [ ] **Step 1: Write failing tests**

Test nested epoch-checkpoint state extraction, cache schema round-trip, valid-frame trimming, checkpoint SHA-256 provenance, atomic save behavior, and CLI argument exposure.

- [ ] **Step 2: Verify RED**

Run:

```powershell
python -m pytest tests/test_cslt_logit_cache.py -q
```

Expected: failure because cache extraction APIs and CLI are absent.

- [ ] **Step 3: Implement cache extraction**

Build the existing `CSLTDataset`, `MultiStreamSTGCN`, and `CSLTModel`; load each checkpoint; run FP32 inference with fixed order and batch size 8; store each sample's valid `[T, 2005]` log-probabilities as FP16 plus reference IDs and provenance. Resume by accepting only caches whose checkpoint hash and schema match.

- [ ] **Step 4: Verify GREEN and existing regressions**

Run:

```powershell
python -m pytest tests/test_cslt_logit_cache.py tests/test_evaluate_cslt.py -q
```

### Task 3: Cached Ensemble and Decoder Search

**Files:**
- Modify: `tests/test_cslt_ensemble_search.py`
- Modify: `src/student_model/tools/cslt_ensemble_search.py`
- Modify: `scripts/cache_search_cslt_ensemble.py`

- [ ] **Step 1: Add failing search tests**

Test simplex candidate generation, resumable JSON results, deterministic tie-breaking, blank-bias/temperature grids, beam decoding with the existing n-gram LM, and canonical top-candidate recheck.

- [ ] **Step 2: Verify RED**

Run the focused search tests and confirm failures identify the missing search behavior.

- [ ] **Step 3: Implement coarse-to-fine search**

Search single checkpoints, greedy forward selection, simplex weights, blank bias, temperature, then beam/LM settings. Persist every candidate atomically. Optimize WER; break ties by higher BLEU-4 then ROUGE-L.

- [ ] **Step 4: Run caches and search**

Run the CLI over all eleven checkpoint paths. Gate:

```text
PASS if canonical FP32-equivalent cached Dev WER <= 38.6517
CONTINUE to Task 4 otherwise
```

### Task 4: Greedy Parameter Soup with BN Recalibration

**Files:**
- Create: `tests/test_cslt_bn_soup.py`
- Create: `src/student_model/tools/cslt_bn_soup.py`
- Create: `scripts/search_cslt_bn_soup.py`

- [ ] **Step 1: Write failing BN tests**

Test that only BatchNorm modules enter statistics-update mode, running statistics reset and update, non-BN modules remain in evaluation mode, greedy selection rejects WER regressions, and checkpoints are written atomically.

- [ ] **Step 2: Verify RED**

Run the focused BN-soup tests and confirm the module is missing.

- [ ] **Step 3: Implement greedy BN soup**

Start from the current best soup and surviving epoch checkpoints. Try equal-addition and local interpolation candidates, recalibrate BN using the training loader under inference/no-gradient execution, evaluate Dev in FP32, and accept only strict WER improvements.

- [ ] **Step 4: Run and apply gate**

If WER is at most 38.6517%, retain the checkpoint and proceed to single-model verification. Otherwise launch Task 5.

### Task 5: Four Diverse Low-LR Branches

**Files:**
- Create: `scripts/run_cslt_diverse_recovery_branches_20260730.ps1`
- Reuse: `src/student_model/train_cslt.py`

- [ ] **Step 1: Validate four dry-run command lines**

All branches load `KD_checkpoint_soup_current_search_20260729/best_model_by_dev_wer.pt`, use distinct output directories/seeds, task LR 2e-6 to 5e-6, encoder LR scale 0.25, FP16 training, and FP32 Dev selection.

- [ ] **Step 2: Launch sequential branches**

Train CTC-only, low-weight Logits KD, low-weight Feature/Hint KD, and low-weight Aux CTC branches for two to four epochs with early stopping.

- [ ] **Step 3: Cache every resulting epoch**

Feed new checkpoints back through Tasks 2 and 3. Accept the best ensemble only after the same canonical gate.

### Task 6: Ensemble Distillation to One Checkpoint

**Files:**
- Modify with TDD only if needed: `src/student_model/train_cslt.py`
- Create: `scripts/run_cslt_ensemble_distillation_20260730.ps1`
- Add focused tests to: `tests/test_train_cslt.py`

- [ ] **Step 1: Cache accepted ensemble soft targets**

Generate train-split frame log-probabilities and a provenance manifest from the accepted ensemble.

- [ ] **Step 2: Add a failing ensemble-target distillation test**

Verify target alignment, masking, blank handling, and loss composition.

- [ ] **Step 3: Implement minimal ensemble-target KD**

Fine-tune from the strongest single/soup checkpoint with supervised CTC plus low-weight cached soft-target KD.

- [ ] **Step 4: Final verification**

Run the full relevant test suite, perform a fresh FP32 Dev evaluation, verify checkpoint hashes and manifests, and report whether the single model meets 38.6517%.

## Self-Review

- Spec coverage: all six user-requested stages map to Tasks 2 through 6; deterministic caching, resumability, and quality gates are explicit.
- Placeholder scan: no deferred implementation placeholders are used.
- Type consistency: cache APIs consistently use per-sample `[T, C]` log-probability tensors, reference-ID lists, normalized weight sequences, and `blank_id=2004`.
