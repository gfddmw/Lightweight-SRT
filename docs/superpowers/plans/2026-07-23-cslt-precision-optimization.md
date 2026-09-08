# CSLT Precision Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add reproducible, teacher-alignment-safe spatial augmentation and scheduled logits-KD weighting so the current CSLT accuracy baseline can be improved without changing legacy defaults.

**Architecture:** A focused transform module will apply one affine transform consistently to joint, bone, and motion streams while preserving missing zero joints. `CSLTDataset` will apply transforms after cache lookup so each access receives fresh augmentation. Training will expose opt-in augmentation flags and a pure epoch-wise KD schedule, with all settings recorded in run metadata.

**Tech Stack:** Python 3.11, PyTorch, NumPy, unittest/pytest, argparse.

---

### Task 1: Teacher-safe skeleton spatial augmentation

**Files:**
- Create: `src/common/transforms/cslt_augment.py`
- Modify: `src/common/datasets/cslt_dataset.py`
- Create: `tests/test_cslt_augmentation.py`

- [ ] **Step 1: Write failing transform tests**

Add tests that import `SkeletonSpatialAugment`, apply a deterministic scale-only transform, and assert that joint/bone/motion vectors scale consistently while missing zero joints remain zero. Add a dataset test with a counting transform and `cache_limit` enabled to prove the transform runs after cache lookup on every access.

- [ ] **Step 2: Verify the tests fail for the missing feature**

Run: `E:\python\python.exe -m pytest tests/test_cslt_augmentation.py -q`

Expected: FAIL because `src.common.transforms.cslt_augment` and the dataset `transform` behavior do not exist.

- [ ] **Step 3: Implement the minimal transform and dataset hook**

Implement:

```python
class SkeletonSpatialAugment:
    def __init__(self, probability=1.0, rotation_degrees=5.0,
                 scale_min=0.9, scale_max=1.1, translation=0.02): ...

    def __call__(self, sample):
        # Copy the sample, preserve zero-valued missing joints, rotate/scale all
        # three streams consistently, and translate valid joint coordinates only.
        return augmented_sample
```

Add `transform=None` to `CSLTDataset`. Apply it to a sample only when returning from `__getitem__`, never inside `_load_sample`, so cached raw tensors remain immutable and augmentation is resampled on each access.

- [ ] **Step 4: Verify transform tests pass**

Run: `E:\python\python.exe -m pytest tests/test_cslt_augmentation.py tests/test_cslt_dataset.py -q`

Expected: all tests PASS.

### Task 2: Scheduled logits-KD weighting and training CLI

**Files:**
- Modify: `src/student_model/train_cslt.py`
- Modify: `tests/test_train_cslt.py`

- [ ] **Step 1: Write failing schedule and CLI tests**

Add tests for a pure `kd_weight_for_epoch` function covering disabled KD, warm-up, constant weight, linear decay, and invalid configuration. Extend the CLI test to require spatial-augmentation and KD-schedule options.

- [ ] **Step 2: Verify the new tests fail**

Run: `E:\python\python.exe -m pytest tests/test_train_cslt.py -q`

Expected: FAIL because the schedule helper and CLI options are missing.

- [ ] **Step 3: Implement the minimal schedule and CLI integration**

Implement:

```python
def kd_weight_for_epoch(base_weight, epoch_number, total_epochs,
                        warmup_epochs=0, decay_start_epoch=0,
                        final_weight=None):
    # Epoch numbers are one-based. Warm-up begins at zero on epoch 1;
    # optional decay reaches final_weight on the last epoch.
    return current_weight
```

Expose `--kd_warmup_epochs`, `--kd_decay_start_epoch`, `--kd_final_weight`, and the spatial augmentation controls. Construct `SkeletonSpatialAugment` only for the training dataset when its probability is positive. Update `MultiTaskLoss.kd_weight` once per epoch in normal and debug loops, log the current weight, and store all values in `run_metadata.json` and checkpoints. Defaults must preserve current behavior exactly.

- [ ] **Step 4: Verify focused tests pass**

Run: `E:\python\python.exe -m pytest tests/test_train_cslt.py tests/test_logit_loss.py tests/test_cslt_augmentation.py -q`

Expected: all tests PASS.

### Task 3: Regression verification and optimized experiment handoff

**Files:**
- Verify only; no production files added.

- [ ] **Step 1: Run the complete test suite**

Run: `E:\python\python.exe -m pytest tests -q`

Expected: all tests PASS without new warnings or errors.

- [ ] **Step 2: Compile changed Python modules**

Run: `E:\python\python.exe -m py_compile src/common/transforms/cslt_augment.py src/common/datasets/cslt_dataset.py src/student_model/train_cslt.py`

Expected: exit code 0.

- [ ] **Step 3: Validate CLI defaults and optimized flags**

Run: `E:\python\python.exe src/student_model/train_cslt.py --help`

Expected: exit code 0 and all new options listed. Record a recommended first experiment using legacy adapter, KD 0.03, three-epoch warm-up, decay from epoch 8 to 0.01, mild spatial augmentation, dev evaluation every two epochs, and early stopping.

