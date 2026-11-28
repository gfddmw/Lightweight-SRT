# SlowFastSign Teacher Integration Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Integrate the official CSL-Daily SlowFastSign checkpoint as an offline teacher that produces student-native logits and 1024-dimensional temporal features, plus a fail-closed full-dev quality gate.

**Architecture:** Keep the official SlowFastSign checkout and checkpoint external to this repository. A local adapter dynamically loads `slr_network_multi.SLRModel`, reproduces the official evaluation preprocessing and temporal padding, captures the fused BiLSTM representation with a classifier pre-hook, and remaps the teacher's blank-0 vocabulary into this project's 2005-class blank-2004 vocabulary by gloss string. An extraction CLI writes the existing immutable cache format, and a validation CLI measures full-dev CTC WER before the cache can be used by student training.

**Tech Stack:** Python 3.11 project tooling, PyTorch, OpenCV, NumPy, pytest; external SlowFastSign runtime (officially Python 3.8 / PyTorch 1.13).

---

### Task 1: Lock vocabulary, output, preprocessing, and cache contracts

**Files:**
- Create: `tests/test_slowfastsign_teacher.py`
- Create: `tests/test_extract_slowfastsign_teacher.py`
- Create: `tests/test_validate_slowfastsign_teacher_cache.py`

- [x] **Step 1: Write failing vocabulary remap tests**

Test blank `0 -> 2004`, teacher gloss IDs `1..N -> student gloss IDs`, rejection of missing glosses and duplicate/out-of-range IDs, and a negative fill value for the four student-only special tokens.

- [x] **Step 2: Write failing output and preprocessing tests**

Test center resize/crop normalization, official temporal boundary padding, fused time-major output selection, feature/logit length agreement, and `[T,1024]` / `[T,2005]` shapes.

- [x] **Step 3: Write failing extraction and quality-gate tests**

Test deterministic subset selection, manifest metadata, cache tensor validation, full-dev WER calculation, and fail-closed quality-gate output.

- [x] **Step 4: Run focused tests and confirm RED**

Run:

```powershell
& 'E:\python\python.exe' -m pytest tests/test_slowfastsign_teacher.py tests/test_extract_slowfastsign_teacher.py tests/test_validate_slowfastsign_teacher_cache.py -q
```

Expected: import failures because the adapter and CLIs do not exist.

### Task 2: Implement the SlowFastSign adapter

**Files:**
- Create: `src/common/slowfastsign_teacher.py`

- [x] **Step 1: Implement strict vocabulary loading and mapping**

Support the official NumPy gloss dictionary and this project's JSON vocabulary, require one-to-one coverage, record both source and destination IDs, and map the teacher CTC blank to student blank 2004.

- [x] **Step 2: Implement evaluation preprocessing**

Decode MP4 frames as RGB, resize to 256 square, center-crop 224, convert to `[1,T,3,H,W]`, normalize to `[-1,1]`, and reproduce SlowFastSign's temporal left/right boundary padding from `model.conv1d.kernel_size`.

- [x] **Step 3: Implement external-source loading**

Validate the checkout layout, import `slr_network_multi.SLRModel` with the official root first on `sys.path`, construct the CSL-Daily R101 SlowFast model without ImageNet/AVA initialization, strictly load `model_state_dict`, and move it to the requested device.

- [x] **Step 4: Capture the fused temporal feature and logits**

Attach a pre-hook to `classifier[0]`, run inference, slice both tensors by `feat_len`, require a 1024-dimensional feature and teacher vocabulary-sized logits, then remap logits into the 2005-class student space.

- [x] **Step 5: Run adapter tests and confirm GREEN**

Run:

```powershell
& 'E:\python\python.exe' -m pytest tests/test_slowfastsign_teacher.py -q
```

### Task 3: Implement immutable extraction

**Files:**
- Create: `scripts/feature_extraction/extract_slowfastsign_teacher_features.py`

- [x] **Step 1: Add a testable CLI and sample selection**

Expose teacher checkout/checkpoint/gloss dictionary, student vocabulary/global index/video directory, cache root, subset, device, precision, resize/crop size, and optional limit.

- [x] **Step 2: Write features and logits atomically**

Create a fresh cache, extract every selected sample, validate finiteness and dimensions, write `features/<id>.npy` and `logits/<id>.npy`, and refuse reuse of an existing output root.

- [x] **Step 3: Finalize provenance**

Record checkpoint and vocabulary hashes, official source commit when available, exact preprocessing, class mapping, output dtype/shape, command, sample IDs, and complete status in `manifest.json`.

- [x] **Step 4: Run extraction tests and confirm GREEN**

Run:

```powershell
& 'E:\python\python.exe' -m pytest tests/test_extract_slowfastsign_teacher.py -q
```

### Task 4: Implement full-dev quality validation

**Files:**
- Create: `scripts/evaluation/validate_slowfastsign_teacher_cache.py`

- [x] **Step 1: Validate cache integrity and tensor contract**

Require a complete all-split manifest, matching checkpoint/vocabulary hashes, every dev sample, finite `[T,2005]` logits, finite `[T,1024]` features, and equal time lengths.

- [x] **Step 2: Decode and measure WER**

Run greedy and prefix-beam CTC decoding with blank 2004 against `global_index.json` gloss IDs, aggregate edit counts over the full dev split, and compare the configured quality thresholds.

- [x] **Step 3: Write the fail-closed quality gate**

Write `quality_gate.json` only after validation completes, bind it to the manifest SHA256, mark pass/fail explicitly, and return a non-zero exit code on failure.

- [x] **Step 4: Run validator tests and confirm GREEN**

Run:

```powershell
& 'E:\python\python.exe' -m pytest tests/test_validate_slowfastsign_teacher_cache.py -q
```

### Task 5: Document setup, extraction, validation, and training

**Files:**
- Create: `docs/slowfastsign-teacher.md`

- [x] **Step 1: Document external dependencies and pinned source**

Include official repository/weights links, the known Python/PyTorch compatibility requirement, expected checkpoint/gloss paths, and source checkout commands.

- [x] **Step 2: Document dry-run and full extraction commands**

Give copy-paste PowerShell commands for one-sample smoke extraction, complete all-split feature/logit extraction, full-dev validation, and student KD training with the validated cache.

- [x] **Step 3: Run focused and regression verification**

Run:

```powershell
& 'E:\python\python.exe' -m pytest tests/test_slowfastsign_teacher.py tests/test_extract_slowfastsign_teacher.py tests/test_validate_slowfastsign_teacher_cache.py tests/test_teacher_cache.py tests/test_ctc_decoder.py -q
& 'E:\python\python.exe' scripts/feature_extraction/extract_slowfastsign_teacher_features.py --help
& 'E:\python\python.exe' scripts/evaluation/validate_slowfastsign_teacher_cache.py --help
```

Expected: all selected tests pass and both CLIs display help without importing the external teacher checkout.
