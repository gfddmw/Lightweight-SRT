# SlowFastSign Official CSL-Daily Preprocessing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the non-equivalent MP4 preprocessing path with the official CSL-Daily `frames_256x256` evaluation contract, validate a dev-only cache first, and permit full extraction only from that explicit frame source.

**Architecture:** Keep model loading, temporal padding, fused-feature capture, and vocabulary remapping unchanged. Add a strict frame-directory reader that requires one `256x256` image sequence per sample, applies the upstream CSL-Daily top crop, resize, center crop, and normalization, then records the complete input contract in the immutable cache manifest. Extend the quality gate to evaluate either a complete dev cache or an all-split cache while leaving student training restricted to a passed all-split cache.

**Tech Stack:** Python 3.11, PyTorch, OpenCV, NumPy, argparse, unittest/pytest.

---

### Task 1: Lock the official preprocessing contract

**Files:**
- Modify: `tests/test_slowfastsign_teacher.py`
- Modify: `src/common/slowfastsign_teacher.py`

- [x] **Step 1: Write failing preprocessing tests**

Add tests requiring `(x / 255 - 0.45) / 0.225`, removal of the configured top rows before resize, strict `frames_256x256` dimensions, deterministic filename ordering, and failure on an empty sample directory.

- [x] **Step 2: Run the tests and verify RED**

Run:

```powershell
& 'E:\python\python.exe' -m pytest tests/test_slowfastsign_teacher.py -q
```

Expected: failures showing the old `[-1,1]` normalization and missing frame-directory reader.

- [x] **Step 3: Implement the minimal official reader**

Implement `preprocess_rgb_frames()` with the official crop/resize/normalization order and add `read_preprocessed_frame_directory()` for sorted image sequences. Refactor inference through a shared tensor extraction method and expose `extract_frame_directory()`.

- [x] **Step 4: Run the focused tests and verify GREEN**

Run the Task 1 pytest command and require all tests to pass.

### Task 2: Make official frames the extraction input

**Files:**
- Modify: `tests/test_extract_slowfastsign_teacher.py`
- Modify: `scripts/feature_extraction/extract_slowfastsign_teacher_features.py`

- [x] **Step 1: Write failing CLI and manifest tests**

Require `--frames-dir`, reject a missing frame root before cache creation, record `official-csl-daily-frames-256x256`, top crop `40`, and normalization `(x/255-0.45)/0.225` in `manifest.json`.

- [x] **Step 2: Run the tests and verify RED**

```powershell
& 'E:\python\python.exe' -m pytest tests/test_extract_slowfastsign_teacher.py -q
```

Expected: failures because the CLI still exposes `--video-dir` and the manifest records MP4 preprocessing.

- [x] **Step 3: Implement the frame input path**

Replace extraction-time MP4 lookup with `<frames-dir>/<sample-id>/*.{jpg,jpeg,png}`, validate all static inputs before creating the cache root, pass `top_crop_rows` to the teacher adapter, and write the exact source path and preprocessing contract to the manifest.

- [x] **Step 4: Run the extraction tests and verify GREEN**

Run the Task 2 pytest command and require all tests to pass.

### Task 3: Validate dev before all-split extraction

**Files:**
- Modify: `tests/test_validate_slowfastsign_teacher_cache.py`
- Modify: `scripts/evaluation/validate_slowfastsign_teacher_cache.py`

- [x] **Step 1: Write a failing dev-cache gate test**

Create a complete `subset=dev` fixture containing every dev ID and require evaluation to succeed while recording `cache_subset=dev` and `training_eligible=false`.

- [x] **Step 2: Run the test and verify RED**

```powershell
& 'E:\python\python.exe' -m pytest tests/test_validate_slowfastsign_teacher_cache.py -q
```

Expected: failure from the current `subset=all` requirement.

- [x] **Step 3: Implement dev/all quality-gate scope**

Allow complete, unlimited `dev` or `all` caches to run the full-dev gate. Keep training restricted to `subset=all`, and require SlowFastSign training caches to carry the official preprocessing contract plus `training_eligible=true`.

- [x] **Step 4: Run quality-gate tests and verify GREEN**

Run the Task 3 pytest command and require all tests to pass.

### Task 4: Documentation and verification

**Files:**
- Modify: `docs/slowfastsign-teacher.md`

- [x] **Step 1: Document official frame preparation and commands**

Document the required directory shape, a one-sample smoke command, a new immutable dev cache, the dev quality command, and the subsequent all-split extraction command. Explicitly mark the old MP4 cache invalid for training.

- [x] **Step 2: Run focused regression tests**

```powershell
& 'E:\python\python.exe' -m pytest tests/test_slowfastsign_teacher.py tests/test_extract_slowfastsign_teacher.py tests/test_validate_slowfastsign_teacher_cache.py tests/test_teacher_cache.py tests/test_ctc_decoder.py -q
```

Expected: all selected tests pass.

- [x] **Step 3: Run CLI checks**

```powershell
& 'E:\python\python.exe' scripts/feature_extraction/extract_slowfastsign_teacher_features.py --help
& 'E:\python\python.exe' scripts/evaluation/validate_slowfastsign_teacher_cache.py --help
```

Expected: both commands exit successfully and show the official frame-source options.

- [ ] **Step 4: Run an official-frame smoke extraction when data exists**

Use a fresh output root and `--limit 1`. If the official frame root is absent, stop before cache creation and report the exact missing path; do not fall back to MP4.

Blocked on this machine: `data/CSL-Daily/sentence/frames_256x256` is absent. The fail-closed probe exited before creating its output root.
