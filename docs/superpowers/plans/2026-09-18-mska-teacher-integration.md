# MSKA-SLR Teacher Integration Plan

> **Scope:** Integrate and validate the teacher cache only. Do not start student training until both branch caches pass the full Dev WER and exact temporal-alignment gates.

## Goal

Add a fail-closed adapter for the official MSKA-SLR CSL-Daily checkpoint that extracts:

- a hand posterior formed from the official left and right heads;
- the official fused-head logits;
- fused 512-dimensional temporal features for cache-contract compatibility.

Each branch is written as an independent standard teacher cache so the existing student training command can select either `hand/` or `fused/` without training-code changes.

## Contracts

- Official input is HRNet keypoints shaped `[T, 133, 3]` from the MSKA CSL-Daily pickle files.
- Official spatial preprocessing is preserved: `x/512`, `(512-y)/512`, then map xy to `[-1, 1]`; confidence is unchanged.
- Student logits are `[ceil(T/4), 2005]`, blank ID `2004`.
- MSKA IDs are remapped by gloss text; teacher silence/blank ID `0` maps to student blank `2004`.
- Left/right hand logits are combined as the mean posterior in log space. The fused branch uses the official fused-head raw logits.
- Inputs are right-padded by last-frame replication to a multiple of four. Sequences over 400 frames are split into aligned chunks of at most 400 frames and concatenated. This preserves exact `ceil(T/4)` output length while respecting MSKA positional-encoding limits.
- A cache is training eligible only if it covers all splits, passes the full Dev WER threshold, has valid hashes/tensors, and has zero temporal mismatches against the student skeletons.

## Task 1: Pure adapter contract (TDD)

Files:

- Add `tests/test_mska_teacher.py`
- Add `src/common/mska_teacher.py`

Steps:

1. Write failing tests for gloss vocabulary loading, blank mapping, student-native remapping, hand posterior fusion, official coordinate normalization, right-padding, chunk construction, and exact expected output length.
2. Run the focused tests and confirm they fail because the adapter is absent.
3. Implement only the pure helpers needed by the tests.
4. Run the focused tests and confirm they pass.

## Task 2: Official model wrapper (TDD)

Files:

- Extend `tests/test_mska_teacher.py`
- Extend `src/common/mska_teacher.py`

Steps:

1. Add tests using a fake official module tree/model to fix checkpoint strictness and returned tensor contracts without requiring the external checkpoint.
2. Implement guarded official-module imports, YAML path normalization, strict `checkpoint['model']` loading, CUDA-only enforcement for the upstream hard-coded `.cuda()` calls, direct backbone/head inference, chunk concatenation, and source commit capture.
3. Verify focused tests.

## Task 3: Dual-cache extraction (TDD)

Files:

- Add `tests/test_extract_mska_teacher.py`
- Add `scripts/feature_extraction/extract_mska_teacher_logits.py`

Steps:

1. Add failing tests for parser defaults, official pickle indexing, fail-before-output behavior, manifests, tensor validation, and `hand/` plus `fused/` cache layout.
2. Implement static asset validation before cache creation.
3. Load official train/dev/test pickle dictionaries and create an exact sample-ID index.
4. Extract both branches in one teacher forward pass; write each as a standard immutable cache.
5. Record checkpoint, source, config, gloss vocabulary, annotation hashes, class map, preprocessing, chunking, and temporal lengths in each manifest.
6. Verify focused tests.

## Task 4: Dev quality and time gate (TDD)

Files:

- Add `tests/test_validate_mska_teacher_cache.py`
- Add `scripts/evaluation/validate_mska_teacher_cache.py`
- Modify `src/common/teacher_cache.py`
- Modify `tests/test_teacher_cache.py`

Steps:

1. Add failing tests for correct WER, exact `ceil(T/4)` validation, mismatch rejection, branch identity, all-split eligibility, and trainer admission.
2. Implement full-Dev greedy and prefix-beam WER validation.
3. Require every Dev tensor time dimension to equal the student length and the manifest per-sample temporal record.
4. Add MSKA-specific preprocessing and quality-gate validation to the shared training-cache validator.
5. Verify focused and existing SlowFast/cache regression tests.

## Task 5: Documentation and verification

Files:

- Add `docs/mska-teacher.md`

Steps:

1. Document required external assets and PowerShell commands for checkout, Dev extraction, both branch gates, all-split extraction, and the later student-training commands.
2. Run syntax compilation and all focused tests.
3. Run the existing teacher-cache and SlowFast regression tests.
4. Inspect the final diff and explicitly report that real Dev WER remains pending until the official MSKA checkpoint/keypoint archives are present locally.
