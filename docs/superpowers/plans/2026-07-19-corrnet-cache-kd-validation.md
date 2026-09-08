# CorrNet Cache and KD Validation Implementation Plan

> **For Codex:** Execute this plan in the current dirty workspace because the existing uncommitted KD fixes are required inputs. Do not stash, reset, or commit user changes.

**Goal:** Replace the unsafe teacher-cache workflow with a fail-closed, auditable cache pipeline, validate CorrNet cache fidelity and dev quality, then gate low-weight non-blank KD experiments across three seeds.

**Architecture:** Add a small cache utility module for freshness, provenance, strict checkpoint loading, cache comparison, and CTC decoding. Replace the legacy extractor entry point with a safe CLI that creates one immutable cache root and manifest. Add a validator that compares online and cached logits before scoring complete dev. Make KD ignore teacher blank by default, allow training to point at the validated cache, and add a PowerShell matrix runner that refuses to start before the gate passes.

**Tech Stack:** Python, PyTorch, NumPy, OpenCV, unittest, PowerShell.

---

### Task 1: Define safety and KD behavior with failing tests

**Files:**
- Create: `tests/test_teacher_cache.py`
- Modify: `tests/test_logit_loss.py`

1. Test that an existing cache root is rejected, even when empty.
2. Test strict checkpoint loading rejects missing/unexpected keys.
3. Test provenance includes checkpoint SHA256, code commit/branch, preprocessing, and output branch.
4. Test online/cache comparison fails outside tolerance.
5. Test prefix-beam CTC decoding on a small synthetic example.
6. Test that KD is invariant to teacher blank logits when blank exclusion is enabled.
7. Run tests and confirm the new cases fail for the expected missing behavior.

### Task 2: Implement fail-closed cache utilities and extraction

**Files:**
- Create: `src/common/teacher_cache.py`
- Rewrite: `scripts/feature_extraction/extract_smkd_teacher_features.py`

1. Create a cache root atomically and reject every pre-existing path.
2. Require checkpoint existence and use `load_state_dict(..., strict=True)`.
3. Capture checkpoint SHA256, git commit, git branch, preprocessing parameters, output branch, CLI, split, and sample list in `manifest.json`.
4. Remove all skip/reuse logic; use atomic `.npy` replacement and mark manifest complete only after all requested samples are written.
5. Support `--subset`, `--limit`, and deterministic ordering for the 30-sample pilot and full extraction.
6. Run cache utility tests.

### Task 3: Implement online/cache and dev quality gates

**Files:**
- Create: `scripts/evaluation/validate_teacher_cache.py`
- Modify: `src/common/teacher_cache.py`

1. Reload the same checkpoint strictly and recompute the requested samples online.
2. Compare shape, dtype, finite values, max absolute/relative difference, and `allclose` for every pilot sample.
3. Hard-fail the 30-sample gate unless all logits are nearly identical.
4. Compute complete-dev greedy and prefix-beam WER and write `quality_report.json`.
5. Record gate status in the immutable cache manifest via a separate signed-off `quality_gate.json` artifact.
6. Unit-test decoders and comparison logic.

### Task 4: Exclude blank from KD and select validated cache

**Files:**
- Modify: `src/student_model/architecture/logit_loss.py`
- Modify: `src/common/datasets/cslt_dataset.py`
- Modify: `src/student_model/train_cslt.py`
- Modify: `tests/test_logit_loss.py`
- Modify: `tests/test_train_cslt.py`

1. Select only mapped gloss classes on both teacher and student sides before temperature softmax; exclude CorrNet blank class 0 by default.
2. Expose an explicit compatibility flag to include blank, but keep exclusion as the default.
3. Let the dataset override teacher feature/logit directories without rewriting the canonical index.
4. Require a passed cache quality gate whenever KD weight is greater than zero.
5. Record seed, KD weight/temperature, blank policy, cache root, and cache manifest hash in training logs/checkpoints.
6. Run focused and full test suites.

### Task 5: Add the gated 3-seed KD matrix

**Files:**
- Create: `scripts/run_kd_multiseed_validation.ps1`
- Create: `documents/KD_CACHE_VALIDATION_WORKFLOW.md`

1. Validate a complete cache and passed quality gate before starting.
2. Refuse to reuse any existing work directory.
3. Run baseline plus KD weights `0.03`, `0.05`, `0.1` at temperature 5 with seeds `42`, `43`, `44` and blank excluded.
4. Keep every run in its own work directory and save an experiment matrix manifest.
5. Document exact pilot, dev, full-cache, and multi-seed commands.

### Task 6: Execute the gates and verify

1. Run all unit tests.
2. Extract 30 dev samples to a brand-new cache root.
3. Run the online/cache comparison and require a hard pass.
4. If the pilot passes, extract/validate complete dev and report greedy/beam WER.
5. Do not launch the training matrix until a complete train cache exists and the quality gate passes.
6. Review `git diff --check`, changed-file diff, manifests, and reports before claiming completion.
