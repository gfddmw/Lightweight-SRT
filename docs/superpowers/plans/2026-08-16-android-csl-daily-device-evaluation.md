# Android CSL-Daily Device Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add repeatable fixed-feature and original-video CSL-Daily evaluation modes that run the deployed PyTorch Lite model on an Android device and report corpus WER, exact-sentence accuracy, failure rate, and latency.

**Architecture:** A host Python command selects a CSL-Daily split, stages bounded batches into the target app's private storage through ADB, invokes one instrumentation test, retrieves per-sample JSON, and computes corpus metrics. The instrumentation runner supports `features` mode, which reads joint-only holistic77 tensors, and `video` mode, which decodes original videos and executes synchronous MediaPipe Tasks, the production resampler/buffer/endpoint components, the deployed Lite model, and the production CTC decoder. Evaluation-only Android code lives in `androidTest`; portable tensor parsing and session behavior live in focused main-source classes with JVM tests.

**Tech Stack:** Python 3, pytest, NumPy, ADB, AndroidJUnit4, Kotlin, MediaMetadataRetriever, MediaPipe Tasks Vision, PyTorch Android Lite, Gson.

---

### Task 1: Define trustworthy corpus metrics

**Files:**
- Create: `scripts/evaluation/csl_daily_device_metrics.py`
- Create: `tests/evaluation/test_csl_daily_device_metrics.py`

- [ ] **Step 1: Write failing tests** for Levenshtein substitutions/deletions/insertions, corpus-level WER aggregation, exact-sentence accuracy, failures, and latency percentiles.
- [ ] **Step 2: Run** `python -m pytest tests/evaluation/test_csl_daily_device_metrics.py -q` and confirm import failure.
- [ ] **Step 3: Implement** `edit_counts(reference, hypothesis)` and `summarize_device_results(records)`; failed samples count toward failure rate and are excluded from WER denominators rather than silently treated as empty predictions.
- [ ] **Step 4: Re-run** the focused test and confirm it passes.

### Task 2: Define the portable holistic77 feature contract

**Files:**
- Create: `scripts/evaluation/android_eval_bundle.py`
- Create: `tests/evaluation/test_android_eval_bundle.py`
- Create: `android/app/src/main/java/com/example/srt_app/ml/evaluation/HolisticFeatureFile.kt`
- Create: `android/app/src/test/java/com/example/srt_app/ml/evaluation/HolisticFeatureFileTest.kt`

- [ ] **Step 1: Write failing Python tests** that export `[T,77,9]` NumPy skeletons as joint-only little-endian `[3,T,77]` files with magic `SRTF`, version `1`, frame count, and point count.
- [ ] **Step 2: Verify RED** with `python -m pytest tests/evaluation/test_android_eval_bundle.py -q`.
- [ ] **Step 3: Implement** split selection, video/feature path validation, manifest generation, and `.srtf` serialization.
- [ ] **Step 4: Write failing Kotlin tests** for valid parsing and rejection of wrong magic, point count, truncated payload, and trailing bytes.
- [ ] **Step 5: Verify RED** with the focused Gradle unit test.
- [ ] **Step 6: Implement** `HolisticFeatureFile.read(InputStream): FloatArray` plus frame metadata and verify both Python and Kotlin tests GREEN.

### Task 3: Reuse sequence-boundary behavior during offline evaluation

**Files:**
- Create: `android/app/src/main/java/com/example/srt_app/ml/evaluation/HolisticEvaluationSession.kt`
- Create: `android/app/src/test/java/com/example/srt_app/ml/evaluation/HolisticEvaluationSessionTest.kt`

- [ ] **Step 1: Write failing tests** showing that timestamped hand frames pass through `TemporalFrameResampler`, endpoint events emit complete channel-first tensors, hand disappearance flushes, and end-of-file forces a final flush.
- [ ] **Step 2: Verify RED** with the focused Gradle unit test.
- [ ] **Step 3: Implement** the minimal state machine using `TemporalFrameResampler`, `HolisticSequenceBuffer`, and `GestureEndpointDetector`, including the same wrist-motion definition and locked-until-motion-resumes behavior as `MainActivity`.
- [ ] **Step 4: Re-run the focused test and full Android JVM suite GREEN.**

### Task 4: Run fixed features and original videos on Android

**Files:**
- Create: `android/app/src/androidTest/java/com/example/srt_app/evaluation/CslDailyDeviceEvaluationTest.kt`
- Create: `android/app/src/androidTest/java/com/example/srt_app/evaluation/CslDailyVideoPipeline.kt`

- [ ] **Step 1: Add compile-time instrumentation fixtures** defining the manifest/result JSON contract and argument validation.
- [ ] **Step 2: Implement `features` mode** by loading `.srtf`, calling `LightweightTranslator.translate`, and recording text, token IDs, confidence, inference latency, and errors per sample.
- [ ] **Step 3: Implement `video` mode** with `MediaMetadataRetriever`, source timestamps, synchronous MediaPipe hand/pose/face Tasks in `VIDEO` mode, production 77-point assembly/task scheduling, `HolisticEvaluationSession`, forced EOF flush, Lite inference, and ordered concatenation of decoded segments.
- [ ] **Step 4: Write results atomically** to the target app's private output path after every sample so interrupted evaluations retain progress.
- [ ] **Step 5: Run** `compileDebugAndroidTestKotlin` and fix all API/visibility issues.

### Task 5: Add the host ADB orchestrator and usage documentation

**Files:**
- Create: `scripts/evaluation/run_android_csl_daily_evaluation.py`
- Create: `tests/evaluation/test_run_android_csl_daily_evaluation.py`
- Create: `docs/android-csl-daily-evaluation.md`

- [ ] **Step 1: Write failing tests** for ADB resolution, safe private-path staging, bounded batching, instrumentation command construction, result merging, and missing-device diagnostics.
- [ ] **Step 2: Verify RED** with the focused pytest file.
- [ ] **Step 3: Implement the CLI** with `--mode {features,video}`, `--split {dev,test}`, `--limit`, `--batch-size`, `--device`, dataset paths, `--skip-build`, output JSON, and optional retained staging files.
- [ ] **Step 4: Document exact smoke/full commands**, metric definitions, the distinction between feature parity and full software-pipeline evaluation, and the remaining camera-domain limitation.
- [ ] **Step 5: Re-run all new Python tests GREEN.**

### Task 6: Verify the complete mechanism

**Files:**
- Verify all files above.

- [ ] **Step 1: Run** `python -m pytest tests/evaluation tests/deploy -q`.
- [ ] **Step 2: Run** the complete Android JVM unit suite.
- [ ] **Step 3: Run** `compileDebugAndroidTestKotlin` and `assembleDebug assembleDebugAndroidTest`.
- [ ] **Step 4: If a device is attached, run one feature and one video smoke sample; otherwise report the exact missing-device limitation without claiming on-device execution.**
- [ ] **Step 5: Review the final diff to ensure no existing user changes were overwritten and no dataset/model binaries were added.**
