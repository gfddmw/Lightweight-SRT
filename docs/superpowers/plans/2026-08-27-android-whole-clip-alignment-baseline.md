# Android Whole-Clip Alignment Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an Android video-evaluation baseline that preserves the full clip and applies the computer-side per-part missing-landmark interpolation policy, so its accuracy can be compared with the current endpoint pipeline on the same samples.

**Architecture:** Keep the production `endpoint` behavior as the default. Add a `whole_clip_aligned` evaluation-only sequence mode carried from the Python CLI through the device manifest. The aligned session stores timestamped raw 77-point frames, extends and linearly interpolates missing body/left-hand/right-hand/face parts independently, resamples the repaired sequence to 30 FPS, and emits one channel-first model input without endpoint segmentation or extra sequence-buffer smoothing.

**Tech Stack:** Python 3/pytest, Kotlin/JUnit, Android instrumentation, MediaPipe Tasks, PyTorch Lite.

---

### Task 1: Define the sequence-mode evaluation contract

**Files:**
- Modify: `scripts/evaluation/android_eval_bundle.py`
- Modify: `scripts/evaluation/run_android_csl_daily_evaluation.py`
- Modify: `tests/evaluation/test_android_eval_bundle.py`
- Modify: `tests/evaluation/test_run_android_csl_daily_evaluation.py`

- [ ] Write failing tests requiring `video_sequence_mode=whole_clip_aligned` in video manifests and a CLI choice whose default remains `endpoint`.
- [ ] Run the targeted Python tests and confirm they fail because the new argument and manifest field do not exist.
- [ ] Add the manifest field, CLI option, validation, logging, and batch propagation.
- [ ] Run the targeted Python tests and confirm they pass.

### Task 2: Implement computer-compatible per-part interpolation

**Files:**
- Create: `android/app/src/main/java/com/example/srt_app/ml/evaluation/OfflineAlignedSequenceSession.kt`
- Create: `android/app/src/test/java/com/example/srt_app/ml/evaluation/OfflineAlignedSequenceSessionTest.kt`

- [ ] Write failing Kotlin tests proving leading/trailing extension, linear interpolation of an internal missing part, independence of the four 77-point parts, 30 FPS timestamp resampling, and `[3,T,77]` output layout.
- [ ] Run the targeted Gradle unit test and confirm it fails because the aligned session does not exist.
- [ ] Implement timestamped raw-frame collection, offline-compatible part interpolation over ranges `0:9`, `9:30`, `30:51`, and `51:77`, then reuse `TemporalFrameResampler` and emit channel-first values.
- [ ] Run the targeted Gradle unit test and confirm it passes.

### Task 3: Route Android video evaluation through the selected mode

**Files:**
- Modify: `android/app/src/androidTest/java/com/example/srt_app/evaluation/CslDailyDeviceEvaluationTest.kt`
- Modify: `android/app/src/androidTest/java/com/example/srt_app/evaluation/CslDailyVideoPipeline.kt`
- Modify: `android/app/src/test/java/com/example/srt_app/ml/evaluation/HolisticEvaluationSessionTest.kt`

- [ ] Write or extend tests for exact mode-name validation and aligned whole-clip output behavior.
- [ ] Run tests and confirm the missing routing behavior fails.
- [ ] Pass `video_sequence_mode` into `CslDailyVideoPipeline`; retain current MediaPipe detection and scheduling, but select either `HolisticEvaluationSession` or `OfflineAlignedSequenceSession` for sequence construction.
- [ ] Include the selected mode in progress logs and result metadata so A/B outputs cannot be confused.
- [ ] Run Android unit tests and APK compilation.

### Task 4: Run the controlled A/B baseline

**Files:**
- Produce: `output/android_video_whole_clip_aligned_test_evaluation.json`

- [ ] Install the rebuilt debug and androidTest APKs on device `10AFC42P0A001X0`.
- [ ] Evaluate the same ten test IDs at 15 FPS with `--video-sequence-mode whole_clip_aligned` and `--skip-build`.
- [ ] Compare successful samples, pipeline-inclusive WER, exact sentence accuracy, deletion count, and latency against `output/android_video_test_evaluation.json` and `output/android_features_test_limit10.json`.
- [ ] Classify the main loss source: sequence/endpoint policy if the aligned video baseline improves substantially; MediaPipe feature mismatch if it remains far from feature mode.

### Verification

- [ ] Run all evaluation pytest files; expect zero failures.
- [ ] Run `:app:testDebugUnitTest :app:assembleDebug :app:assembleDebugAndroidTest`; expect `BUILD SUCCESSFUL`.
- [ ] Confirm the real-device output has `complete=true`, ten records, and the requested sequence mode.

Git commits are intentionally omitted because the shared workspace already contains extensive user-owned uncommitted work that this task must preserve.
