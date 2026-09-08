# HandLandmarker Detection Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Improve Android hand landmark observation density and continuity while retaining the validated Pose/Face 3/5 schedule and deferring model fine-tuning.

**Architecture:** Extract MediaPipe handedness assignment into a pure Kotlin component shared by live inference and prerecorded evaluation, resolve duplicate handedness labels by horizontal position instead of overwriting a hand, and expose a hand-only confidence control for repeatable A/B tests. Extend evaluation records with left/right/two-hand/conflict frame counts so threshold changes are accepted only when they improve measured hand evidence and WER.

**Tech Stack:** Kotlin/JUnit, Android MediaPipe Tasks, Python/pytest, ADB instrumentation.

---

### Task 1: Preserve both hands when handedness labels conflict

**Files:**
- Create: `android/app/src/main/java/com/example/srt_app/ml/HandLandmarkAssignment.kt`
- Create: `android/app/src/test/java/com/example/srt_app/ml/HandLandmarkAssignmentTest.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ml/HolisticLandmarkerHelper.kt`
- Modify: `android/app/src/androidTest/java/com/example/srt_app/evaluation/CslDailyVideoPipeline.kt`

- [ ] Write failing tests for normal labels, mirrored labels, one hand, and two candidates with the same label.
- [ ] Run the focused JUnit test and confirm the desired assignment API is missing.
- [ ] Implement assignment using labels when they disagree and mean X ordering when they conflict; smaller image X maps to signer right for unmirrored evaluation input.
- [ ] Replace both duplicated `splitHands` implementations with the shared assignment.
- [ ] Re-run focused and existing handedness tests.

### Task 2: Add hand-specific confidence and observation metrics

**Files:**
- Modify: `tests/evaluation/test_android_eval_bundle.py`
- Modify: `tests/evaluation/test_csl_daily_video_stage_metrics.py`
- Modify: `tests/evaluation/test_run_android_csl_daily_evaluation.py`
- Modify: `scripts/evaluation/android_eval_bundle.py`
- Modify: `scripts/evaluation/csl_daily_device_metrics.py`
- Modify: `scripts/evaluation/run_android_csl_daily_evaluation.py`
- Modify: `android/app/src/androidTest/java/com/example/srt_app/evaluation/CslDailyDeviceEvaluationTest.kt`
- Modify: `android/app/src/androidTest/java/com/example/srt_app/evaluation/CslDailyVideoPipeline.kt`

- [ ] Write failing Python tests requiring `hand_detection_confidence` in the manifest and left/right/two-hand/conflict distributions in the summary.
- [ ] Verify the focused Python tests fail for missing fields.
- [ ] Add `--hand-detection-confidence`, validate `0.1..0.9`, and propagate it only to HandLandmarker detection/presence/tracking thresholds; keep Pose/Face confidence and intervals unchanged.
- [ ] Count raw left-hand, right-hand, simultaneous two-hand, and conflict-resolved frames before missing-value repair.
- [ ] Persist the confidence in checkpoints and require an exact match when resuming.
- [ ] Re-run the focused Python tests and Android test compilation.

### Task 3: Run controlled device A/B and select a default

**Files:**
- Modify only if supported by A/B evidence: `android/app/src/main/java/com/example/srt_app/ml/HolisticLandmarkerHelper.kt`
- Modify: `docs/android-csl-daily-evaluation.md`

- [ ] Build and install the updated debug and instrumentation APKs.
- [ ] Run the same 10 whole-clip-aligned samples at hand confidence `0.50`, `0.40`, and `0.30`, with Pose/Face fixed at 3/5.
- [ ] Compare WER, left/right observed-frame rates, conflict counts, latency, and feature alignment; change the live default only if a lower threshold improves observation density without increasing WER or obvious false-hand frames.
- [ ] Run the selected setting on 100 samples before resuming the complete endpoint evaluation.

### Task 4: Verify and document

**Files:**
- Modify: `docs/android-csl-daily-evaluation.md`

- [ ] Run `python -m pytest tests/evaluation -q`.
- [ ] Run Android unit tests and build both debug APK variants.
- [ ] Run `git diff --check` and document the chosen threshold, evidence, and commands.

## Self-Review

- Scope: Pose/Face remain at 3/5; no recognition-model architecture, weights, training, or decoder changes are included.
- Evidence: duplicate-label loss is fixed deterministically; threshold changes are not promoted without a same-sample A/B.
- Safety: all outputs use new filenames, so the existing 280-record full-test checkpoint remains untouched.
