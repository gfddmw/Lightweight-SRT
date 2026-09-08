# Android Front-End Alignment Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Improve Android CSL-Daily accuracy, robustness, latency measurement, and full-test operability without changing or retraining the recognition model.

**Architecture:** Add a causal per-part landmark repairer and camera input frame-rate gate to the production path, then make the prerecorded-video evaluator replay the same optimized schedule. Add evaluation-only raw/model-ready SRTF dumps plus a Python alignment report so Android and desktop 77-point features can be compared numerically. Extend result summaries with task counts and real-time factor, and make long complete-split runs resumable.

**Tech Stack:** Kotlin/JUnit, Android CameraX and MediaPipe Tasks, Python 3/NumPy/pytest, ADB instrumentation, PyTorch Lite.

---

### Task 1: Record the root causes and define performance contracts

**Files:**
- Modify: `tests/evaluation/test_android_eval_bundle.py`
- Modify: `tests/evaluation/test_csl_daily_video_stage_metrics.py`
- Modify: `tests/evaluation/test_run_android_csl_daily_evaluation.py`
- Modify: `android/app/src/test/java/com/example/srt_app/ml/HolisticTaskScheduleTest.kt`

- [ ] **Step 1: Write failing manifest tests**

Add tests that call `prepare_batch(..., pose_interval=3, face_interval=5, dump_features=True)` and require these fields in a video manifest:

```python
assert manifest["pose_interval"] == 3
assert manifest["face_interval"] == 5
assert manifest["dump_features"] is True
```

- [ ] **Step 2: Write failing summary tests**

Add two successful video records containing `video_duration_ms`, `hand_landmarker_frames`, `pose_landmarker_frames`, and `face_landmarker_frames`, then require:

```python
assert summary["real_time_factor"]["mean"] == 2.0
assert summary["pipeline_task_frames"]["pose_landmarker"]["mean"] == 5
```

- [ ] **Step 3: Write a failing optimized schedule test**

Require the default `HolisticTaskSchedule()` to run hands on every accepted frame, pose every third frame, and face every fifth frame.

- [ ] **Step 4: Verify RED**

Run:

```powershell
python -m pytest tests/evaluation/test_android_eval_bundle.py tests/evaluation/test_csl_daily_video_stage_metrics.py tests/evaluation/test_run_android_csl_daily_evaluation.py -q
& $gradle -p android :app:testDebugUnitTest --tests "com.example.srt_app.ml.HolisticTaskScheduleTest"
```

Expected: failures for missing manifest arguments, summary fields, and old `2/3` schedule defaults.

- [ ] **Step 5: Implement the contracts and verify GREEN**

Propagate validated intervals `1..15` and `dump_features` through the Python manifest. Aggregate real-time-factor and task-count distributions. Change schedule defaults to pose `3`, face `5`, leaving explicit constructor values backward-compatible. Re-run the commands and expect zero failures.

### Task 2: Throttle the production camera before bitmap conversion

**Files:**
- Create: `android/app/src/main/java/com/example/srt_app/camera/FrameRateGate.kt`
- Create: `android/app/src/test/java/com/example/srt_app/camera/FrameRateGateTest.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/camera/SignFrameAnalyzer.kt`

- [ ] **Step 1: Write failing frame-rate tests**

Define the desired API and require deterministic 15 FPS selection from 30 FPS timestamps, acceptance after a timestamp reset, and constructor validation:

```kotlin
val gate = FrameRateGate(targetFramesPerSecond = 15.0)
val accepted = listOf(0L, 33_333_333L, 66_666_667L, 100_000_000L)
    .map(gate::shouldProcess)
assertEquals(listOf(true, false, true, false), accepted)
```

- [ ] **Step 2: Verify RED**

Run the focused JUnit class and expect compilation failure because `FrameRateGate` is absent.

- [ ] **Step 3: Implement minimal monotonic gating**

Use `ImageProxy.imageInfo.timestamp` in nanoseconds. Accept the first frame, advance a stable period-based deadline after accepted frames, reject early frames before calling `toBitmap()`, and reset on a backwards timestamp.

- [ ] **Step 4: Verify GREEN**

Run both camera tests and expect all tests to pass.

### Task 3: Repair transient landmark loss causally

**Files:**
- Create: `android/app/src/main/java/com/example/srt_app/ml/CausalHolisticFrameRepairer.kt`
- Create: `android/app/src/test/java/com/example/srt_app/ml/CausalHolisticFrameRepairerTest.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ml/HolisticLandmarkerHelper.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/MainActivity.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ml/evaluation/HolisticEvaluationSession.kt`
- Modify: `android/app/src/test/java/com/example/srt_app/ml/evaluation/HolisticEvaluationSessionTest.kt`

- [ ] **Step 1: Write failing per-part repair tests**

Require four independent ranges (`0..8`, `9..29`, `30..50`, `51..76`) to retain their most recent non-zero values only within configured age limits. Require a missing hand frame at 500 ms to remain usable and one at 900 ms to expire when `handHoldMs=800`.

- [ ] **Step 2: Write a failing endpoint dropout test**

Feed a valid hand sequence followed by a 100 ms missing detection into `HolisticEvaluationSession`; require no immediate segment flush and require a subsequent valid frame to continue the same segment.

- [ ] **Step 3: Verify RED**

Run the two focused JUnit classes and confirm failure because causal repair does not exist and missing hands currently flush immediately.

- [ ] **Step 4: Implement and integrate the repairer**

Return a repaired `HolisticFrame`, a wrist read from repaired hand node 9 or 30, and the raw `observedHands` flag. Use an 800 ms hand hold and 500 ms body/face holds. In production, compute motion from the repaired wrist, let the existing 700 ms endpoint detector finalize a stopped sequence, and reset repair state at a confirmed boundary. Use the same repairer inside endpoint video evaluation.

- [ ] **Step 5: Verify GREEN**

Run all `ml` unit tests and require zero failures.

### Task 4: Export and compare Android/desktop 77-point features

**Files:**
- Modify: `android/app/src/main/java/com/example/srt_app/ml/evaluation/HolisticFeatureFile.kt`
- Modify: `android/app/src/test/java/com/example/srt_app/ml/evaluation/HolisticFeatureFileTest.kt`
- Modify: `android/app/src/androidTest/java/com/example/srt_app/evaluation/CslDailyVideoPipeline.kt`
- Modify: `android/app/src/androidTest/java/com/example/srt_app/evaluation/CslDailyDeviceEvaluationTest.kt`
- Create: `scripts/evaluation/csl_daily_feature_alignment.py`
- Create: `tests/evaluation/test_csl_daily_feature_alignment.py`
- Modify: `scripts/evaluation/run_android_csl_daily_evaluation.py`

- [ ] **Step 1: Write failing SRTF round-trip and alignment tests**

Require `HolisticFeatureFile.write()` to round-trip `[3,T,77]`. In Python, require `read_srtf()` and `compare_feature_pair()` to report frame counts, per-part missing rates, MAE, RMSE, cosine similarity, and a global summary after normalized temporal alignment.

- [ ] **Step 2: Verify RED**

Run the focused Python and Kotlin tests and confirm failures for missing APIs.

- [ ] **Step 3: Capture evaluation-only features**

When `dump_features=true`, retain raw sampled frames before repair and the single model-ready sequence produced by `whole_clip_aligned`. Write `feature_dumps/<index>_raw.srtf` and `<index>_model.srtf` inside the private batch directory and include both relative paths in the result record.

- [ ] **Step 4: Retrieve and summarize dumps on the host**

Add `--feature-alignment-dir`. Require video mode plus `whole_clip_aligned`, retrieve binary dumps before device cleanup, compare them with `--skeleton-dir`, and atomically write `feature_alignment_summary.json`.

- [ ] **Step 5: Verify GREEN**

Run focused tests and confirm the report is deterministic and JSON serializable.

### Task 5: Make complete and phone-capture evaluations actionable

**Files:**
- Modify: `scripts/evaluation/run_android_csl_daily_evaluation.py`
- Modify: `tests/evaluation/test_run_android_csl_daily_evaluation.py`
- Modify: `docs/android-csl-daily-evaluation.md`

- [ ] **Step 1: Write failing resume tests**

Create an incomplete checkpoint containing one record, load it with `--resume`, and require already completed sample IDs to be skipped while preserving their records. Reject a checkpoint whose mode, split, or sequence mode differs.

- [ ] **Step 2: Verify RED**

Run the runner test file and confirm failure because resume support is absent.

- [ ] **Step 3: Implement atomic resume and richer run metadata**

Add `--resume`; load compatible checkpoints, retain completed records in dataset order, and continue batch numbering without overwriting earlier progress. Persist target FPS and pose/face intervals in the host JSON.

- [ ] **Step 4: Document complete Test and phone-capture commands**

Document a complete CSL-Daily Test command using `--limit 0 --batch-size 1 --skip-build --resume`, an alignment diagnostic command, and a custom capture command using `--annotations` and `--video-dir`.

- [ ] **Step 5: Run final verification**

Run:

```powershell
python -m pytest tests/evaluation -q
& $gradle -p android :app:testDebugUnitTest :app:assembleDebug :app:assembleDebugAndroidTest
```

Expected: all tests pass and both APK variants build successfully.

## Self-Review

- Spec coverage: feature alignment, streaming-safe endpoint handling, front-end speed controls, and larger/resumable evaluation are covered; model training and architecture changes are intentionally excluded.
- Safety: feature dumping is opt-in and evaluation-only; production defaults remain CPU-compatible and do not require a risky GPU delegate.
- Compatibility: existing `features`, `video endpoint`, and `whole_clip_aligned` commands continue to work without new mandatory arguments.
- Git: commits are intentionally deferred because the checkout contains unrelated user-owned training and KD changes.
