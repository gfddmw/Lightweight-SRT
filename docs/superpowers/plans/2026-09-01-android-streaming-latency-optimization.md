# Android Streaming Latency Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce live-camera time-to-first-result and prevent model inference from stalling landmark collection without changing recognition weights.

**Architecture:** Keep CameraX and MediaPipe running independently from PyTorch inference. Use an activity latch to switch accepted camera cadence between 5 FPS idle and 15 FPS while hands are present, emit model prefixes from 32 frames onward every 16 frames, and coalesce inference requests with final requests taking priority.

**Tech Stack:** Kotlin, Android CameraX, MediaPipe Tasks, coroutines, JUnit, Gradle.

---

### Task 1: Adaptive camera cadence

**Files:**
- Modify: `android/app/src/main/java/com/example/srt_app/camera/FrameRateGate.kt`
- Modify: `android/app/src/test/java/com/example/srt_app/camera/FrameRateGateTest.kt`
- Create: `android/app/src/main/java/com/example/srt_app/ml/HandActivityLatch.kt`
- Create: `android/app/src/test/java/com/example/srt_app/ml/HandActivityLatchTest.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ml/HolisticLandmarkerHelper.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/camera/SignFrameAnalyzer.kt`

- [ ] Add a failing test proving `FrameRateGate(activeFramesPerSecond = 15.0, idleFramesPerSecond = 5.0)` accepts idle frames at 200 ms intervals and immediately accepts the first frame after switching active.
- [ ] Add a failing test proving `HandActivityLatch(activeHoldMs = 800)` stays active through a short dropout and expires after 800 ms.
- [ ] Run the focused JUnit classes and confirm they fail because the adaptive constructor and latch do not exist.
- [ ] Implement `shouldProcess(timestampNs, active)` with a cadence reset when activity changes, and implement `observe(timestampMs, handsObserved)` plus `isActive(timestampMs)`.
- [ ] Wire the latch to raw hand observations and make `SignFrameAnalyzer` use activity rather than inference-busy state.
- [ ] Re-run the focused tests and require zero failures.

### Task 2: Early incremental prefix inference

**Files:**
- Modify: `android/app/src/main/java/com/example/srt_app/ml/HolisticSequenceBuffer.kt`
- Modify: `android/app/src/test/java/com/example/srt_app/ml/HolisticSequenceBufferTest.kt`

- [ ] Change the default-schedule test to require provisional snapshots at `32, 48, 64, 80, 96, 112, 128, 144, 160` frames.
- [ ] Add a test with `targetFrames=3`, `inferenceStride=2`, `maximumFrames=8` requiring `3, 5, 7, 8`, including the non-aligned final milestone.
- [ ] Run the focused JUnit class and confirm the new expectations fail against the old three-milestone implementation.
- [ ] Set defaults to `targetFrames=32`, `inferenceStride=16`, and emit every stride plus the configured maximum.
- [ ] Re-run the focused tests and require zero failures.

### Task 3: Latest-wins inference coalescing

**Files:**
- Create: `android/app/src/main/java/com/example/srt_app/ml/InferenceRequestScheduler.kt`
- Create: `android/app/src/test/java/com/example/srt_app/ml/InferenceRequestSchedulerTest.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/MainActivity.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/camera/SignFrameAnalyzer.kt`

- [ ] Write failing tests requiring an idle submission to dispatch immediately, busy provisional submissions to collapse to the newest input, a final submission to replace pending provisional work, and active provisional work to be promotable to final when no newer final snapshot exists.
- [ ] Run the focused JUnit class and confirm compilation fails because `InferenceRequestScheduler` is absent.
- [ ] Implement `submit`, `promoteActiveToFinal`, `activeShouldBeFinal`, and `complete`, with final requests taking priority over provisional requests.
- [ ] Replace `pendingFinalInput`/`finalizeActiveInference` branching in `MainActivity` with the scheduler and remove inference-busy gating from `SignFrameAnalyzer`.
- [ ] Re-run scheduler, sequence-buffer, camera, and presentation-policy tests.

### Task 4: Verification

**Files:**
- No production changes.

- [ ] Run `android\\gradlew.bat -p android :app:testDebugUnitTest` and require zero failed tests.
- [ ] Run `android\\gradlew.bat -p android :app:assembleDebug` and require exit code 0.
- [ ] Run `git diff --check` and inspect only the files named in this plan.
- [ ] If an authorized Android device is connected, collect `SRTPerf` logs for time-to-first-result; otherwise report that device latency remains to be measured.

## Self-Review

- Spec coverage: capture/inference decoupling, early prefixes, coalescing, and dynamic frame cadence are covered.
- Accuracy safety: minimum input remains 32 frames, final inference still receives the complete sequence, and no model/decoder parameters change.
- Device safety: MediaPipe remains on CPU; GPU migration is deferred because the current create/call thread ownership violates the GPU delegate requirement.
- Git safety: commits are deferred because the checkout contains extensive user-owned uncommitted work.
