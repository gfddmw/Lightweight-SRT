# Android Live Latency Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce time-to-first CSL-Daily translation and camera-analysis jank while retaining timestamp-consistent holistic77 inputs.

**Architecture:** A pure sequence scheduler emits provisional updates at 64/128/160 frames and a non-duplicate final update when signing ends. MediaPipe Tasks run in LIVE_STREAM mode behind a timestamp aggregator: hands define whether a frame is accepted, while pose and face results are matched only to the same timestamp or reused from older completed frames. CameraX supplies a bounded analysis resolution and MediaPipe rotation/mirroring options replace transformed Bitmap allocation.

**Tech Stack:** Kotlin, CameraX 1.4, MediaPipe Tasks Vision 0.10.14, JUnit 4, PyTorch Android Lite.

---

### Task 1: Progressive continuous-sequence scheduling

**Files:**
- Modify: `android/app/src/main/java/com/example/srt_app/ml/HolisticSequenceBuffer.kt`
- Modify: `android/app/src/test/java/com/example/srt_app/ml/HolisticSequenceBufferTest.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/MainActivity.kt`

- [x] **Step 1: Write failing tests** asserting default provisional schedules at frames 64, 128, and 160, no output below 32 frames, and a changed sequence produces a final snapshot.
- [x] **Step 2: Run the focused sequence-buffer test** and confirm the existing 96/160 behavior fails the new expectation.
- [x] **Step 3: Implement the 64/128/160 progressive schedule** without changing the 32-frame minimum or 160-frame bounded buffer.
- [x] **Step 4: Add provisional/final translation intent** so provisional UI output requires stronger confidence while final output is committed normally.
- [x] **Step 5: Run focused tests** and confirm all sequence-buffer and UI-policy cases pass.

### Task 2: Timestamp-safe MediaPipe LIVE_STREAM aggregation

**Files:**
- Create: `android/app/src/main/java/com/example/srt_app/ml/HolisticResultCoordinator.kt`
- Create: `android/app/src/test/java/com/example/srt_app/ml/HolisticResultCoordinatorTest.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ml/HolisticLandmarkerHelper.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/camera/SignFrameAnalyzer.kt`

- [x] **Step 1: Write failing coordinator tests** for same-timestamp aggregation, stale-result rejection, sparse pose/face reuse, and single delivery.
- [x] **Step 2: Run the focused coordinator test** and confirm compilation fails because the coordinator does not exist.
- [x] **Step 3: Implement a pure synchronized timestamp coordinator** with bounded pending-frame state and cached completed pose/face landmarks.
- [x] **Step 4: Switch the three MediaPipe tasks to LIVE_STREAM and result listeners**, submitting hands every accepted frame and pose/face according to the sparse schedule.
- [x] **Step 5: Ensure each ImageProxy is closed immediately after submission preparation** and stale callbacks cannot produce mixed-time frames.
- [x] **Step 6: Run focused coordinator and scheduler tests** and confirm they pass.

### Task 3: Remove transformed-Bitmap allocation and bound camera analysis size

**Files:**
- Modify: `android/app/src/main/java/com/example/srt_app/ml/HolisticLandmarkerHelper.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/MainActivity.kt`

- [x] **Step 1: Add or extend pure tests** for rotation and front-camera image-processing options where feasible without Android instrumentation.
- [x] **Step 2: Pass rotation/mirroring through MediaPipe ImageProcessingOptions** and delete Matrix/Bitmap.createBitmap transformation.
- [x] **Step 3: Configure CameraX analysis for 640x480 with KEEP_ONLY_LATEST**, retaining RGBA because MediaPipe FaceLandmarker accepts ARGB_8888 input.
- [x] **Step 4: Throttle detailed performance logs in non-debug builds or to periodic samples** while keeping translation timings.
- [x] **Step 5: Compile the Android debug variant** to verify MediaPipe and CameraX API compatibility.

### Task 4: Verification and APK

**Files:**
- Verify: `android/app/src/test/java/com/example/srt_app/ml/*Test.kt`
- Build: `android/app/build/outputs/apk/debug/app-debug.apk`

- [x] **Step 1: Run all Android unit tests** and record tests/failures/errors.
- [x] **Step 2: Run `assembleDebug`** and confirm a fresh APK is produced.
- [x] **Step 3: Run `git diff --check`** and inspect only the latency-related diff for accidental changes.
- [x] **Step 4: Verify the APK assets and compute size/SHA-256** for handoff.
- [x] **Step 5: Report that real-device P50/P95 still requires a connected Android device** and provide the `SRTPerf` command.
