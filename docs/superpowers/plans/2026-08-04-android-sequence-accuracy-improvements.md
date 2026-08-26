# Android Sequence Accuracy Improvements Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Preserve complete signing sessions, present provisional translations as a stable committed prefix plus a visibly tentative suffix, and normalize timestamped mobile landmarks to CSL-Daily's 30 FPS time scale.

**Architecture:** `HolisticSequenceBuffer` keeps every resampled frame until endpoint detection while retaining the 64/128/160 provisional schedule. A pure `TemporalFrameResampler` converts irregular MediaPipe timestamps to 30 FPS using linear interpolation and resets across gaps longer than 500 ms, which still bridges one normal model-inference pause. A pure `StableTranslationPrefix` separates immutable two-observation prefixes from the latest tentative suffix; Compose renders the suffix with secondary emphasis and the final decode remains authoritative.

**Tech Stack:** Kotlin, JUnit 4, Jetpack Compose, MediaPipe Tasks Vision, PyTorch Android Lite.

---

### Task 1: Preserve the complete signing session

**Files:**
- Modify: `android/app/src/test/java/com/example/srt_app/ml/HolisticSequenceBufferTest.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ml/HolisticSequenceBuffer.kt`

- [x] **Step 1: Add failing tests** that add more than 160 frames and assert both the first and last frames remain in the final channel-first tensor.
- [x] **Step 2: Run `HolisticSequenceBufferTest`** and verify the existing sliding-window implementation fails because it removes the first frame.
- [x] **Step 3: Remove frame eviction** while retaining provisional milestones at 64, 128, and 160:

```kotlin
frames.addLast(smoothed)
receivedFrames += 1
val shouldDecode = receivedFrames == targetFrames ||
    receivedFrames == secondMilestone || receivedFrames == finalMilestone
```

- [x] **Step 4: Run the focused test** and verify complete-session snapshots and existing minimum-frame behavior pass.

### Task 2: Commit only stable provisional prefixes

**Files:**
- Create: `android/app/src/test/java/com/example/srt_app/ml/StableTranslationPrefixTest.kt`
- Create: `android/app/src/main/java/com/example/srt_app/ml/StableTranslationPrefix.kt`
- Modify: `android/app/src/test/java/com/example/srt_app/ui/TranslatorUiModelTest.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ui/TranslatorUiModel.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ui/SRTScreen.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/MainActivity.kt`

- [x] **Step 1: Add failing prefix tests** for first-result candidate display, two-observation longest-common-prefix commitment, non-regression on conflict, and reset.
- [x] **Step 2: Run the focused prefix test** and verify compilation fails because the tracker does not exist.
- [x] **Step 3: Implement `StableTranslationPrefix.observe(text)`** returning normalized `committedText` and `candidateText`; only a common prefix seen in consecutive provisional decodes can extend the committed portion.
- [x] **Step 4: Add failing UI-model tests** proving candidate-only output counts as a result and whitespace is normalized.
- [x] **Step 5: Extend the UI model and Compose panel** to render committed text normally and the tentative suffix using `onSurfaceVariant`.
- [x] **Step 6: Integrate the tracker in `MainActivity`**; reset it at the start of each signing session, use it only for provisional results, and let the endpoint decode replace the full text authoritatively.
- [x] **Step 7: Run focused model/UI tests** and verify they pass.

### Task 3: Resample landmark time to CSL-Daily 30 FPS

**Files:**
- Create: `android/app/src/test/java/com/example/srt_app/ml/TemporalFrameResamplerTest.kt`
- Create: `android/app/src/main/java/com/example/srt_app/ml/TemporalFrameResampler.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ml/HolisticLandmarkerHelper.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/MainActivity.kt`

- [x] **Step 1: Add failing tests** for 15-to-30 FPS interpolation, out-of-order timestamp rejection, large-gap reset, and explicit reset between sessions.
- [x] **Step 2: Run the focused test** and verify compilation fails because the resampler does not exist.
- [x] **Step 3: Implement timestamp interpolation** with a 30 FPS target, double-precision sampling clock, copied frame ownership, a 500 ms default gap tolerance, and configurable earlier reset.
- [x] **Step 4: Expose each hand-result timestamp** in `HolisticLandmarkerHelper.ResultBundle` and pass resampled frames into `HolisticSequenceBuffer`.
- [x] **Step 5: Reset the resampler on endpoint detection and when a new session starts** so interpolation never crosses sentence boundaries.
- [x] **Step 6: Run all focused tests** and verify schedule, prefix, UI, and resampling behavior passes.

### Task 4: Verify and package

**Files:**
- Build: `android/app/build/outputs/apk/debug/app-debug.apk`

- [x] **Step 1: Run `:app:testDebugUnitTest :app:assembleDebug --rerun-tasks`** and require zero test failures and a successful build.
- [x] **Step 2: Run `git diff --check`** and inspect the latency/sequence files for accidental edits.
- [x] **Step 3: Verify the APK contains the CSL-Daily model and vocabulary**, then record size and SHA-256.
- [x] **Step 4: Report that accuracy and P50/P95 still require a connected device and a mobile capture set.**
