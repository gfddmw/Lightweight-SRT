# Android Overlay And Output Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Align MediaPipe hand landmarks with the CameraX preview and ensure a stopped CSL-Daily gesture always reaches a visible final UI state.

**Architecture:** Map rotated MediaPipe normalized coordinates through the same `FILL_CENTER` crop used by `PreviewView`, without applying the current duplicate front-camera mirror. Add a small pure endpoint detector so a stable hand ends a sequence without requiring the hand to leave the frame, and distinguish an empty final decode from an in-progress state. Centralize the deployed model's CSL/Chinese language contract so old ASL preferences are migrated at read time.

**Tech Stack:** Kotlin, Jetpack Compose, CameraX PreviewView, MediaPipe Tasks, PyTorch Android Lite, JUnit 4, Gradle.

---

### Task 1: Correct landmark-to-preview coordinates

**Files:**
- Modify: `android/app/src/main/java/com/example/srt_app/ui/LandmarkDisplayTransform.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ui/SRTScreen.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ml/HolisticLandmarkerHelper.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/MainActivity.kt`
- Modify: `android/app/src/test/java/com/example/srt_app/ui/LandmarkDisplayTransformTest.kt`

- [x] **Step 1: Write failing coordinate tests**

Cover an uncropped preview and a rotated `640x480` input displayed in a portrait `360x800` `FILL_CENTER` viewport. Assert that the center remains centered and an x-coordinate is expanded around the center by the crop, with no second front-camera reflection.

- [x] **Step 2: Run the focused test and verify RED**

Run: `gradle :app:testDebugUnitTest --tests com.example.srt_app.ui.LandmarkDisplayTransformTest --console=plain`

Expected: compilation or assertion failure because crop-aware mapping is not implemented.

- [x] **Step 3: Implement a pure crop-aware mapper**

Use rotated source dimensions and:

```kotlin
val scale = maxOf(viewportWidth / sourceWidth, viewportHeight / sourceHeight)
val offsetX = (viewportWidth - sourceWidth * scale) / 2f
val offsetY = (viewportHeight - sourceHeight * scale) / 2f
return PreviewPoint(x * sourceWidth * scale + offsetX, y * sourceHeight * scale + offsetY)
```

Carry `rotationDegrees` in `ResultBundle`, store the latest input metadata in `MainActivity`, explicitly set `PreviewView.ScaleType.FILL_CENTER`, and use the mapper for every line endpoint and landmark circle.

- [x] **Step 4: Run the focused test and verify GREEN**

Run the Task 1 focused command and expect all tests in the class to pass.

### Task 2: End a stable gesture and surface empty final decodes

**Files:**
- Create: `android/app/src/main/java/com/example/srt_app/ml/GestureEndpointDetector.kt`
- Create: `android/app/src/test/java/com/example/srt_app/ml/GestureEndpointDetectorTest.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ml/LightweightTranslator.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/MainActivity.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ui/TranslatorUiModel.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ui/SRTScreen.kt`
- Modify: `android/app/src/test/java/com/example/srt_app/ui/TranslatorUiModelTest.kt`
- Modify: `android/app/src/main/res/values/strings.xml`
- Modify: `android/app/src/main/res/values-zh/strings.xml`

- [x] **Step 1: Write failing endpoint and no-match UI tests**

Verify the endpoint detector fires only after both 32 buffered frames and 700 ms below the motion threshold, resets on movement, and fires once per stable segment. Verify a nonblank notice maps to a `NoMatch` phase without pretending it is translated text.

- [x] **Step 2: Run focused tests and verify RED**

Run: `gradle :app:testDebugUnitTest --tests '*GestureEndpointDetectorTest' --tests '*TranslatorUiModelTest' --console=plain`

Expected: missing endpoint detector and `NoMatch` API failures.

- [x] **Step 3: Implement endpoint finalization and explicit notice**

Feed wrist velocity, timestamp, and `sequenceBuffer.size` into the detector after each accepted frame. On endpoint, call `finishSequence()`, lock until motion resumes, and reset temporal state. For a final blank result set a localized `no_translation_result` notice instead of silently retaining the placeholder.

- [x] **Step 4: Prevent the model initialization race**

Serialize `initialize()` and let `translate()` wait for/lazily complete initialization when the asynchronous startup load has not finished. Log confidence and whether decoding was blank without logging recognized user text.

- [x] **Step 5: Run focused tests and verify GREEN**

Run the Task 2 focused command and expect all tests to pass.

### Task 3: Match the UI language contract to the deployed model

**Files:**
- Create: `android/app/src/main/java/com/example/srt_app/ml/DeployedModelLanguage.kt`
- Create: `android/app/src/test/java/com/example/srt_app/ml/DeployedModelLanguageTest.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/utils/SettingsManager.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/utils/UserSettings.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ui/SettingsScreen.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ui/SRTScreen.kt`

- [x] **Step 1: Write failing migration tests**

Assert that null, ASL, and arbitrary saved values resolve to `CSL`, and that output language resolves to `zh`, because the bundled CSL-Daily vocabulary renders Chinese glosses.

- [x] **Step 2: Run the focused test and verify RED**

Run: `gradle :app:testDebugUnitTest --tests '*DeployedModelLanguageTest' --console=plain`

Expected: missing language-contract API.

- [x] **Step 3: Implement and apply the language contract**

Expose constants for `CSL` and `zh`; use them in settings flow defaults/migration, update methods, DTO defaults, reset values, translator screen defaults, and single-option settings controls.

- [x] **Step 4: Run the focused test and verify GREEN**

Run the Task 3 focused command and expect all tests to pass.

### Task 4: Verify and package

**Files:**
- Verify: `android/app/build/outputs/apk/debug/app-debug.apk`

- [x] **Step 1: Run all Android unit tests**

Run: `gradle :app:testDebugUnitTest --console=plain`

Expected: all tests pass with zero failures.

- [x] **Step 2: Build the debug APK**

Run: `gradle :app:assembleDebug --console=plain`

Expected: `BUILD SUCCESSFUL` and a non-empty APK.

- [x] **Step 3: Inspect the artifact and repository diff**

Record APK absolute path, size, modification time, and SHA-256. Review only the files in this plan; do not stage or commit because the branch already contains user-owned uncommitted work.

- [x] **Step 4: Report device-verification limitation**

If no ADB device is attached, explicitly state that compile/unit verification passed but physical overlay alignment and model output still require the provided device test sequence.
