# Android Camera ViewPort Overlay Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make MediaPipe hand landmarks align with the CameraX preview on front and rear cameras across device-specific stream crops.

**Architecture:** Bind `Preview`, `ImageAnalysis`, and `ImageCapture` in one CameraX `UseCaseGroup` using `PreviewView.viewPort`, so every stream receives a crop rect for the same sensor field of view. Carry the per-frame analysis crop rect to Compose, map MediaPipe's documented unrotated/uncropped input coordinates through CameraX crop and rotation, and mirror display x only for the front-facing preview.

**Tech Stack:** Kotlin, CameraX 1.4.0, MediaPipe Tasks 0.10.14, Jetpack Compose Canvas, JUnit 4, Gradle 8.13.

---

### Task 1: Reproduce crop and mirror mapping failures

**Files:**
- Modify: `android/app/src/test/java/com/example/srt_app/ui/LandmarkDisplayTransformTest.kt`

- [x] **Step 1: Replace the full-frame approximation tests with crop-aware expectations**

Add a portrait viewport case for a `640x480` analysis buffer rotated 90 degrees whose raw crop rect is `(0, 96)-(640, 384)`. Assert that raw input y values `0.2`, `0.5`, and `0.8` map to viewport x values `360`, `180`, and `0` respectively, because MediaPipe returns unrotated and uncropped input coordinates.

- [x] **Step 2: Add front-camera mirror coverage**

For the same crop, assert that raw point `(0.5, 0.2)` maps to viewport x `0` when `mirrorHorizontally=true`, while its centered display y remains unchanged.

- [x] **Step 3: Run the focused test and verify RED**

Run:

```powershell
gradle :app:testDebugUnitTest --tests com.example.srt_app.ui.LandmarkDisplayTransformTest --console=plain
```

Expected: compilation failure because `landmarkDisplayPoint` does not yet accept crop bounds or mirror state.

### Task 2: Map landmarks through the ImageAnalysis crop rect

**Files:**
- Modify: `android/app/src/main/java/com/example/srt_app/ui/LandmarkDisplayTransform.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ml/HolisticLandmarkerHelper.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/MainActivity.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ui/SRTScreen.kt`

- [x] **Step 1: Implement crop-relative rotated mapping**

Convert each MediaPipe normalized point to raw input pixels, normalize it within `ImageProxy.cropRect`, apply CameraX's clockwise display rotation, optionally apply `1f - x` for the front preview, and scale to the Canvas dimensions.

- [x] **Step 2: Carry per-frame transform metadata**

Copy `cropRect.left/top/right/bottom` before closing the `ImageProxy`, store the values in `FrameMetadata`, expose them through `ResultBundle`, retain them in Compose state, and pass `lensFacing == CameraSelector.LENS_FACING_FRONT` to the overlay.

- [x] **Step 3: Run the focused test and verify GREEN**

Run the Task 1 command and expect every `LandmarkDisplayTransformTest` test to pass.

### Task 3: Make Preview and ImageAnalysis share one ViewPort

**Files:**
- Modify: `android/app/src/main/java/com/example/srt_app/ui/SRTScreen.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/MainActivity.kt`

- [x] **Step 1: Start the camera after PreviewView layout**

Set `PreviewView.ScaleType.FILL_CENTER` and invoke `onStartCamera` from `doOnLayout`, ensuring `PreviewView.viewPort` is non-null and based on the actual rendered size.

- [x] **Step 2: Bind a UseCaseGroup**

Set the same display rotation on all three use cases, add them to a `UseCaseGroup.Builder`, call `setViewPort(previewView.viewPort)`, then bind the group to the selected camera.

- [x] **Step 3: Add diagnostic metadata logging**

Include input dimensions, crop bounds, and rotation in the existing low-frequency `SRTPerf` landmark log so the next device screenshot can be paired with exact transform data without per-frame log spam.

### Task 4: Verify and package

**Files:**
- Verify: `android/app/build/outputs/apk/debug/app-debug.apk`

- [x] **Step 1: Run all Android unit tests**

Run:

```powershell
gradle :app:testDebugUnitTest --rerun-tasks --console=plain
```

Expected: zero failures and zero errors.

- [x] **Step 2: Build the debug APK**

Run:

```powershell
gradle :app:assembleDebug --rerun-tasks --console=plain
```

Expected: `BUILD SUCCESSFUL` and a non-empty `app-debug.apk`.

- [x] **Step 3: Inspect the artifact and diff**

Record APK size, timestamp, SHA-256, branch name, and `git diff --check` for the files in this plan. Do not stage or commit because the branch contains user-owned uncommitted work.
