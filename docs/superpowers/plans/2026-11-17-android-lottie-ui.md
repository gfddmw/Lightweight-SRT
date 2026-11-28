# Android Lottie UI Implementation Plan

**Goal:** Refresh the existing Compose translation and settings screens with local Lottie animation, readable hierarchy and accessible, restrained transitions.

**Architecture:** Keep camera ownership, recognition, queues, generation, settings persistence and navigation callbacks intact. Add a lifecycle-aware, locally bundled motion component. Use Compose animation for state and layout changes and Lottie for original waveform/conversation/completion artwork. Work in the current checkout because the requested app includes existing uncommitted sentence functionality.

**Tech Stack:** Kotlin 2.0.21, existing Compose BOM, Airbnb Lottie Compose 6.7.1, Android instrumentation and JVM tests.

## Scope and sequence

- [x] Add UI regression coverage for retained translations during processing, retry actions, empty-state controls and configuration preserved when switching modes. Initial baseline execution was blocked by Java TLS; final UI regressions passed. The retained-translation notice regression was observed failing before its fix and passing afterward.
- [x] Add `lottie-compose`, original JSON resources and a lifecycle-aware `TranslationMotion` component. Include visible static icon fallbacks while assets load or fail; respect system animation scale.
- [x] Refresh `SRTScreen` and `SentenceTranscriptPanel`: dark camera header, compact animated status, large rounded transcript sheet, local empty artwork, numbered sentence rows and clear action hierarchy. Respect navigation bar insets and constrained screen height.
- [x] Refresh `SentenceSettingsScreen`: mode cards, informative hero, animated online form, retained values and readable save action. Add subtle settings/navigation motion.
- [x] Run all Holistic JVM tests, build application and instrumentation APKs. Run targeted UI regressions and capture real emulator renders, including Chinese, long transcript, settings and a larger font configuration. Inspect screenshots and correct issues.
- [x] Deliver a separate Debug APK, screenshots, verification report and checksums under `deliverables/android-ui-motion-20261118`. Check the APK includes Lottie resources and excludes private bootstrap credentials. No remote publishing or model training is needed.

## Verification commands

Use the existing Gradle 8.13 distribution and configured Corretto 22 JDK in `android/`:

```powershell
gradle :app:testHolisticCanaryDebugUnitTest :app:assembleHolisticCanaryDebug :app:assembleHolisticCanaryDebugAndroidTest --console=plain
```

Run `com.example.srt_app.ui.TranslationMotionUiTest` through AndroidJUnitRunner on the local Pixel 9 emulator. Screenshots from synthetic UI fixtures verify presentation and controls only, not camera/model performance. Preserve all prior APKs and reports.

## Completed 2026-11-18

175 JVM tests, 8 portrait UI tests and 4 wide-window checks passed. Native screenshots were inspected, including large fonts and short windows. Signed APK, screenshots, logs and checksums are in `deliverables/android-ui-motion-20261118`. Phone camera/model performance remains unverified.
