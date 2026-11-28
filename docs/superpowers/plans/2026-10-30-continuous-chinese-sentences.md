# Continuous Chinese Sentence Output Implementation Plan

**Goal:** Convert final on-device CSL gloss sequences into natural Chinese through a user-configured online language model and retain consecutive sentences in order.

**Architecture:** Keep camera/CTC inference local. Submit only final utterances to an HTTPS Chat Completions endpoint, serialize sentence generation, and retain failed utterances for explicit retry. Keep configuration and API keys encrypted on device. Do not display gloss as successful translation or fabricate a sentence when a request fails.

**Tech Stack:** Kotlin, coroutines/StateFlow, OkHttp/Gson, Compose, EncryptedSharedPreferences, JUnit.

The user authorized online generation and deferred dataset/device evaluation. Perform focused software checks and APK compilation only; do not run CSL-Daily, camera performance, or quality benchmarks. Continue inline in the existing feature branch without modifying unrelated training changes.

## Work

- [x] Add failing focused tests for HTTPS configuration, structured requests, response validation, FIFO sentence output, failed-request retry, clearing in-flight work, and preservation of pending final CTC requests.
- [x] Implement a cancellable Chat Completions client. Use the documented Qwen-compatible endpoint and `qwen-plus` defaults, configurable for other compatible providers. Send gloss plus at most two preceding sentences; never send camera frames.
- [x] Implement ordered sentence state with explicit queued/translating/failed/completed entries, bounded pending work, cancellation on clear, and retry in the original position.
- [x] Add encrypted local settings and a configuration screen reachable from both translation and settings. Exclude the encrypted settings file from backup.
- [x] Integrate final-only sentence requests into MainActivity, preserve final CTC work across utterances, keep completed sentences on screen, and announce completed sentences only.
- [x] Add a scrollable, selectable transcript with finish-sentence, retry, copy, clear, and configure actions; localize Chinese and English labels.
- [x] Run focused JVM tests and build Debug APKs, review the diff, and document configuration and unverified live behavior. No device/dataset evaluation or paid provider calls.

## Verification and review

36 focused JVM checks passed; both Debug flavors built successfully. The independent review identified a disabled Clear action during the first native decode and Activity-owned final inference being lost on recreation. Clear is now enabled during native processing, and the recognizer/final FIFO is retained in SentenceTranslationViewModel. FinalRecognitionQueueTest covers FIFO retention, generation invalidation after clear, and continuing after a recognizer error. Deliverables and limitations are documented in `docs/android-continuous-chinese-sentences.md`.

## Required behaviors

For `我 明天 学校 去`, send the original gloss to the provider with a Chinese reconstruction instruction; accept a natural sentence response such as `我明天去学校。` rather than deleting spaces locally. Preserve repeated complete sentences as distinct utterances. A later successful request must not erase earlier sentences or hide a failed segment. Clearing must invalidate both network and native-inference results from the previous conversation. Unconfigured credentials and request failures must remain visible and retryable.

## Provider reference

https://www.alibabacloud.com/help/en/model-studio/model-calling-in-sub-workspace documents `https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions` and `qwen-plus`. Defaults refer to the Beijing service; the configured key must match the selected endpoint/region.
