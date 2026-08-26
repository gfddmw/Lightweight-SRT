# CSL-Daily Android Deployment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Android WLASL classifier with the best validated CSL-Daily holistic77 checkpoint, continuous CTC decoding, and its 2,004-entry Chinese gloss vocabulary.

**Architecture:** Export a single-input PyTorch Lite wrapper that accepts normalized MediaPipe holistic joints in `[1,3,T,77,1]`, derives bone and motion streams inside the model, applies the validated residual scale, and returns `[1,T',2005]` CTC logits. On Android, a focused holistic extractor assembles the exact 77-point order and a prefix beam decoder applies the validated `residual020` calibration before mapping token IDs 4–2003 to Chinese glosses.

**Tech Stack:** Python 3, PyTorch/TorchScript Lite, pytest, Kotlin, MediaPipe Tasks Vision, PyTorch Android Lite, JUnit, CameraX, Gradle.

---

### Task 1: Pin the deployment contract

**Files:**
- Create: `scripts/deploy/csl_daily_contract.py`
- Test: `tests/deploy/test_csl_daily_contract.py`
- Create: `android/app/src/main/assets/csl_daily_gloss_vocab.txt`

- [ ] **Step 1: Write the failing contract test**

```python
def test_contract_matches_best_residual020_pipeline():
    assert CONTRACT.checkpoint_sha256 == "c8b8142181da2207fd59e0ab1ff766f6809429f022cd72891f0119d867c6833d"
    assert CONTRACT.point_count == 77
    assert CONTRACT.class_count == 2005
    assert CONTRACT.blank_id == 2004
    assert CONTRACT.temperature == 1.9
    assert CONTRACT.blank_bias == -0.16
    assert CONTRACT.beam_width == 10
    assert CONTRACT.token_top_k == 12
```

- [ ] **Step 2: Run the test and verify RED**

Run: `python -m pytest tests/deploy/test_csl_daily_contract.py -q`

Expected: FAIL because `scripts.deploy.csl_daily_contract` does not exist.

- [ ] **Step 3: Implement the immutable contract and vocabulary exporter**

Define `CslDailyContract` with the selected checkpoint, residual scale `0.2`, input/output dimensions, token range, decoder parameters, and the exact body/face landmark indices from `src/common/skeleton_layouts.py`. Export `idx2word[0..2003]` as UTF-8, one token per line.

- [ ] **Step 4: Re-run the contract test and verify GREEN**

Run: `python -m pytest tests/deploy/test_csl_daily_contract.py -q`

Expected: `1 passed`.

### Task 2: Export a mobile continuous-sequence model

**Files:**
- Modify: `scripts/deploy/export_for_android.py`
- Test: `tests/deploy/test_export_csl_daily_android.py`
- Create: `android/app/src/main/assets/csl_daily_holistic77_residual020_v1.ptl`
- Create: `android/app/src/main/assets/csl_daily_holistic77_residual020_v1.ptl.manifest.json`

- [ ] **Step 1: Write failing wrapper tests**

```python
def test_wrapper_accepts_variable_length_holistic77_sequences(wrapper):
    assert wrapper(torch.zeros(1, 3, 64, 77, 1)).shape[-1] == 2005
    assert wrapper(torch.zeros(1, 3, 96, 77, 1)).shape[-1] == 2005

def test_wrapper_derives_motion_with_zero_first_frame():
    joints = torch.arange(1 * 3 * 3 * 77).reshape(1, 3, 3, 77, 1).float()
    motion = derive_motion(joints)
    assert torch.count_nonzero(motion[:, :, 0]) == 0
    torch.testing.assert_close(motion[:, :, 1], joints[:, :, 1] - joints[:, :, 0])
```

- [ ] **Step 2: Run export tests and verify RED**

Run: `python -m pytest tests/deploy/test_export_csl_daily_android.py -q`

Expected: FAIL because the CSL-Daily wrapper/export API is missing.

- [ ] **Step 3: Implement and export the model**

Build `FourPartMultiStreamSTGCN + CSLTModel`, load `work_dir/holistic77_d3_residual_phase1_seed42_20260802/best_model_by_dev_wer.pt`, set all three four-part streams to residual scale `0.2`, wrap bone/motion derivation, trace with a representative sequence, optimize for mobile, and emit the model plus a SHA-256 manifest.

- [ ] **Step 4: Verify variable-length inference and artifact integrity**

Run: `python -m pytest tests/deploy/test_export_csl_daily_android.py -q`

Expected: all tests pass and the Lite artifact hash equals the manifest hash.

### Task 3: Add deterministic Kotlin continuous CTC decoding

**Files:**
- Create: `android/app/src/main/java/com/example/srt_app/ml/CtcPrefixBeamDecoder.kt`
- Create: `android/app/src/main/java/com/example/srt_app/ml/CslDailyVocabulary.kt`
- Test: `android/app/src/test/java/com/example/srt_app/ml/CtcPrefixBeamDecoderTest.kt`
- Test: `android/app/src/test/java/com/example/srt_app/ml/CslDailyVocabularyTest.kt`

- [ ] **Step 1: Write failing decoder and vocabulary tests**

```kotlin
@Test fun `repeated tokens separated by blank decode twice`() {
    assertEquals(listOf(4, 4), decoder.decodeIds(logitsOf(4, 2004, 4)))
}

@Test fun `special and blank ids are never rendered`() {
    assertEquals("我 你", vocabulary.render(listOf(0, 4, 2004, 6)))
}
```

- [ ] **Step 2: Run unit tests and verify RED**

Run: `cd android; .\gradlew.bat testDebugUnitTest --tests "com.example.srt_app.ml.*"`

Expected: compilation fails because the decoder and vocabulary classes do not exist.

- [ ] **Step 3: Implement calibrated prefix beam search**

Implement log-softmax with temperature `1.9`, blank bias `-0.16`, beam width `10`, per-frame top-k `12`, CTC repeat/blank transitions, stable log-add-exp, allowed token IDs `4..2003`, confidence derived from normalized best-path log probability, and UTF-8 vocabulary loading.

- [ ] **Step 4: Re-run the focused tests and verify GREEN**

Run: `cd android; .\gradlew.bat testDebugUnitTest --tests "com.example.srt_app.ml.*"`

Expected: decoder and vocabulary tests pass.

### Task 4: Assemble the exact 77-point Android input

**Files:**
- Create: `android/app/src/main/java/com/example/srt_app/ml/HolisticFrameAssembler.kt`
- Create: `android/app/src/main/java/com/example/srt_app/ml/HolisticLandmarkerHelper.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/camera/SignFrameAnalyzer.kt`
- Test: `android/app/src/test/java/com/example/srt_app/ml/HolisticFrameAssemblerTest.kt`
- Create: `android/app/src/main/assets/pose_landmarker_lite.task`
- Create: `android/app/src/main/assets/face_landmarker.task`

- [ ] **Step 1: Write the failing layout test**

```kotlin
@Test fun `assembler uses body hands and face in training order`() {
    val frame = assembler.assemble(pose, leftHand, rightHand, face)
    assertEquals(77 * 3, frame.size)
    assertPointEquals(pose[0], frame, 0)
    assertPointEquals(leftHand[0], frame, 9)
    assertPointEquals(rightHand[0], frame, 30)
    assertPointEquals(face[10], frame, 51)
}
```

- [ ] **Step 2: Run the focused test and verify RED**

Run: `cd android; .\gradlew.bat testDebugUnitTest --tests "com.example.srt_app.ml.HolisticFrameAssemblerTest"`

Expected: compilation fails because `HolisticFrameAssembler` does not exist.

- [ ] **Step 3: Implement synchronized MediaPipe extraction**

Run pose, face, and hand tasks on each CameraX frame timestamp, preserve signer-left/signer-right ordering under front-camera mirroring, select pose indices `(0,11,12,13,14,15,16,23,24)` and face indices `(10,70,63,105,336,296,334,33,159,133,362,386,263,1,2,98,327,61,13,291,14,78,308,234,454,152)`, and fill missing parts with zeros.

- [ ] **Step 4: Verify the focused layout tests GREEN**

Run: `cd android; .\gradlew.bat testDebugUnitTest --tests "com.example.srt_app.ml.HolisticFrameAssemblerTest"`

Expected: all assembler tests pass.

### Task 5: Replace classification inference with continuous translation

**Files:**
- Modify: `android/app/src/main/java/com/example/srt_app/ml/LightweightTranslator.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/MainActivity.kt`
- Test: `android/app/src/test/java/com/example/srt_app/ml/LightweightTranslatorContractTest.kt`
- Delete: `android/app/src/main/assets/wlasl2000_multistream_best_v2.ptl`
- Delete: `android/app/src/main/assets/wlasl2000_multistream_best_v2.ptl.manifest.json`
- Delete: `android/app/src/main/assets/wlasl_class_list.txt`

- [ ] **Step 1: Write the failing Android asset/input contract test**

```kotlin
@Test fun `translator deploys CSL Daily holistic sequence model`() {
    assertEquals("csl_daily_holistic77_residual020_v1.ptl", TRANSLATOR_MODEL_ASSET)
    assertEquals(77, CSL_DAILY_POINT_COUNT)
    assertEquals(2005, CSL_DAILY_CLASS_COUNT)
}
```

- [ ] **Step 2: Run the contract test and verify RED**

Run: `cd android; .\gradlew.bat testDebugUnitTest --tests "com.example.srt_app.ml.LightweightTranslatorContractTest"`

Expected: assertion failure because the WLASL model is still configured.

- [ ] **Step 3: Implement continuous buffering and translation**

Use a rolling variable-length holistic sequence (minimum 32, target 96, maximum 160 frames), flatten it as `[1,3,T,77,1]`, infer CTC logits, decode the complete sequence, suppress unchanged overlapping prefixes, and reset only after an inactivity boundary rather than after every word.

- [ ] **Step 4: Re-run Android tests and verify GREEN**

Run: `cd android; .\gradlew.bat testDebugUnitTest`

Expected: all unit tests pass.

### Task 6: Verify and package the APK

**Files:**
- Verify: `android/app/build/outputs/apk/debug/app-debug.apk`
- Verify: `android/app/src/main/assets/csl_daily_holistic77_residual020_v1.ptl.manifest.json`

- [ ] **Step 1: Run the complete Python deployment test suite**

Run: `python -m pytest tests/deploy -q`

Expected: all tests pass.

- [ ] **Step 2: Run the complete Android unit suite**

Run: `cd android; .\gradlew.bat testDebugUnitTest`

Expected: `BUILD SUCCESSFUL` with zero failed tests.

- [ ] **Step 3: Build the final debug APK**

Run: `cd android; .\gradlew.bat assembleDebug`

Expected: `BUILD SUCCESSFUL` and `android/app/build/outputs/apk/debug/app-debug.apk` exists.

- [ ] **Step 4: Inspect packaged assets**

Run: `jar tf android/app/build/outputs/apk/debug/app-debug.apk | Select-String 'csl_daily|landmarker|wlasl'`

Expected: CSL-Daily model/vocabulary and three MediaPipe task assets are present; no WLASL model or label asset is present.
