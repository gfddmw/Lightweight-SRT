<div align="center">

# Lightweight-SRT

**100% Offline, Real-Time Chinese Sign Language Recognition & Translation on Android**

*CameraX + MediaPipe Holistic (77-pt 3D Skeleton) → XNNPACK INT8 ST-GCN/Conformer → Blank-Skip CTC + INT8 GlossLM MBR → Offline Chinese T5*

[![Release](https://img.shields.io/github/v/tag/gfddmw/Lightweight-SRT?label=release&color=2563EB)](https://github.com/gfddmw/Lightweight-SRT/releases)
[![Stars](https://img.shields.io/github/stars/gfddmw/Lightweight-SRT?style=flat&color=F59E0B)](https://github.com/gfddmw/Lightweight-SRT/stargazers)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Android](https://img.shields.io/badge/Android-API%2024%2B-3DDC84?logo=android&logoColor=white)](./android)
[![Runtime](https://img.shields.io/badge/ONNX%20Runtime-Mobile%20XNNPACK%20INT8-005CED?logo=onnx&logoColor=white)](./android/app/src/main/java/com/example/srt_app/ml)
[![Dataset](https://img.shields.io/badge/Benchmark-CSL--Daily-F97316)](https://ustc-slr.github.io/datasets/2021_csl_daily/)

<sub>Featured in <a href="https://github.com/ruanyf/weekly/blob/master/docs/issue-424.md">Ruanyf Weekly #424</a> · <a href="https://github.com/offa/android-foss">offa/android-foss</a> · <a href="https://github.com/pcqpcq/open-source-android-apps">pcqpcq/open-source-android-apps</a></sub>

**English** | [简体中文](./README_zh.md)

[Download APK (Releases)](https://github.com/gfddmw/Lightweight-SRT/releases) · [Architecture](#-system-architecture) · [Real-Device Benchmarks](#-real-device-benchmarks) · [Quick Start](#-quick-start) · [Roadmap](#-roadmap)

</div>

---

## 🎥 Live Demo

> **Zero cloud upload · Zero API key · Privacy-first 3D skeleton pipeline · ~138 ms acoustic inference on phone**

<div align="center">
  <img src="./docs/assets/demo.gif" alt="Lightweight-SRT Real-Time Offline Chinese Sign Language Recognition & Translation Demo" width="760" />
  <br/>
  <sub><i>End-to-end showcase using real CSL-Daily <code>.mp4</code> videos, real 77-point 3D skeletons, real <code>vivo V2528A</code> XNNPACK INT8 predictions, and bundled INT8 Chinese T5 outputs.</i></sub>
</div>

<br/>

<div align="center">
  <table>
    <tr>
      <td align="center"><img src="./docs/assets/screen_profile.png" alt="Offline Personal Communication Card" width="230" /><br/><sub><b>Offline Communication Card (No Login)</b></sub></td>
      <td align="center"><img src="./docs/assets/screen_f2f.png" alt="Face-to-Face Large Display & TTS" width="230" /><br/><sub><b>Face-to-Face Sheet (180° Flip & TTS)</b></sub></td>
      <td align="center"><img src="./docs/assets/screen_settings.png" alt="Offline Settings & Hand Tracking Controls" width="230" /><br/><sub><b>Offline Mode & Hand Tracking Controls</b></sub></td>
    </tr>
  </table>
</div>

---

## ✨ Why Lightweight-SRT?

Most academic sign language translation (SLT) repos rely on multi-GPU RGB video backbones that cannot run on a smartphone without cloud streaming. **Lightweight-SRT** is engineered end-to-end for **completely offline mobile deployment**:

- **Zero-Cloud Privacy by Design**: Never uploads camera video. Extracts only a **77-point 3D holistic skeleton** (`9 body + 21 left hand + 21 right hand + 26 face`) via Android MediaPipe Holistic.
- **Zero-Retraining ONNX Graph Surgery + Static INT8 QDQ**: Vectorized holistic bone computation, full 33-layer BatchNorm folding, 30 Einsums rewritten into a single 2D MatMul GCN, and per-channel static INT8 QDQ quantization shrink the acoustic recognizer from `47.19 MiB` FP16 → **`29.84 MiB` INT8** with **XNNPACK EP** acceleration.
- **Real-Camera Domain Alignment (`LiveSkeletonCanonicalizer`)**: Portrait upright rotation (`90°/270°`), 1:1 isotropic aspect recovery, shoulder-box canonical framing aligned to CSL-Daily, bidirectional missing-part gap interpolation, and zero-EMA jitter-free motion preservation.
- **Snappy Stop-Signing-to-Text UX**: `80 ms` speculative decoding, `180 ms` hands-dropped / `280 ms` hold-still finalization, static tail-frame freeze, blank-frame skipping (`P(blank) ≥ 0.995`) in CTC Prefix Beam Search, and sub-ms Greedy CTC live previews.
- **Full Offline Gloss → Natural Chinese Sentence**: Paired with an on-device **INT8 Pocket NeuralGlossLM (`3.49 MiB`)** for N-best MBR rescoring and a zero-copy KV-cached **INT8 Chinese T5 (`96.48 MiB`)** protected by `CriticalSentenceGuard` (verifies numbers, negation, pronouns, time, and core arguments).

---

## 📦 Download & Try on Android

> [!TIP]
> Want to try it in 30 seconds without compiling? Grab the prebuilt APK from [**GitHub Releases (`v0.9.0-android-int8-xnnpack`)**](https://github.com/gfddmw/Lightweight-SRT/releases), install on any **Android 7.0+ (API 24+)** phone, switch on Airplane Mode if you like, and sign in front of the camera.

---

## 🏗 System Architecture

```mermaid
flowchart LR
    A["CameraX + MediaPipe Holistic 1.0<br/>77-pt 3D Skeleton [1, 3, T, 77, 1]"] --> B["LiveSkeletonCanonicalizer<br/>Upright + Aspect + Shoulder Framing"]
    B --> C["Acoustic ST-GCN + Conformer3<br/>ONNX XNNPACK INT8 QDQ (29.84 MiB)"]
    C --> D["Blank-Skip CTC Prefix Beam<br/>T=1.75, b=-0.40, beam=16, N=16"]
    D --> E["Pocket NeuralGlossLM<br/>ONNX INT8 MBR Rescoring (3.49 MiB)"]
    E --> F["Chinese T5 Seq2Seq<br/>ONNX INT8 KV-Cached (96.48 MiB)"]
    F --> G["CriticalSentenceGuard<br/>Fact Consistency → Natural Chinese"]
```

### Bundled On-Device Assets (Zero-Copy Uncompressed `mmap`)

All models are stored uncompressed (`noCompress`) in the APK and memory-mapped directly by **ONNX Runtime Mobile 1.20.0** (zero duplicate copies in `filesDir`, legacy PyTorch Lite completely removed):

| Asset (`android/app/src/main/assets/`) | Precision / Format | Size | Runtime / EP | Role |
| :--- | :--- | ---: | :--- | :--- |
| `csl_daily_holistic77_conformer3_d7v2_int8_qdq.onnx` | Static Per-Channel INT8 QDQ | **29.84 MiB** | ORT Mobile + **XNNPACK** | Continuous SLR Acoustic Model |
| `gloss_lm_int8.onnx` | INT8 3-Layer Causal Transformer | **3.49 MiB** | ORT Mobile CPU | N-best MBR Gloss Rescorer |
| `gloss_sentence_encoder_int8.onnx` + `decoder_int8.onnx` | INT8 MatMul + FP16 Embeddings | **96.48 MiB** | ORT Mobile CPU (KV-Cached) | Offline Gloss → Chinese T5 |
| `holistic_landmarker.task` (`holisticCanary`) | MediaPipe Vision Task | **13.05 MiB** | MediaPipe Tasks 1.0.0 | Single-Pass 77-pt Holistic Extractor |

---

## 📊 Real-Device Benchmarks

### 1. On-Device End-to-End 50 Real `.mp4` Video Evaluation (`vivo V2528A`, Snapdragon 8s Gen 3)

Evaluated directly on-device via Android instrumentation on the first **50 real `.mp4` videos** from CSL-Daily Dev (`275` reference gloss tokens, `100%` completion / `0` failures, verified `ep=xnnpack` & `lm_active=true` on all 50 clips via `SRTPerf`):

| Pipeline (Exact Same 50 Dev `.mp4` Clips, `N = 275`) | WER ↓ | Word Acc (`1 - WER`) ↑ | Word Hit (`1 - (S+D)/N`) ↑ | `S / D / I` | Exact Sentences |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **On-Device Full Video Pipeline** (Android MediaPipe Holistic 15 FPS → XNNPACK INT8 QDQ + INT8 GlossLM MBR) | **29.45%** | **70.55%** | **72.36%** | `43 / 33 / 5` | **10 / 50 (20.0%)** |
| **PC Offline Skeleton Oracle** (30 FPS Python `skeletons77` → Same INT8 QDQ + INT8 GlossLM MBR) | **25.09%** | **74.91%** | **75.64%** | `39 / 28 / 2` | **13 / 50 (26.0%)** |

- **Only `+4.36 pp` WER gap** from raw `.mp4` decoding + mobile MediaPipe Holistic to offline PC skeleton extraction, with **`0` handedness conflicts** across all 50 clips and `37/50 (74%)` clips achieving `WER ≤ 34%`.

#### On-Device Inference Latency (`vivo V2528A`, median clip `4.43 s` / `133` resampled frames)

| Stage | Median (p50) | Mean | Min – Max |
| :--- | ---: | ---: | ---: |
| **Acoustic Forward (`XNNPACK INT8 QDQ`)** | **138.5 ms** | 156.8 ms | `64 – 325 ms` |
| **GlossLM INT8 MBR Rescoring** | **5.0 ms** | 5.0 ms | `2 – 11 ms` |
| **Total Model Inference (Acoustic + CTC Beam + LM)** | **195.5 ms** | 214.4 ms | `83 – 480 ms` |
| **Live Camera Short Utterance (`<60` frames, speculative hit)** | **86 ms** (`0–1 ms` post-endpoint) | — | — |

> *Note: The 50-video timing above was captured before adding blank-frame skipping (`P(blank) ≥ 0.995`) in `CtcPrefixBeamDecoder.kt`, which further reduces `decode_ms` (`37.5 ms` p50 before skip).*

---

### 2. Full CSL-Daily Benchmarks (Dev-1077 INT8 & Blind Test-1176)

#### Dev-1077 Static INT8 QDQ Deployment Verification

| Deployed Model (`1,077` Dev sentences) | Dev-1077 WER ↓ | Word Acc ↑ | `S / D / I` | Exact | Desktop 4T Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Pure Acoustic INT8 QDQ (`29.84 MiB`) | `35.42%` | `64.58%` | `1,821 / 852 / 222` | `110` | `87.9 ms` |
| **INT8 QDQ + INT8 GlossLM MBR (`+3.49 MiB`)** | **`35.35%`** | **`64.65%`** | `1,807 / 876 / 206` | **`111`** | `87.9 + 2.94 ms` |

#### Frozen Blind Test-1176 End-to-End Translation (Zero Test Tuning, `1,176` sentences / `9,002` gloss tokens)

| System (FP16 Reference, Frozen OOF Decoding) | Test WER ↓ | Raw BLEU-4 ↑ | Raw ROUGE-L ↑ | Guard Pass ↑ |
| :--- | :---: | :---: | :---: | :---: |
| Stage D5 Single Baseline (`beam=10`) | `34.08%` | `19.03` | `49.31` | `83.59%` (`983`) |
| D5 Trajectory Soup (`ema_bn`) | `33.71%` | — | — | — |
| **Soup + Pocket ONNX GlossLM MBR** | **`33.50%`** (`-0.58 pp`, `P_imp=99.95%`) | **`19.35`** | **`49.69`** | **`84.18%` (`990`)** |
| Gold Gloss Upper Bound (T5 INT8 `beam=2`) | `0.00%` | `28.76` | `61.00` | `85.63%` (`1,007`) |

---

## 🚀 Quick Start

### 1. Build & Test the Android App

Requirements: **JDK 17+**, **Android SDK (compileSdk 35)**, **Gradle 8.13**.

```bash
cd android

# Run all JVM unit tests (decoder, canonicalizer, endpoint detector, assets, UI)
gradle testHolisticCanaryDebugUnitTest

# Build Debug APK (holisticCanary is the default single-pass Holistic flavor)
gradle assembleHolisticCanaryDebug

# Build per-ABI split APKs (arm64-v8a: 178.51 MiB vs universal: 217.30 MiB)
gradle assembleHolisticCanaryDebug -PsrtEnableAbiSplits=true

# Install onto a connected Android device
adb install -r app/build/outputs/apk/holisticCanary/debug/app-holisticCanary-arm64-v8a-debug.apk
```

### 2. C++17 Standalone ONNX Runtime Engine & Benchmark (`cpp/`)

A standalone **C++17 + CMake + ONNX Runtime C++ API** inference runtime, blank-skipping CTC prefix beam decoder, GlossLM N-best rescorer, and latency profiler is available in [`cpp/`](./cpp/README.md) (prebuilt ONNX INT8 weights are also mirrored on [Hugging Face](https://huggingface.co/gfddmw1/Lightweight-SRT-CSL-ONNX)):

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT=/path/to/onnxruntime-1.20.1
cmake --build cpp/build --config Release --parallel
ctest --test-dir cpp/build -C Release --output-on-failure

./cpp/build/Release/srt_benchmark \
  --acoustic android/app/src/main/assets/csl_daily_holistic77_conformer3_d7v2_int8_qdq.onnx \
  --gloss-lm android/app/src/main/assets/gloss_lm_int8.onnx \
  --vocab android/app/src/main/assets/csl_daily_gloss_vocab.txt \
  --frames 96 --threads 4 --warmup 5 --runs 30
```

### 3. Python Quantization, Evaluation & On-Device Video Harness

Requirements: **Python 3.10+**, `torch`, `onnx`, `onnxruntime`, `numpy`, `scipy`, `pytest`, `pyyaml`.

```bash
pip install torch torchvision onnx onnxruntime numpy scipy pytest pyyaml

# 1. Run Python unit tests (INT8 graph surgery, UltraLightCSLR, GlossLM, backend security)
python -m pytest tests/test_fast_onnx_and_ultralight.py tests/test_neural_gloss_lm_onnx.py tests/test_trajectory_soup.py -q

# 2. Export zero-retraining static INT8 QDQ acoustic ONNX from a trained checkpoint
python scripts/deploy/fast_acoustic_onnx.py --checkpoint <best_model_by_dev_wer.pt> --output-dir output/stage_d7v2_fast_int8_onnx

# 3. Evaluate INT8 QDQ + INT8 GlossLM MBR on full CSL-Daily Dev-1077
python scripts/evaluation/evaluate_fast_onnx_dev.py

# 4. Run real .mp4 on-device video evaluation over ADB
python scripts/evaluation/run_android_csl_daily_evaluation.py \
  --mode video --split dev --limit 50 --batch-size 5 \
  --front-end holistic_canary --evaluation-semantics quality_whole_clip \
  --video-sequence-mode whole_clip_aligned --video-target-fps 15 \
  --video-pose-interval 1 --video-face-interval 1
```

---

## 📁 Repository Structure

```text
Lightweight-SRT/
├── android/
│   ├── app/
│   │   ├── src/main/assets/                 # Bundled INT8 ONNX models (acoustic, GlossLM, T5), vocabs & manifests
│   │   ├── src/holisticCanary/assets/       # MediaPipe holistic_landmarker.task
│   │   ├── src/main/java/com/example/srt_app/
│   │   │   ├── camera/                      # CameraX capture & frame scheduling
│   │   │   ├── ml/                          # ONNX XNNPACK backends, blank-skip CTC, MBR, LiveSkeletonCanonicalizer, Guard
│   │   │   ├── ui/                          # Jetpack Compose UI, design tokens, FaceToFaceSheet, SkeletonOverlaySmoother
│   │   │   └── utils/                       # Settings, DataStore & auth helpers
│   │   ├── src/test/                        # JVM unit tests
│   │   └── src/androidTest/                 # On-device MP4 video eval & UI instrumentation tests
│   ├── DESIGN.md & design-system/           # Design tokens (DTCG JSON / CSS / Compose generator)
│   └── aliyun_backend/                      # Optional hardened cloud auth backend (salted hash, JWT, IDOR checks)
├── configs/                                 # Training & model YAML configs
├── cpp/                                     # Pure C++17 ONNX Runtime engine, blank-skip CTC decoder, CTest & CLI benchmark
├── docs/                                    # Architecture notes & evaluation specs
├── scripts/
│   ├── deploy/                              # INT8 graph surgery, GlossLM, T5 & UltraLightCSLR ONNX exporters
│   ├── evaluation/                          # Dev/Test evaluators, Trajectory Soup, ADB on-device video runner
│   ├── feature_extraction/                  # 77-pt skeleton extraction & multi-teacher cache builders
│   └── train/                               # Knowledge distillation & UltraLightCSLR training pipelines
├── src/
│   ├── common/                              # Dataset loaders, augmentations & vocabulary utilities
│   ├── student_model/                       # ST-GCN / Conformer / UltraLightCSLR / CTC & MBR decoders
│   └── teacher_model/                       # Teacher definitions & legacy WLASL I3D reference
└── tests/                                   # Python test suite
```

---

## 🗺 Roadmap

- [x] Multi-teacher distillation + Trajectory Soup + Pocket GlossLM MBR (`33.50%` Blind Test-1176 WER)
- [x] Zero-retraining ONNX graph surgery + static per-channel INT8 QDQ (`29.84 MiB`) + XNNPACK EP (`138.5 ms` phone p50)
- [x] Real-camera `LiveSkeletonCanonicalizer` + blank-skip CTC decoder + pure ONNX Runtime Mobile cleanup (`v0.9.0`)
- [x] 50-video real `.mp4` on-device benchmark (`29.45%` WER, `0` failures)
- [x] Standalone C++17 ONNX Runtime inference engine, blank-skip CTC decoder & latency benchmark (`cpp/`)
- [x] Gradle `arm64-v8a` / `armeabi-v7a` ABI split support (`-PsrtEnableAbiSplits=true`)
- [ ] Further shrink Release APK toward `~100 MiB` via T5 INT4 / decoder distillation
- [ ] On-screen framing guide & live hand-tracking quality indicator
- [ ] Resume `UltraLightCSLR` student distillation (`< 25 ms` acoustic forward & `~5 MiB` model size)
- [ ] Real-time wall-clock `endpoint` replay benchmark + real-world smartphone test set

---

## 🙏 Acknowledgments

- [CSL-Daily Dataset](https://ustc-slr.github.io/datasets/2021_csl_daily/) for continuous Chinese Sign Language recognition and translation benchmarks.
- [MediaPipe Tasks](https://developers.google.com/mediapipe) & [ONNX Runtime Mobile (XNNPACK)](https://onnxruntime.ai/) for cross-platform on-device inference.

If **Lightweight-SRT** helps your research, accessibility project, or mobile AI deployment, please consider giving it a ⭐ **Star**!
