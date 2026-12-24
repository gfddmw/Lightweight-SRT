# Lightweight-SRT C++17 ONNX Runtime Engine & Benchmark

Standalone **C++17 + CMake + ONNX Runtime C++ API** inference runtime, blank-skipping CTC Prefix Beam Search decoder, GlossLM N-best rescorer, and latency profiler for `Lightweight-SRT`.

## Architecture & Engineering Highlights

- **RAII ONNX Runtime C++17 Wrapper (`OnnxCslEngine`)**: Manages `Ort::Env`, `Ort::SessionOptions` (`ORT_ENABLE_ALL`, configurable `intra_op_num_threads`, CPU memory arena + pattern optimization, optional `XNNPACK` EP), acoustic session (`joints: [1, 3, T, 77, 1] -> ctc_logits: [1, T', 2005]`), and optional causal Transformer `gloss_lm_int8.onnx` (`input_ids: [1, L] -> log_probs: [1, L, 2007]`).
- **Zero-Copy Input Wrapping & Reusable Buffers**: Wraps caller contiguous `[1, 3, T, 77, 1]` buffers directly via `Ort::Value::CreateTensor<float>` and reuses staging buffers (`reusable_lm_ids_`, per-frame top-K arrays) to minimize heap churn.
- **Numerically Aligned C++17 CTC Prefix Beam Decoder (`CtcPrefixBeamDecoder`)**: Mirrors Android Kotlin `CtcPrefixBeamDecoder.kt` (`temperature=1.75`, `blank_bias=-0.4`, `beam_width=16`, `token_top_k=12`), including the **high-confidence blank-frame fast path** (`P(blank) >= 0.995` in-place beam transition) and tail token pruning (`log_prob < -12.0`).
- **Zero-Dependency `.npy` Loader (`npy_loader.hpp`)**: Parses NumPy v1.0/v2.0 `float32` skeleton files directly in C++ and transposes `[T, 77, >=3]` into contiguous `[1, 3, T, 77, 1]` without Python.

## Directory Layout

```text
cpp/
├── CMakeLists.txt
├── include/srt/
│   ├── ctc_prefix_beam_decoder.hpp
│   ├── npy_loader.hpp
│   └── onnx_csl_engine.hpp
├── src/
│   ├── ctc_prefix_beam_decoder.cpp
│   ├── onnx_csl_engine.cpp
│   └── main_benchmark.cpp
└── tests/
    └── test_ctc_decoder.cpp
```

## Build & Test

### 1. Build with Local ONNX Runtime C++ SDK (Recommended)

Download the official [ONNX Runtime C++ release](https://github.com/microsoft/onnxruntime/releases) (`v1.20.1` or newer) and unpack it, then build:

```bash
# Windows (MSVC 2022 x64)
cmake -S cpp -B cpp/build -G "Visual Studio 17 2022" -A x64 \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime-win-x64-1.20.1
cmake --build cpp/build --config Release --parallel
ctest --test-dir cpp/build -C Release --output-on-failure

# Linux / macOS
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-1.20.1
cmake --build cpp/build --parallel
ctest --test-dir cpp/build --output-on-failure
```

> If `-DONNXRUNTIME_ROOT` is omitted and `-DSRT_FETCH_ORT=ON` (default), CMake automatically fetches the matching `v1.20.1` prebuilt archive via `FetchContent`. To compile only the pure C++17 decoder & unit tests without ONNX Runtime, pass `-DSRT_BUILD_ONNX=OFF`.

### 2. Run End-to-End Inference & Latency Benchmark

```bash
./cpp/build/Release/srt_benchmark \
  --acoustic android/app/src/main/assets/csl_daily_holistic77_conformer3_d7v2_int8_qdq.onnx \
  --gloss-lm android/app/src/main/assets/gloss_lm_int8.onnx \
  --vocab android/app/src/main/assets/csl_daily_gloss_vocab.txt \
  --npy processed/csl_daily/skeletons77/S000220_P0008_T00.npy \
  --threads 4 --warmup 5 --runs 30
```

Without a local `.npy` file, run a synthetic sequence benchmark directly with `--frames`:

```bash
./cpp/build/Release/srt_benchmark \
  --acoustic android/app/src/main/assets/csl_daily_holistic77_conformer3_d7v2_int8_qdq.onnx \
  --frames 96 --threads 4 --warmup 5 --runs 30
```

## Verified Desktop Benchmark (MSVC 2022 x64, ORT C++ 1.20.1 CPU EP, 30 runs)

| Input / Config | Threads | Acoustic `p50` | Acoustic `p90` | CTC Beam `p50` | GlossLM `p50` | Decoded Gloss Output |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| Synthetic `T=96` (`[1,3,96,77,1]`) | 1 | `115.42 ms` | `155.80 ms` | `1.16 ms` | — | — |
| Synthetic `T=96` (`[1,3,96,77,1]`) | 4 | **`53.86 ms`** (`2.14×`) | `65.67 ms` | `1.47 ms` | — | — |
| Real `S000220_P0008_T00.npy` (`T=111`) | 4 | **`58.26 ms`** | `65.57 ms` | `1.37–2.04 ms` | **`2.27 ms`** | `这 手表 钱 多少` |
| Real `S000274_P0008_T00.npy` (`T=133`) | 4 | **`68.10 ms`** | `75.46 ms` | `1.47–2.63 ms` | **`2.23 ms`** | `今天 天气 冷 小` |
