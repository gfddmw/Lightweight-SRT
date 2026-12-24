<div align="center">

# Lightweight-SRT

**全离线、移动端实时连续中国手语识别与自然中文翻译系统（Android + ONNX Runtime XNNPACK INT8）**

*CameraX + MediaPipe Holistic（77 点 3D 骨架）→ XNNPACK INT8 ST-GCN/Conformer → 空白帧跳过 CTC + INT8 GlossLM MBR → 本地中文 T5*

[![Release](https://img.shields.io/github/v/tag/gfddmw/Lightweight-SRT?label=release&color=2563EB)](https://github.com/gfddmw/Lightweight-SRT/releases)
[![Stars](https://img.shields.io/github/stars/gfddmw/Lightweight-SRT?style=flat&color=F59E0B)](https://github.com/gfddmw/Lightweight-SRT/stargazers)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Android](https://img.shields.io/badge/Android-API%2024%2B-3DDC84?logo=android&logoColor=white)](./android)
[![Runtime](https://img.shields.io/badge/ONNX%20Runtime-Mobile%20XNNPACK%20INT8-005CED?logo=onnx&logoColor=white)](./android/app/src/main/java/com/example/srt_app/ml)
[![Dataset](https://img.shields.io/badge/Benchmark-CSL--Daily-F97316)](https://ustc-slr.github.io/datasets/2021_csl_daily/)

<sub>已入选 <a href="https://github.com/ruanyf/weekly/blob/master/docs/issue-424.md">阮一峰《科技爱好者周刊》第 424 期</a> · <a href="https://github.com/offa/android-foss">offa/android-foss</a> · <a href="https://github.com/pcqpcq/open-source-android-apps">pcqpcq/open-source-android-apps</a></sub>

[English](./README.md) | **简体中文**

[下载 APK（Releases）](https://github.com/gfddmw/Lightweight-SRT/releases) · [系统架构](#-系统架构) · [真机实测数据](#-真机与数据集实测结果) · [快速开始](#-快速开始) · [路线图](#-路线图)

</div>

---

## 🎥 端到端演示与界面预览

> **零云端视频上传 · 零 API Key · 飞行模式完全离线运行 · 手机端声学推理中位数仅 138.5 ms**

<div align="center">
  <img src="./docs/assets/demo.gif" alt="Lightweight-SRT 安卓端全离线手语实时翻译演示" width="760" />
  <br/>
  <sub><i>基于真实 CSL-Daily <code>.mp4</code> 视频、真实 77 点 3D 骨架、<code>vivo V2528A</code> 真机 XNNPACK INT8 识别结果与 APK 内置 INT8 中文 T5 真实输出渲染。</i></sub>
</div>

<br/>

<div align="center">
  <table>
    <tr>
      <td align="center"><img src="./docs/assets/screen_profile.png" alt="离线个人沟通名片" width="230" /><br/><sub><b>离线沟通名片（无需登录 · 一键大字）</b></sub></td>
      <td align="center"><img src="./docs/assets/screen_f2f.png" alt="面对面大字展示与朗读" width="230" /><br/><sub><b>面对面沟通弹窗（180° 翻转 & TTS 朗读）</b></sub></td>
      <td align="center"><img src="./docs/assets/screen_settings.png" alt="离线设置与手部追踪调优" width="230" /><br/><sub><b>纯离线设置与手部置信度调优</b></sub></td>
    </tr>
  </table>
</div>

---

## ✨ 核心特性

绝大多数手语翻译（SLT）开源项目依赖重型 RGB 视频网络和多卡 GPU，难以真正落地到普通手机上。**Lightweight-SRT** 从模型压缩到端侧交互全链路为**纯离线移动端**而设计：

- **零视觉上传，天然保护隐私**：手机仅在本地通过 MediaPipe Holistic 提取 **77 点 3D 骨架序列**（9 躯干 + 21 左手 + 21 右手 + 26 面部关键点），不向云端上传任何摄像头画面。
- **零重训 ONNX 图手术 + 静态 INT8 QDQ 量化**：骨骼向量化、33 层 BatchNorm 全量折叠、30 个 Einsum 重写为单次 2D MatMul GCN 并执行逐通道静态 INT8 QDQ 量化，声学模型从 `47.19 MiB` FP16 压缩至 **`29.84 MiB` INT8**，全面启用 **XNNPACK EP** 加速。
- **端侧实拍坐标对齐（`LiveSkeletonCanonicalizer`）**：解决手机竖屏 `90°/270°` 传感器坐标旋转、1:1 等比纵横比还原、肩宽基准框对齐（匹配 CSL-Daily 训练分布）、双向缺手线性插值以及去 EMA 模糊。
- **超快停手出字交互**：`80 ms` 推测解码、`180 ms` 放手 / `280 ms` 静止定稿、推测后尾帧冻结、CTC Prefix Beam **高置信度空白帧原地跳过（`P(blank) ≥ 0.995`）** 以及毫秒级 Greedy CTC 实时预览。
- **全离线 Gloss → 自然中文句**：端侧 **INT8 Pocket NeuralGlossLM（`3.49 MiB`）** 执行 N-best 最小贝叶斯风险（MBR）重打分，衔接零拷贝 KV-Cache 的 **INT8 中文 T5（`96.48 MiB`）** 与确定性 `CriticalSentenceGuard` 事实一致性护栏（守护数字、否定、人称、时间与核心论元）。

---

## 📦 下载并体验 Android APK

> [!TIP]
> 不想自己配环境编译？可直接前往 [**GitHub Releases（`v0.9.0-android-int8-xnnpack`）**](https://github.com/gfddmw/Lightweight-SRT/releases) 下载预编译 APK，安装到任意 **Android 7.0+（API 24+）** 手机即可断网离线体验。

---

## 🏗 系统架构

```mermaid
flowchart LR
    A["CameraX + MediaPipe Holistic 1.0<br/>77 点 3D 骨架 [1, 3, T, 77, 1]"] --> B["LiveSkeletonCanonicalizer<br/>竖屏扶正 + 等比还原 + 肩框对齐"]
    B --> C["声学模型 ST-GCN + Conformer3<br/>ONNX XNNPACK INT8 QDQ (29.84 MiB)"]
    C --> D["空白帧跳过 CTC Prefix Beam<br/>T=1.75, b=-0.40, beam=16, N=16"]
    D --> E["Pocket NeuralGlossLM<br/>ONNX INT8 MBR 重打分 (3.49 MiB)"]
    E --> F["中文 T5 Seq2Seq<br/>ONNX INT8 KV-Cache (96.48 MiB)"]
    F --> G["CriticalSentenceGuard<br/>关键事实一致性护栏 → 自然中文"]
```

### Android 端侧打包资产（零压缩 `noCompress` 直接 `mmap`）

全量模型均以纯 **ONNX Runtime Mobile 1.20.0** 零拷贝 `mmap` 加载（不向 `filesDir` 重复拷贝，已彻底移除历史 PyTorch Lite 依赖）：

| 端侧资产（`android/app/src/main/assets/`） | 精度 / 格式 | 体积 | 推理后端 | 用途 |
| :--- | :--- | ---: | :--- | :--- |
| `csl_daily_holistic77_conformer3_d7v2_int8_qdq.onnx` | 逐通道静态 INT8 QDQ | **29.84 MiB** | ORT Mobile + **XNNPACK** | 连续手语声学识别模型 |
| `gloss_lm_int8.onnx` | INT8 3 层 Causal Transformer | **3.49 MiB** | ORT Mobile CPU | N-best MBR 词序重打分 |
| `gloss_sentence_encoder_int8.onnx` + `decoder_int8.onnx` | INT8 MatMul + FP16 Emb | **96.48 MiB** | ORT Mobile CPU（KV-Cache） | 全离线 Gloss → 自然中文 T5 |
| `holistic_landmarker.task`（`holisticCanary`） | MediaPipe Vision Task | **13.05 MiB** | MediaPipe Tasks 1.0.0 | 单模型 77 点全身+双手+面部提取 |

---

## 📊 真机与数据集实测结果

### 1. 真机 50 条真实 `.mp4` 视频端侧全链路评测（`vivo V2528A`，骁龙 8s Gen 3）

在真机上通过 Android 仪器测试直接解码 **CSL-Daily Dev 前 50 条真实 `.mp4` 视频**（共 `275` 个标准 Gloss 词，**50/50 零失败**，`SRTPerf` 核实 50/50 全部启用 `ep=xnnpack` + `lm_active=true`）：

| 评测链路（完全相同的 50 条 Dev `.mp4`，`N = 275`） | WER ↓ | 词级正确率 (`1 - WER`) ↑ | 词命中率 (`1 - (S+D)/N`) ↑ | `S / D / I` | 整句全对 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **真机端侧全链路**（手机解码 `.mp4` → Android MediaPipe Holistic 15 FPS → XNNPACK INT8 + INT8 GlossLM MBR） | **29.45%** | **70.55%** | **72.36%** | `43 / 33 / 5` | **10 / 50 (20.0%)** |
| **同 50 条 PC 离线骨架上限**（30 FPS Python `skeletons77` → 同 INT8 模型与解码参数） | **25.09%** | **74.91%** | **75.64%** | `39 / 28 / 2` | **13 / 50 (26.0%)** |

- 真机视频端到端相比 PC 离线骨架仅高 **`+4.36 pp` WER**，50 条视频 **`0` 次左右手标签冲突**，`37/50 (74%)` 样本达到 `WER ≤ 34%`。

#### 真机推理耗时明细（`vivo V2528A`，中位视频时长 `4.43 s` / 重采样 `133` 帧）

| 阶段 | 中位数 (p50) | 均值 | 范围 (min–max) |
| :--- | ---: | ---: | ---: |
| **声学前向 `forward_ms`（XNNPACK INT8 QDQ）** | **138.5 ms** | 156.8 ms | `64 – 325 ms` |
| **GlossLM INT8 MBR 重打分 `lm_ms`** | **5.0 ms** | 5.0 ms | `2 – 11 ms` |
| **模型识别总耗时（声学 + CTC 解码 + LM）** | **195.5 ms** | 214.4 ms | `83 – 480 ms` |
| **实时摄像头短句（`<60` 帧，推测解码命中）** | **86 ms**（停手后 `0–1 ms` 出句） | — | — |

> *注：以上 50 条耗时采集于 `CtcPrefixBeamDecoder.kt` 加入高置信度空白帧跳过优化之前（优化前 `decode_ms` 中位数为 `37.5 ms`），空白帧跳过版本会进一步缩短解码耗时。*

---

### 2. CSL-Daily 全量基准（Dev-1077 INT8 & 盲测 Test-1176）

#### Dev-1077 端侧 INT8 QDQ 全量校验

| 端侧部署口径（`1,077` 句） | Dev-1077 WER ↓ | 词级正确率 ↑ | `S / D / I` | 全对句 | 桌面 4T 均值耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 纯声学 INT8 QDQ（`29.84 MiB`） | `35.42%` | `64.58%` | `1,821 / 852 / 222` | `110` | `87.9 ms` |
| **INT8 QDQ + INT8 GlossLM MBR（`+3.49 MiB`）** | **`35.35%`** | **`64.65%`** | `1,807 / 876 / 206` | **`111`** | `87.9 + 2.94 ms` |

#### Blind Test-1176 全链路端到端中文翻译（零 Test 调参，`1,176` 句 / `9,002` gloss / `17,323` 中文字符）

| 上游口径（FP16 基准，严格 Nested OOF 冻结解码） | Test WER ↓ | Raw BLEU-4 ↑ | Raw ROUGE-L ↑ | Guard 通过率 ↑ |
| :--- | :---: | :---: | :---: | :---: |
| Stage D5 单模型基线（`beam=10`） | `34.08%` | `19.03` | `49.31` | `83.59%` (`983`) |
| D5 Trajectory Soup（`ema_bn`） | `33.71%` | — | — | — |
| **Soup + Pocket ONNX GlossLM MBR** | **`33.50%`** (`-0.58 pp`, `P_imp=99.95%`) | **`19.35`** | **`49.69`** | **`84.18%` (`990`)** |
| Gold Gloss 上界（T5 INT8 `beam=2`） | `0.00%` | `28.76` | `61.00` | `85.63%` (`1,007`) |

---

## 🚀 快速开始

### 1. 编译与测试 Android 端

环境要求：**JDK 17+**、**Android SDK（compileSdk 35）**、**Gradle 8.13**。

```bash
cd android

# 运行全部 JVM 单元测试（CTC 解码、实时骨架对齐、端点检测、资产合约与 UI 测试）
gradle testHolisticCanaryDebugUnitTest

# 构建 Debug APK（默认 holisticCanary 单任务 Holistic Flavor）
gradle assembleHolisticCanaryDebug

# 构建按架构分包 APK（arm64-v8a 仅 178.51 MiB，较 universal 217.30 MiB 瘦身 38.79 MiB）
gradle assembleHolisticCanaryDebug -PsrtEnableAbiSplits=true

# 安装到已连接的安卓真机
adb install -r app/build/outputs/apk/holisticCanary/debug/app-holisticCanary-arm64-v8a-debug.apk
```

### 2. 纯 C++17 ONNX Runtime 推理引擎与 Benchmark（`cpp/`）

仓库现已内置独立的 **C++17 + CMake + ONNX Runtime C++ API** 端侧推理库、高置信空白帧跳过 CTC Prefix Beam 解码器、GlossLM N-best 重打分器与延迟 Profiling 工具（详见 [`cpp/README.md`](./cpp/README.md)；INT8 ONNX 权重也已同步镜像至 [Hugging Face](https://huggingface.co/gfddmw1/Lightweight-SRT-CSL-ONNX)）：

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

### 3. Python 量化导出、离线评测与真机视频评测

环境要求：**Python 3.10+**，`torch`、`onnx`、`onnxruntime`、`numpy`、`scipy`、`pytest`、`pyyaml`。

```bash
pip install torch torchvision onnx onnxruntime numpy scipy pytest pyyaml

# 1. 运行 Python 单元测试（INT8 图手术、UltraLightCSLR、GlossLM、后端安全）
python -m pytest tests/test_fast_onnx_and_ultralight.py tests/test_neural_gloss_lm_onnx.py tests/test_trajectory_soup.py -q

# 2. 零重训图手术 + 静态 INT8 QDQ ONNX 导出
python scripts/deploy/fast_acoustic_onnx.py --checkpoint <best_model_by_dev_wer.pt> --output-dir output/stage_d7v2_fast_int8_onnx

# 3. 在全量 CSL-Daily Dev-1077 上评测 INT8 QDQ + INT8 GlossLM MBR
python scripts/evaluation/evaluate_fast_onnx_dev.py

# 4. 通过 ADB 在真机上跑真实 .mp4 视频端侧评测
python scripts/evaluation/run_android_csl_daily_evaluation.py \
  --mode video --split dev --limit 50 --batch-size 5 \
  --front-end holistic_canary --evaluation-semantics quality_whole_clip \
  --video-sequence-mode whole_clip_aligned --video-target-fps 15 \
  --video-pose-interval 1 --video-face-interval 1
```

---

## 📁 仓库目录结构

```text
Lightweight-SRT/
├── android/
│   ├── app/
│   │   ├── src/main/assets/                 # 端侧 INT8 ONNX 模型（声学/GlossLM/T5）、词表与 manifest
│   │   ├── src/holisticCanary/assets/       # MediaPipe holistic_landmarker.task
│   │   ├── src/main/java/com/example/srt_app/
│   │   │   ├── camera/                      # CameraX 采集与帧率调度
│   │   │   ├── ml/                          # ONNX XNNPACK 引擎、空白帧跳过 CTC、MBR、实时骨架对齐与护栏
│   │   │   ├── ui/                          # Jetpack Compose 界面、设计 Token、面对面弹窗与骨架平滑
│   │   │   └── utils/                       # 设置、DataStore 与认证工具
│   │   ├── src/test/                        # JVM 单元测试
│   │   └── src/androidTest/                 # 真机 .mp4 视频评测与 UI 仪器测试
│   ├── DESIGN.md & design-system/           # 设计 Token 体系（DTCG JSON / CSS / Compose 生成器）
│   └── aliyun_backend/                      # 可选阿里云函数后端（加盐哈希、签名 JWT、防越权校验）
├── configs/                                 # 训练与模型配置
├── cpp/                                     # 纯 C++17 ONNX Runtime 推理引擎、空白帧跳过 CTC 解码器、CTest 单测与延迟 Benchmark
├── docs/                                    # 架构设计与评测规范文档
├── scripts/
│   ├── deploy/                              # INT8 图手术、GlossLM、T5 与 UltraLightCSLR 导出脚本
│   ├── evaluation/                          # Dev/Test 评测、Trajectory Soup、ADB 真机视频评测调度器
│   ├── feature_extraction/                  # 77 点骨架提取与多教师缓存构建
│   └── train/                               # 多教师蒸馏与 UltraLightCSLR 蒸馏训练流水线
├── src/
│   ├── common/                              # 数据集、数据增强与词表工具
│   ├── student_model/                       # ST-GCN / Conformer / UltraLightCSLR / CTC & MBR 解码器
│   └── teacher_model/                       # 教师模型定义与早期 WLASL I3D 参考模块
└── tests/                                   # Python 单元测试集
```

---

## 🗺 路线图

- [x] 多教师蒸馏 + Trajectory Soup + Pocket GlossLM MBR（盲测 Test-1176 WER `33.50%`）
- [x] 零重训 ONNX 图手术 + 逐通道静态 INT8 QDQ（`29.84 MiB`）+ XNNPACK EP（真机 p50 `138.5 ms`）
- [x] 实拍 `LiveSkeletonCanonicalizer` + 空白帧跳过 CTC 解码器 + 清理旧版 PyTorch Lite（`v0.9.0`）
- [x] 真机 50 条真实 `.mp4` 全链路实测（WER `29.45%`，零失败）
- [x] 独立 C++17 ONNX Runtime 推理引擎、空白帧跳过 CTC 解码器与多线程延迟 Benchmark（`cpp/`）
- [x] 支持 Gradle `arm64-v8a` / `armeabi-v7a` ABI 分包构建（`-PsrtEnableAbiSplits=true`）
- [ ] 配合 T5 INT4 / 轻量蒸馏将安装包进一步瘦身至 `~100 MiB` 内
- [ ] 预览界面上半身取景引导框 + 手部追踪质量指示灯
- [ ] 重启 `UltraLightCSLR` 超轻量蒸馏（目标声学前向 `< 25 ms`、模型体积 `~5 MiB`）
- [ ] 补齐壁钟 `endpoint` 实时切句评测与手机实拍多场景小基准集

---

## 🙏 致谢

- 感谢 [CSL-Daily 数据集](https://ustc-slr.github.io/datasets/2021_csl_daily/) 为连续中国手语识别与翻译研究提供公开基准。
- 感谢 [MediaPipe Tasks](https://developers.google.com/mediapipe) 与 [ONNX Runtime Mobile (XNNPACK)](https://onnxruntime.ai/) 提供高性能端侧推理基础设施。

如果 **Lightweight-SRT** 对你的研究、无障碍应用或端侧 AI 部署有帮助，欢迎点一个 ⭐ **Star** 支持！
