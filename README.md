# Lightweight-SRT

基于多教师知识蒸馏与全离线 ONNX 推理的移动端实时连续手语识别与翻译系统（CSL-Daily + Android）。

## 1. 项目概览

本项目面向移动设备端侧离线部署场景，构建了一套完整的**实时连续手语识别（CSLR）与自然中文翻译（SLT）**端到端系统：

- **骨架前端（零视觉上传、低隐私风险）**：Android CameraX + MediaPipe Holistic 提取 **77 点 3D 骨架序列** `[1, 3, T, 77, 1]`（双手 + 躯干 + 关键面部点）。
- **连续手语声学识别模型**：`FourPartMultiStreamSTGCN` + 3 层 Transformer/Conformer 序列头（`30.83M` 参数），通过多教师知识蒸馏与同轨迹权重平均（`ema_bn` Trajectory Soup）训练，导出为 **ONNX Runtime Mobile FP16（`47.19 MiB`）**。
- **端侧 Pocket Gloss LM + MBR 重打分**：轻量 3 层 Causal Transformer `NeuralGlossLM`（**FP16 ONNX，`4.87 MiB`**），在 CTC Prefix Beam Search 产出的 `N=16` 候选上执行**最小贝叶斯风险（MBR）重打分**，与 Python 端数学 bit-for-bit 对齐。
- **全离线 Gloss → 自然中文句级翻译**：缓存式 Encoder-Decoder INT8 量化 Chinese T5（**`96.47 MiB`**，`beam=2`）配合确定性 `CriticalSentenceGuard` 关键事实一致性护栏（覆盖数字、否定、人称、时间与基础论元角色）。

```mermaid
flowchart LR
    A["CameraX + MediaPipe Holistic<br/>77 点 3D 骨架 [1,3,T,77,1]"] --> B["声学单模型 ONNX FP16<br/>D5 Trajectory Soup (47.19 MiB)"]
    B --> C["CTC Prefix Beam Search<br/>T=1.75, b=-0.40, beam=16, N-best=16"]
    C --> D["Pocket NeuralGlossLM ONNX FP16<br/>N-best MBR 重打分 (4.87 MiB)"]
    D --> E["Chinese T5 INT8 ONNX<br/>Encoder + Cached Decoder (96.47 MiB)"]
    E --> F["CriticalSentenceGuard<br/>关键事实一致性校验 → 中文译文"]
```

---

## 2. 核心实测结果（CSL-Daily Blind Test-1176）

所有超参数均严格在 **Dev-1077 两阶段解耦严格 Nested 2-Fold OOF** 上冻结，**零 Test 调参**，并在 CSL-Daily 盲测集（`1,176` 句 / `9,002` gloss tokens / `17,323` 中文字符）上一次性冻结评测。

### 2.1 连续手语识别（Gloss WER）

| 系统口径 | Test-1176 WER | 错误词数 (`9,002`) | `S / D / I` | 全对句 | 相对基线变化 (95% CI, `P_imp`) |
|:---|---:|---:|---:|---:|:---|
| 现网单模型基线（Stage D5, `beam=10`） | `34.08%` | `3,068` | `1,949 / 854 / 265` | `143` | 基准锚点 |
| **D5 Trajectory Soup（纯声学单模型）** | **`33.71%`** | `3,035` (`-33`) | `1,955 / 789 / 291` | `152` | **`-0.37 pp`** (`[-0.70, -0.03]`, `98.38%`) |
| **Soup + Pocket ONNX Gloss LM MBR** | **`33.50%`** | **`3,016` (`-52`)** | `1,936 / 814 / 266` | **`156`** | **`-0.58 pp`** (`[-0.92, -0.24]`, **`99.95%`**) |

> 冻结解码配置：`temperature=1.75`, `blank_bias=-0.40`, `beam_width=16`, `token_top_k=12`；Pocket Gloss LM MBR：`nbest_size=16`, `lm_weight=0.025`, `word_bonus=0.10`, `posterior_scale=0.50`。

### 2.2 全链路端到端中文翻译（接入 APK 内置 T5 INT8 ONNX，`beam=2`）

使用与 Android 端完全一致的 `ChineseT5Tokenizer`（已通过 12/12 无候选 fixture 精确对齐校验）和 APK 打包的 `gloss_sentence_encoder_int8.onnx` / `gloss_sentence_decoder_int8.onnx` 在 Test-1176 上联合评测：

| 上游输入口径 | Raw BLEU-1 / 2 / 3 / 4 | Raw ROUGE-L | Raw CER | Guard 通过率 (`1,176`) | Guarded BLEU-4 / ROUGE-L | 句级耗时（桌面 4T 均值） |
|:---|---:|---:|---:|---:|---:|---:|
| D5 基线（`34.08%` WER） | `46.63 / 34.69 / 25.31 / 19.03` | `49.31` | `65.84%` | `83.59%` (`983`) | `15.34 / 42.19` | `29.1 ms` |
| **Soup + Pocket LM MBR（`33.50%` WER）** | **`46.86 / 34.99 / 25.64 / 19.35`** | **`49.69`** | **`65.45%`** | **`84.18%` (`990`)** | **`15.64 / 42.50`** | **`29.9 ms`** |
| Gold Gloss（真实标注上界） | `57.94 / 45.86 / 35.85 / 28.76` | `61.00` | `54.44%` | `85.63%` (`1,007`) | `24.02 / 53.18` | `32.0 ms` |

- 相比旧 D5 链路，端到端 RAW 字符错误率再降 **`-0.39 pp`**（`-67` 字符编辑错误，`147` 句改善 vs `112` 句退化，`P_imp = 91.90%`），BLEU-4 提升 **`+0.32`**，ROUGE-L 提升 **`+0.38`**，Guard 通过句增加 **`+7` 句**。

### 2.3 Android 端侧打包资产（零压缩 `STORED` 直接 `mmap`）

| 端侧资产（`android/app/src/main/assets/`） | 精度/格式 | 体积 | 桌面 4 线程推理均值 | 一致性校验 |
|:---|:---|---:|---:|:---|
| `csl_daily_holistic77_conformer3_d7v2_fp16.onnx` | FP16 权重 / FP32 I/O | `47.19 MiB` | `209.2 ms`（Test-20） | Test-20 贪心 `0/20` 差异 |
| `gloss_lm_fp16.onnx` | FP16 Causal Transformer | `4.87 MiB` | `5.48 ms`（N=16） | N-best=16 最大差 `1.11e-2` |
| `gloss_sentence_encoder_int8.onnx` + `decoder_int8.onnx` | INT8 MatMul + FP16 Emb | `96.47 MiB` | `29.9 ms`（`beam=2`） | FP32 精确对齐 `24/24` |
| `holistic_landmarker.task`（`holisticCanary` flavor） | MediaPipe Task | `13.05 MiB` | 实时 15–24 FPS | 77 点标准拓扑 |

---

## 3. 项目目录结构

```text
Lightweight-SRT/
├── android/
│   ├── app/
│   │   ├── src/main/assets/                 # 端侧 ONNX 模型、词表与 manifest
│   │   ├── src/main/java/com/example/srt_app/
│   │   │   ├── camera/                      # CameraX 采集与帧调度
│   │   │   ├── ml/                          # ONNX 声学/GlossLM/T5 引擎、CTC/MBR 解码、语义护栏
│   │   │   ├── ui/                          # Jetpack Compose 界面与 ViewModel
│   │   │   └── utils/                       # 认证、设置与 OSS 客户端
│   │   ├── src/test/                        # 190 项 JVM 单元测试（解码/MBR/Tokenizer/合约）
│   │   └── src/androidTest/                 # 真机延迟、精度与 UI 仪器测试
│   └── aliyun_backend/                      # 阿里云函数后端（加盐哈希、签名 JWT、防越权校验）
├── configs/                                 # 训练与模型配置
├── data/                                    # CSL-Daily / 合约测试集元数据
├── docs/                                    # 架构设计与实验规划文档
├── scripts/
│   ├── deploy/                              # ONNX 导出脚本（声学、NeuralGlossLM、Chinese T5）
│   ├── evaluation/                          # Trajectory Soup、Nested OOF、冻结盲测与端到端 T5 评测
│   ├── feature_extraction/                  # 骨架提取与多教师缓存构建
│   └── train/                               # 蒸馏训练与流水线调度脚本
├── src/
│   ├── common/                              # 数据集、增强、教师缓存与词表工具
│   ├── student_model/                       # ST-GCN / Conformer / 蒸馏损失 / CTC & MBR 评估
│   └── teacher_model/                       # 教师模型定义与历史 WLASL I3D 模块
└── tests/                                   # Python 单元测试（蒸馏、缓存、解码、安全后端）
```

---

## 4. 快速开始与复现指南

### 4.1 Python 训练与评测环境

推荐使用 Python 3.10+（CUDA 11.8/12.x），核心依赖：

```bash
pip install torch torchvision onnx onnxruntime numpy scipy pytest pyyaml
```

常用验证与评测命令：

```bash
# 1. 运行 Python 核心单元测试（含后端安全、Trajectory Soup、ONNX LM、蒸馏与评测流水线）
python -m pytest tests/test_aliyun_backend_security.py tests/test_trajectory_soup.py tests/test_neural_gloss_lm_onnx.py tests/test_stage_d7_pipeline.py -q

# 2. 同轨迹 Checkpoint Soup（ema_bn 模式，Dev-1077 严格 2-Fold OOF）
python scripts/evaluation/run_trajectory_soup.py --work-dir <run_work_dir> --top-k 5 --bn-mode ema_bn --output-dir <out_dir>

# 3. 导出端侧 Pocket NeuralGlossLM (FP16 / INT8 ONNX)
python scripts/deploy/export_neural_gloss_lm_onnx.py --output-dir output/stage_d7_p1_gloss_lm_onnx

# 4. 导出声学模型与 T5 ONNX
python scripts/deploy/export_onnx_models.py --recognizer-checkpoint <ckpt.pt> --recognizer-stem csl_daily_holistic77_conformer3_d7v2 --recognizer-only

# 5. 运行 Test-1176 全链路端到端中文翻译评测（APK 内置 T5 INT8 ONNX）
python scripts/evaluation/evaluate_end_to_end_t5_onnx_test.py
```

### 4.2 Android 构建与单元测试

Android 工程使用 Gradle 8.13 + Kotlin + Jetpack Compose，包含 `holisticCanary`（默认，单任务 Holistic）与 `threeTasks`（三任务回退）两个前端 Flavor：

```bash
cd android

# 运行全量 JVM 单元测试（48 suites / 190 tests）
gradle testHolisticCanaryDebugUnitTest

# 构建 Debug APK
gradle assembleHolisticCanaryDebug

# 构建开启 R8 混淆与资源压缩的 Release APK
gradle assembleHolisticCanaryRelease
```

---

## 5. 历史模块说明

仓库仍保留早期 **WLASL2000 孤立词识别**（I3D 教师 → ST-GCN / Shift-GCN + 结构化剪枝）的训练与剪枝脚本（`src/student_model/distillation/`、`scripts/deploy/prune_student_model.py`、`configs/student/st_gcn/wlasl2000/`），可供消融对比与历史实验复现。
