# Android MediaCodec 视频评测链路实施计划

> **For agentic workers:** Execute this plan task-by-task and keep the checkboxes current.

**Goal:** 将 Android 视频评测从逐帧随机 seek 改为 `MediaCodec` 顺序解码，以 15 FPS 抽帧，并输出细粒度进度和各预处理阶段耗时。

**Architecture:** 使用 `MediaExtractor + MediaCodec + ImageReader` 顺序读取视频，仅将采样命中的输出帧渲染为 Bitmap。MediaPipe Hand/Pose/Face 保持 VIDEO 模式；抽样帧进入现有重采样和端点检测会话。解码器、三个 landmarker、重采样和端点检测分别累计耗时并写入设备结果 JSON。

**Tech Stack:** Kotlin, Android MediaCodec/MediaExtractor/ImageReader, MediaPipe Tasks Vision, JUnit 4.

---

## Task 1: 抽帧策略与分阶段计时接口

**Files:**
- Create: `android/app/src/main/java/com/example/srt_app/ml/evaluation/VideoFrameSamplingPolicy.kt`
- Modify: `android/app/src/main/java/com/example/srt_app/ml/evaluation/HolisticEvaluationSession.kt`
- Create: `android/app/src/test/java/com/example/srt_app/ml/evaluation/VideoFrameSamplingPolicyTest.kt`
- Modify: `android/app/src/test/java/com/example/srt_app/ml/evaluation/HolisticEvaluationSessionTest.kt`

- [x] 先写 15 FPS 抽帧策略和会话分阶段计时的失败测试。
- [x] 实现基于 PTS 的抽帧策略，避免依赖固定源帧率。
- [x] 在会话内分别累计重采样与端点检测耗时。
- [x] 运行相关 JVM 单元测试。

## Task 2: MediaCodec 顺序解码器

**Files:**
- Create: `android/app/src/androidTest/java/com/example/srt_app/evaluation/SequentialMediaCodecVideoDecoder.kt`
- Modify: `android/app/src/androidTest/java/com/example/srt_app/evaluation/CslDailyVideoPipeline.kt`

- [x] 使用 `MediaExtractor` 选择视频轨并顺序喂入 `MediaCodec`。
- [x] 使用 `ImageReader` 接收采样命中的 RGBA 输出帧。
- [x] 默认目标帧率设为 15 FPS，并保留真实解码帧数与抽样帧数。
- [x] 每处理 10 个抽样帧报告一次 PTS、帧数和阶段累计耗时。
- [x] 分别累计 decode、Hand、Pose、Face、resampling、endpoint detection 耗时。

## Task 3: 结果 JSON 与验证

**Files:**
- Modify: `android/app/src/androidTest/java/com/example/srt_app/evaluation/CslDailyDeviceEvaluationTest.kt`

- [x] 将视频进度日志接入 instrumentation 输出。
- [x] 在每条记录中写入 sampled_frames 和六项阶段耗时。
- [x] 运行 JVM 测试、Android test Kotlin 编译及现有 Python 测试。
- [ ] 若设备在线，安装新 APK 并用单个短视频执行冒烟测试。
