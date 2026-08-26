# CSL-Daily Android 端侧评测

该机制在真实 Android 设备上运行 APK 中的
`csl_daily_holistic77_residual020_v1.ptl`，输出逐样本预测和语料级指标。

## 两种评测模式

`features` 模式读取 `processed/csl_daily/skeletons77/*.npy` 的前三个 joint
通道，转换成明确的小端 `[3,T,77]` 格式后传到手机：

```text
holistic77 joints → PyTorch Lite → CTC prefix beam → gloss 序列
```

它用于判断 checkpoint、导出的 `.ptl`、Android Lite 解释器和 Kotlin CTC
解码之间是否一致，不包含 MediaPipe 和端点检测误差。

`video` 模式读取 `data/CSL/video/*.mp4`，在手机上执行：

```text
原始视频 → MediaMetadataRetriever → MediaPipe hand/pose/face
        → 77 点组装 → 30 FPS 重采样 → 端点检测/序列缓冲
        → PyTorch Lite → CTC prefix beam → gloss 序列
```

视频 EOF 会强制刷新最后一段；若端点检测将一个视频切成多段，各段预测按时间顺序拼接。

## 前置条件

- Android 手机已开启 USB 调试并通过 `adb devices` 授权。
- 本地具有 CSL-Daily 标注和相应视频或 `skeletons77` 特征。
- 能通过 Android Studio、仓库 wrapper 或 `--gradle` 指定的 Gradle 8.13 构建 APK。
- 手机需要足够空间容纳一个批次。脚本默认每批 1 个样本，让每条样本在独立
  instrumentation 进程中运行，规避旧版 PyTorch Lite 重复 `forward` 停滞。
- 导出的 `.ptl` 必须使用与 APK 中 `pytorch_android_lite` 相同的 PyTorch
  `1.13.1.x` 工具链生成。导出脚本会拒绝 PyTorch 2.x 导出，APK 也会在加载
  原生模型前校验 manifest，避免因字节码/运行时不兼容而无限等待。

## 运行命令

先用固定特征做 10 条烟测：

```powershell
python scripts/evaluation/run_android_csl_daily_evaluation.py `
  --mode features --split test --limit 10
```

再用原始视频做完整链路烟测：

```powershell
python scripts/evaluation/run_android_csl_daily_evaluation.py `
  --mode video --split test --limit 10
```

评测默认使用 `--batch-size 1`，让每个样本独立启动和回收：

```powershell
python scripts/evaluation/run_android_csl_daily_evaluation.py `
  --mode features --split test --limit 10 --batch-size 1 `
  --instrumentation-timeout-seconds 120
```

## 运行日志

脚本会立即打印每一步，而不是等批次结束后一次性显示，包括：

- ADB 与设备选择；
- Gradle 构建、两个 APK 的安装进度；
- 每个 manifest、视频或特征文件的传输和私有目录复制；
- 端侧模型初始化；
- 初始化的 `manifest_validation`、`torch_thread_configuration`、
  `model_asset_prepare`、`lite_module_load`、`vocabulary_load` 和
  `warmup_forward` 阶段；
- 每条样本的 `sample_start`、`sample_done` 或 `sample_error`；
- 长时间无新输出时每 5 秒打印一次 `RUNNING ... heartbeat`；
- 每个 instrumentation 批次的硬超时（默认 120 秒）。超时时会打印 `TIMEOUT`，
  强制停止目标应用；默认自动重试一次（`--max-batch-attempts 2`），仍失败则
  记录为失败样本并继续，不会中止整个测试集。设超时为 `0` 可禁用该保护；
- 每完成一个批次都会原子更新输出 JSON，并以 `complete: false` 标记中间结果；
  全部结束后改为 `complete: true`，因此中途断线或按 `Ctrl+C` 也不会丢失此前结果；
- 结果 JSON 回传、设备临时目录清理和最终指标写入。

端侧执行耗时较长时，只要持续出现 heartbeat 就表示命令仍在运行。按 `Ctrl+C`
会终止主机侧子进程并打印 `INTERRUPT`，再次运行时脚本会重新安装评测 APK 和重建批次。

评测整个测试集：

```powershell
python scripts/evaluation/run_android_csl_daily_evaluation.py `
  --mode video --split test --limit 0 --batch-size 8 `
  --output output/android_video_test_evaluation.json
```

有多个设备时使用 `--device <adb-serial>`。若 APK 和 instrumentation APK
已经安装，可加 `--skip-build`。若项目没有 wrapper，可用
`--gradle C:\path\to\gradle.bat`。

脚本会从 `ANDROID_SDK_ROOT`、`ANDROID_HOME`、`PATH` 或
`android/local.properties` 自动定位 ADB。所有评测文件只暂存在目标应用私有目录；
`--keep-device-files` 可保留失败批次用于诊断。

## 输出指标

- `wer = (S + D + I) / N`：语料级错词率，越低越好。
- `evaluated_exact_sentence_accuracy`：成功执行样本中的整句完全正确率。
- `overall_exact_sentence_accuracy`：以全部请求样本为分母，端侧失败也算错误。
- `failure_rate`：视频解码、MediaPipe、模型或文件读取失败比例。
- `latency_ms`：每个样本完整端侧处理耗时的 mean、P50、P95、min 和 max。
- 每条记录还包含 token IDs、置信度、预处理/模型耗时、切分段数、视频帧数、
  检出手的帧数以及因少于 32 帧而丢弃的短片段数。

失败样本不会被悄悄当作空预测加入 WER；它们单独计入失败率，并在总体句准率中算错。
因此报告应同时查看 WER、总体句准率和失败率。

## 结果解释

建议先运行 `features`，再运行 `video`：

- `features` 与电脑端接近、`video` 明显变差：问题主要在 MediaPipe、左右手映射、
  视频方向、重采样或端点检测。
- 两者都明显变差：优先检查 `.ptl` 导出、输入坐标契约、词表和 CTC 参数。
- CSL-Daily `video` 评测覆盖完整软件链路，但不覆盖手机摄像头的光照、距离、抖动和
  视角域偏移；最终仍需额外采集手机实拍测试集。
