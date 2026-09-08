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
原始视频 → MediaCodec 顺序解码 → 10–15 FPS 抽帧
        → MediaPipe hand/pose/face（默认 1/3/5 帧频）
        → 77 点组装 → 30 FPS 重采样 → 端点检测/序列缓冲
        → PyTorch Lite → CTC prefix beam → gloss 序列
```

生产端点评测会对 body、左右手和 face 分部位执行因果缺失填充。短暂丢手不会立即
切断句子；手部最多保持 800 ms，body/face 最多保持 500 ms，然后仍由 700 ms
稳定端点规则完成句子。视频 EOF 会强制刷新最后一段；若端点检测将一个视频切成
多段，各段预测按时间顺序拼接。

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

优化后的生产前端默认使用 15 FPS、Pose 每 3 个采样帧运行一次、Face 每 5 个
采样帧运行一次。可在速度/精度 A/B 时显式指定：

```powershell
python scripts/evaluation/run_android_csl_daily_evaluation.py `
  --mode video --split test --limit 10 `
  --video-target-fps 12 `
  --video-pose-interval 3 `
  --video-face-interval 5
```

HandLandmarker 的阈值可以独立调整，不会改变 Pose/Face 的 0.5 阈值。首次运行先构建并
安装新 APK；随后在完全相同的 10 条视频上比较 0.50、0.40 和 0.30：

```powershell
python scripts/evaluation/run_android_csl_daily_evaluation.py `
  --mode video --split test --limit 10 --batch-size 1 `
  --video-sequence-mode endpoint --video-target-fps 15 `
  --video-pose-interval 3 --video-face-interval 5 `
  --hand-detection-confidence 0.5 `
  --instrumentation-timeout-seconds 180 `
  --output output/android_hand_confidence_050_test10.json

python scripts/evaluation/run_android_csl_daily_evaluation.py `
  --mode video --split test --limit 10 --batch-size 1 `
  --video-sequence-mode endpoint --video-target-fps 15 `
  --video-pose-interval 3 --video-face-interval 5 `
  --hand-detection-confidence 0.4 `
  --instrumentation-timeout-seconds 180 --skip-build `
  --output output/android_hand_confidence_040_test10.json

python scripts/evaluation/run_android_csl_daily_evaluation.py `
  --mode video --split test --limit 10 --batch-size 1 `
  --video-sequence-mode endpoint --video-target-fps 15 `
  --video-pose-interval 3 --video-face-interval 5 `
  --hand-detection-confidence 0.3 `
  --instrumentation-timeout-seconds 180 --skip-build `
  --output output/android_hand_confidence_030_test10.json
```

选择时先比较 `wer`，再检查 `hand_observation_rate.two_hands` 是否提高以及
`latency_ms` 是否明显恶化。不要仅因检出帧数增加就采用更低阈值：误检也可能增加
错误手部轨迹。当前生产默认仍保持 0.5，只有公平 A/B 证明 0.4 或 0.3 更优后再修改。

评测默认使用 `--batch-size 1`，让每个样本独立启动和回收：

```powershell
python scripts/evaluation/run_android_csl_daily_evaluation.py `
  --mode features --split test --limit 10 --batch-size 1 `
  --instrumentation-timeout-seconds 120
```

需要在新设备上重新选择 PyTorch native 线程数时，可分别传入
`--torch-threads 1` 到 `--torch-threads 4`。比较时必须使用相同样本与批大小，
并同时确认逐样本 `token_ids` 不变。例如：

```powershell
python scripts/evaluation/run_android_csl_daily_evaluation.py `
  --mode features --split test --limit 10 --batch-size 10 `
  --torch-threads 4 --skip-build `
  --output output/android_features_threads4_test10.json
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
  --mode video --split test --limit 0 --batch-size 1 `
  --video-sequence-mode endpoint `
  --video-target-fps 15 `
  --video-pose-interval 3 --video-face-interval 5 `
  --hand-detection-confidence 0.5 `
  --instrumentation-timeout-seconds 120 `
  --resume `
  --output output/android_video_endpoint_optimized_full_test.json
```

第一次运行不要加 `--skip-build`，确保新 APK 和 instrumentation APK 已安装。若长测
被中断，使用完全相同的命令并加上 `--skip-build`（命令中已包含 `--resume`）；脚本会
校验模式、样本范围、FPS、Pose/Face 间隔与 Hand 阈值，然后跳过输出 JSON 中已经完成的前缀，
不会从第一条重新开始。

## Android 与电脑 77 点特征对齐

以下命令在相同 100 条视频上导出 Android 原始采样特征和送入模型的修复后特征，
并与 `processed/csl_daily/skeletons77` 自动比较：

```powershell
python scripts/evaluation/run_android_csl_daily_evaluation.py `
  --mode video --split test --limit 100 --batch-size 1 `
  --video-sequence-mode whole_clip_aligned `
  --video-target-fps 15 `
  --video-pose-interval 3 --video-face-interval 5 `
  --hand-detection-confidence 0.5 `
  --feature-alignment-dir output/android_feature_alignment_test100 `
  --output output/android_video_alignment_test100.json
```

目录中的 `feature_alignment_summary.json` 分别报告 raw/model 两层，并按 body、
left_hand、right_hand、face 给出缺失率、MAE、RMSE、余弦相似度、比较帧数和帧数差。
特征导出只在指定 `--feature-alignment-dir` 时启用，不影响日常评测和正式应用。

## 手机实拍数据

实拍视频目录中的文件名需与标注 ID 对应，例如 `capture_0001.mp4`，标注可写为：

```json
{
  "capture_0001": {"split": "test", "gloss": "我 想 学习 手语"}
}
```

评测命令：

```powershell
python scripts/evaluation/run_android_csl_daily_evaluation.py `
  --mode video --split test --limit 0 --batch-size 1 `
  --annotations data/phone_capture/annotations.json `
  --video-dir data/phone_capture/video `
  --video-sequence-mode endpoint `
  --video-target-fps 15 `
  --resume `
  --output output/android_phone_capture_evaluation.json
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
- `real_time_factor`：完整处理耗时除以视频时长；小于或等于 1 才达到实时处理。
- `pipeline_task_frames`：Hand、Pose、Face 实际执行的帧数，用于验证分频是否生效。
- `hand_observation_frames`：每条视频的左手、右手、双手同时检出帧数，以及
  handedness 标签冲突后按横向位置恢复的帧数。
- `hand_observation_rate`：上述四项除以 HandLandmarker 执行帧数后的覆盖率，适合
  比较时长不同的视频和不同阈值。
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
