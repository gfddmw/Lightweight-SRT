# 安卓本机中文句子生成

后续中文预训练 T5 优化的结构、数据与验证说明见 [安卓中文预训练模型优化](android-pretrained-chinese-sentences.md)。本文保留最初 GRU 原型的记录与复现方法。

2026-10-31：训练并打包一个专用的 gloss→中文小模型。摄像头关键点、CTC 识别、中文生成都在本机运行；连续译文仍逐句追加、朗读、复制和清空。

## 使用

1. 安装 `deliverables/android-offline-sentences-20261031/Lightweight-SRT-offline-sentences-debug.apk`。应用 ID 与原版相同，可覆盖安装；保留原有应用数据。
2. 在译文面板设置中确认选择“本机离线”。新增模式的默认值为离线，旧版在线密钥可以保留，但不用于离线生成。
3. 表达完整的一句手语，停顿或点击“完成这句”。生成后的中文会追加到译文面板。
4. 离线模型没有 API 调用，也不使用在线服务兜底。失败或过长的句子会保留为可重试条目。可在设置中主动切换“在线 API”。

本包不包含用户 API 密钥。它是研究用 Debug 包；完成本轮训练与打包并不代表语义正确率已达可用标准。识别错误、数字、人称、否定和句子重排仍可能出错，不应把关键词被保留视为句意正确。

## 模型与数据

- 2 层双向 GRU 编码器、加性注意力、GRU 解码器和字符复制机制，约 353 万参数；嵌入维度 192、隐藏维度 256。
- gloss 先按词分隔，再拆成字符；词边界以独立 `<sep>` 标记保存。输出为中文字符序列，不展示未经生成的 gloss 拼接结果。
- 仅使用 CSL-Daily Train 的 18,401 条标注（6,595 种不同 gloss/中文配对）训练和建词表；不下载预训练大模型。
- Dev 1,077 条用于 checkpoint 选择；Test 不参与训练和选择。两种早期试验的权重与日志保留于 `work_dir/gloss_sentence_small_20261031/` 和 `work_dir/gloss_sentence_copy_20261031/`，交付使用后者。
- 输入最长 128 个 token（包含词边界与 EOS），输出最多 64 步。安卓遇到过长输入或缺少 EOS 的输出会报错，不静默截断成成功译文。
- 训练时对部分 Train 输入加入少量删除、替换、重复，帮助适应识别噪声；这不能代替真实 CTC 错误分布的训练。

## 导出与部署

训练使用本机 PyTorch 2.7 CUDA。导出使用项目内 PyTorch 1.13.1 CPU，与现有 Android Lite 库版本一致。安卓每次输入一个未补零的句子；导出移除仅训练批处理需要的 PackedSequence 路径。

24 条覆盖短、中、长输入的 Dev 样本先在训练环境生成 token 级基准，再在真正的 Lite 解释器中逐条核对；失败时导出停止。模型、词表、checkpoint 及来源哈希记录在 `gloss_sentence_manifest.json`，安卓加载时校验模型与词表 SHA-256。

三个生产资源：

- `android/app/src/main/assets/gloss_sentence_small.ptl`
- `android/app/src/main/assets/gloss_sentence_vocab.json`
- `android/app/src/main/assets/gloss_sentence_manifest.json`

模型在专用线程加载和生成，由 ViewModel 持有。原 CTC 模型与识别队列保留，连续句子按顺序处理。

## 复现

在仓库根目录执行（本机已配置的 Python 路径）：

```powershell
E:\python\python.exe scripts/train/train_gloss_sentence.py --output-dir work_dir/gloss_sentence_copy_20261031 --epochs 40 --batch-size 96 --embedding-dim 192 --hidden-dim 256 --patience 10 --copy-attention
E:\python\python.exe scripts/evaluation/select_offline_sentence_decoder.py --training-dir work_dir/gloss_sentence_copy_20261031 --output output/offline-sentence-export-20261031/dev-decoder-selection.json
E:\python\python.exe scripts/deploy/export_gloss_sentence.py --training-dir work_dir/gloss_sentence_copy_20261031 --output-dir output/offline-sentence-export-20261031 --prepare-fixtures --decoder-selection output/offline-sentence-export-20261031/dev-decoder-selection.json
.tools/python310/python.exe scripts/deploy/export_gloss_sentence.py --training-dir work_dir/gloss_sentence_copy_20261031 --output-dir output/offline-sentence-export-20261031
.tools/python310/python.exe scripts/evaluation/evaluate_offline_sentence.py --assets-dir output/offline-sentence-export-20261031 --output-dir output/offline-sentence-evaluation-20261031
```

导出器要求存在正常训练完成标记；再次训练请另选目录，避免覆盖已冻结交付。需要续训时使用 `--resume`。

安卓软件检查与构建，在 `android/` 下执行：

```powershell
gradle :app:testHolisticCanaryDebugUnitTest :app:assembleHolisticCanaryDebug :app:assembleHolisticCanaryDebugAndroidTest --console=plain
```

已增加真机原生模型测试 `LocalSentenceGeneratorDeviceTest`。测试 APK 的 assets 需包含导出的 `runtime-parity-fixtures.json`；接上设备后可用 `connectedHolisticCanaryDebugAndroidTest` 并限定该类运行。没有连接设备时，编译通过不能表述为真机推理验证通过。

## 结果解释

最终训练日志、冻结导出清单、同一批 100 条 Test 的真实识别 gloss/标准 gloss 对照结果及 APK 校验，见交付目录中的报告。评估使用实际 Lite 模型，按安卓规则统计缺少 EOS、空句等失败，失败样本计入总体指标。

文本完全相同率、字符 BLEU、ROUGE 都不能直接称为“语义正确率”。电脑 CPU 的句子生成耗时不包含摄像头采集、句末等待、CTC 识别或手机端开销。标准 gloss 对照用于区分生成模型自身的问题与识别输入错误；未使用这些 Test 结果反向选模型。
