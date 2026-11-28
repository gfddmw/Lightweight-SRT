# SlowFastSign 教师模型接入与缓存提取

本接入使用 SlowFastSign 的融合序列分支作为教师：分类器输入保存为 `[T,1024]` 特征，`sequence_logits[0]` 保存为 logits。官方模型的 CTC blank 是 0；提取器按 gloss 字符串严格对齐词表，写成学生可直接使用的 `[T,2005]` logits，其中 blank 是 2004，学生专用的 `<PAD>/<BOS>/<EOS>/<UNK>` 四列填 `-10000`。

提取结果沿用项目的不可变教师缓存协议。只有 `--subset all` 的完整缓存通过全量 dev 质量门并生成 `quality_gate.json` 后，`train_cslt.py` 才会接受它。

## 1. 准备官方代码、checkpoint 和词表

SlowFastSign 官方仓库是 [kaistmm/SlowFastSign](https://github.com/kaistmm/SlowFastSign)。本项目在 Windows 上实测使用兼容性更好的 [AquilaSolutions/SignAI-ML](https://github.com/AquilaSolutions/SignAI-ML) checkout；它可直接严格加载官方 CSL-Daily checkpoint。权重位于 [Google Drive](https://drive.google.com/drive/folders/1_gn6g4ZsjzKuhptdzHmDqKoFc3zIYpVf?usp=sharing)，官方报告 CSL-Daily Dev/Test WER 为 25.49/24.85。

在项目根目录执行：

```powershell
New-Item -ItemType Directory -Force src\teacher_model | Out-Null
git clone https://github.com/AquilaSolutions/SignAI-ML.git src\teacher_model\SlowFastSign
New-Item -ItemType Directory -Force weights\teacher | Out-Null
```

当前机器的 Git 若配置了未启动的 `127.0.0.1:7897` 代理，可对这一次 clone 临时绕过代理：

```powershell
git -c http.proxy= -c https.proxy= clone https://github.com/AquilaSolutions/SignAI-ML.git src\teacher_model\SlowFastSign
```

从 Google Drive 下载 CSL-Daily checkpoint，保存为：

```text
weights/teacher/slowfastsign_csl_daily_dev25.49_test24.85.pt
```

可直接断点续传下载：

```powershell
curl.exe --noproxy "*" -L --fail --continue-at - `
  --output "weights\teacher\slowfastsign_csl_daily_dev25.49_test24.85.pt" `
  "https://drive.usercontent.google.com/download?id=17tiKDxjfNUuLWED4thxzPQJ0xb31irIo&export=download&confirm=t"
```

文件大小应为 `1630995405` 字节，SHA256 应为 `06202B0181BC773275FEF2A7946B1390DC65E59E0D41BA415DF93F891D1A176E`。

`--teacher-gloss-dict` 必须指向生成该 checkpoint 时使用的 CSL-Daily `gloss_dict.npy`。SlowFastSign 仓库没有提交该文件，但官方要求复用 CorrNet 数据预处理；[CorrNet 仓库](https://github.com/hulianyuyy/CorrNet)的 `preprocess/CSL-Daily/gloss_dict.npy` 可以直接使用。其格式为 `{"词": [class_id, ...]}`，class ID 连续覆盖 `1..2000`，0 留给 CTC blank。建议保存为：

```text
src/teacher_model/SlowFastSign/preprocess/CSL-Daily/gloss_dict.npy
```

该词表的 SHA256 应为 `79FE1A3E8440E8D4C4CF2F4AC386F6812074BFDE08334315A8EE166437475907`。

不要用本项目的 `gloss_vocab.json` 替代这个文件；提取器会同时读取两份词表并逐词校验映射。

PowerShell 路径中的下划线不需要转义：必须写 `teacher_model`、`gloss_dict.npy`、`csl_daily`，不能写成 `teacher\_model`、`gloss\_dict.npy`、`csl\_daily`。

## 2. Python 环境

官方声明 Python 3.8、PyTorch 1.13，并将 `ctcdecode` 标为可选。提取器不依赖官方 beam decoder，但需要官方模型依赖：

```powershell
& 'E:\python\python.exe' -m pip install fvcore PyYAML opencv-python scipy six
```

如果当前 PyTorch 与官方代码不兼容，请使用单独的 Python 3.8/PyTorch 1.13 CUDA 环境运行下文脚本；输出的 `.npy` 缓存与训练环境无关。SlowFast R101 很大，完整提取应使用 NVIDIA GPU，`fp16` 是推荐配置。

## 3. 输入数据：直接使用 MP4

当前默认直接读取本项目已有的视频：

```text
data/CSL/video/<sample_id>.mp4
```

提取器用 OpenCV 解码并从 BGR 转换到 RGB，先以 `INTER_LANCZOS4` 缩放到 `256×256`，再执行 SlowFastSign CSL-Daily 的顶部 40 行裁剪、缩放回 `256×256`、中心裁剪 `224×224` 和 `(x / 255 - 0.45) / 0.225` 归一化。manifest 会将该来源明确标记为 `mp4-derived-csl-daily-video`。

此前 manifest 中记录 `x/127.5-1` 的旧 MP4 缓存仍不符合新契约，验证器和训练入口会拒绝它。新 MP4 缓存只有通过完整 dev WER 门后才能用于训练。若以后取得官方 `frames_256x256`，仍可用 `--frames-dir` 替代 `--video-dir`。

## 4. 单样本冒烟提取

先验证 checkout、checkpoint、词表、CUDA 和模型输出契约。输出目录必须不存在；失败目录会保留 `status=failed` 的 manifest，修复后应换一个新目录名。

```powershell
& 'E:\python\python.exe' scripts\feature_extraction\extract_slowfastsign_teacher_features.py `
  --teacher-root src\teacher_model\SlowFastSign `
  --checkpoint weights\teacher\slowfastsign_csl_daily_dev25.49_test24.85.pt `
  --teacher-gloss-dict src\teacher_model\SlowFastSign\preprocess\CSL-Daily\gloss_dict.npy `
  --student-gloss-vocab data\csl_daily\vocabularies\gloss_vocab.json `
  --global-index-path data\csl_daily\vocabularies\global_index.json `
  --video-dir data\CSL\video `
  --output-root processed\csl_daily\slowfastsign_video_smoke_1 `
  --subset dev `
  --limit 1 `
  --device cuda:0 `
  --precision fp16
```

应得到：

```text
processed/csl_daily/slowfastsign_video_smoke_1/
├── manifest.json
├── features/<sample_id>.npy   # [T,1024]
└── logits/<sample_id>.npy     # [T,2005], blank=2004
```

带 `--limit` 的缓存只用于冒烟测试，不能通过质量门，也不能训练。

## 5. 先重新提取 dev

先只提取 1077 条 dev，避免在预处理或路径仍有问题时直接运行全量 20654 条：

```powershell
& 'E:\python\python.exe' scripts\feature_extraction\extract_slowfastsign_teacher_features.py `
  --teacher-root src\teacher_model\SlowFastSign `
  --checkpoint weights\teacher\slowfastsign_csl_daily_dev25.49_test24.85.pt `
  --teacher-gloss-dict src\teacher_model\SlowFastSign\preprocess\CSL-Daily\gloss_dict.npy `
  --student-gloss-vocab data\csl_daily\vocabularies\gloss_vocab.json `
  --global-index-path data\csl_daily\vocabularies\global_index.json `
  --video-dir data\CSL\video `
  --output-root processed\csl_daily\slowfastsign_video_dev_fp16 `
  --subset dev `
  --device cuda:0 `
  --precision fp16 `
  --resize-size 256 `
  --input-size 224 `
  --log-every 25
```

脚本会在创建输出目录前检查全部所选样本的 MP4 文件。manifest 会固定视频解码与裁剪/归一化契约、checkpoint、两份词表、项目代码和教师 checkout 的 SHA/commit 信息。

若显存允许但 FP16 算子兼容性有问题，可改成：

```powershell
--precision fp32
```

## 6. 验证新 dev 缓存

dev 提取完成后执行：

```powershell
& 'E:\python\python.exe' scripts\evaluation\validate_slowfastsign_teacher_cache.py `
  --cache-root processed\csl_daily\slowfastsign_video_dev_fp16 `
  --global-index-path data\csl_daily\vocabularies\global_index.json `
  --beam-width 10 `
  --token-top-k 50 `
  --max-greedy-wer 35.0 `
  --max-beam-wer 27.5 `
  --log-every 50
```

验证器会检查全部 1077 条 dev 样本、官方预处理契约、checkpoint/词表哈希、每个 `[T,1024]` 和 `[T,2005]` 张量、有限值与时间长度，然后计算 greedy/beam WER。通过后生成：

```text
processed/csl_daily/slowfastsign_video_dev_fp16/quality_gate.json
```

dev 缓存即使通过 WER 门，`training_eligible` 仍为 `false`，只用于快速验收。若 WER 明显高于官方结果，先不要放宽阈值；检查 checkpoint/`gloss_dict.npy` 配套关系、帧总数、样本 ID，以及帧是否已被额外裁剪。

## 7. 验收后提取全量 20654 条

只有新 dev 缓存通过上述阈值后，再执行：

```powershell
& 'E:\python\python.exe' scripts\feature_extraction\extract_slowfastsign_teacher_features.py `
  --teacher-root src\teacher_model\SlowFastSign `
  --checkpoint weights\teacher\slowfastsign_csl_daily_dev25.49_test24.85.pt `
  --teacher-gloss-dict src\teacher_model\SlowFastSign\preprocess\CSL-Daily\gloss_dict.npy `
  --student-gloss-vocab data\csl_daily\vocabularies\gloss_vocab.json `
  --global-index-path data\csl_daily\vocabularies\global_index.json `
  --video-dir data\CSL\video `
  --output-root processed\csl_daily\slowfastsign_video_all_fp16 `
  --subset all `
  --device cuda:0 `
  --precision fp16 `
  --resize-size 256 `
  --input-size 224 `
  --top-crop-rows 40 `
  --log-every 25
```

全量完成后再运行一次质量门，并将 `--cache-root` 改为 `processed\csl_daily\slowfastsign_video_all_fp16`。这次生成的 gate 应同时满足 `passed: true`、`cache_subset: "all"`、`input_source: "mp4-derived-csl-daily-video"` 和 `training_eligible: true`，才允许进入训练。

## 8. 用新教师训练学生

通过质量门后，可直接把缓存交给当前 `native_frame` KD 主链。下面沿用当前保留方案的核心超参数：

```powershell
& 'E:\python\python.exe' src\student_model\train_cslt.py `
  --global_index_path data\csl_daily\vocabularies\global_index.json `
  --student_gloss_vocab_path data\csl_daily\vocabularies\gloss_vocab.json `
  --skeleton_layout hand42 `
  --teacher_cache_root processed\csl_daily\slowfastsign_video_all_fp16 `
  --kd_type native_frame `
  --kd_weight 0.5 `
  --kd_temperature 2.0 `
  --optimizer adamw `
  --lr 1e-5 `
  --encoder_lr_scale 0.5 `
  --weight_decay 1e-4 `
  --batch_size 4 `
  --accumulation_steps 8 `
  --epochs 40 `
  --fp16 `
  --eval_interval 1 `
  --eval_batch_size 8 `
  --lr_scheduler plateau `
  --early_stopping_patience 2 `
  --work_dir work_dir\CSL\slowfastsign_native_kd_seed42 `
  --seed 42
```

若要从已有最佳 hand42 学生继续蒸馏，在命令中额外加入：

```powershell
--load_model_checkpoint weights\experiment_archive_20260907\checkpoints\KD_accuracy_recovery_20260730\distilled_native_kd_l3\best_model_by_calibrated_dev_wer.pt
```

建议先固定其他超参数，仅比较原教师缓存和 SlowFastSign 缓存；随后再搜索 `kd_weight`（如 0.1/0.25/0.5）与温度，避免同时改变教师、初始化和优化策略而无法归因。
