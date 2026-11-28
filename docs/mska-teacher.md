# MSKA-SLR 教师接入、双分支提取与验证

本接入面向官方 [sutwangyan/MSKA](https://github.com/sutwangyan/MSKA) CSL-Daily SLR 模型。官方报告 WER 为 27.1，并提供 [CSL-Daily checkpoint](https://drive.google.com/file/d/14R9T5e84po579m1-Th13ifHofg_iLe8E/view?usp=sharing) 和 [HRNet keypoints](https://drive.google.com/drive/folders/11AOSOw1tkI78R6OFJv27adikr3OsUFBk?usp=drive_link)。当前 checkout 已放在：

```text
src/teacher_model/MSKA
```

接入器一次前向生成两个标准教师缓存：

- `hand/`：官方 left/right 两个头的 softmax 后验等权平均，再取 log；两个头都包含 face 辅助特征，这是 MSKA 官方结构。
- `fused/`：官方 `fuse_visual_head` 的原始 logits。

两者都按 gloss 文本映射成学生原生 `[T,2005]`，blank 从教师 ID 0 映射到学生 ID 2004。融合头的 `[T,512]` 特征同时保存到两个子缓存，但当前学生训练只读取 logits。

## 1. 准备外部资产

官方源码已存在；若在另一台机器重新准备，可执行：

```powershell
git -c http.proxy= -c https.proxy= clone --depth 1 `
  https://github.com/sutwangyan/MSKA.git `
  src\teacher_model\MSKA
```

从上面的官方 Google Drive 链接下载 checkpoint，保存为：

```text
weights/teacher/mska_csl_daily/best.pth
```

从官方 HRNet keypoints 链接下载并解压以下文件：

```text
src/teacher_model/MSKA/data/CSL-Daily/CSL-Daily.train
src/teacher_model/MSKA/data/CSL-Daily/CSL-Daily.dev
src/teacher_model/MSKA/data/CSL-Daily/CSL-Daily.test
```

仓库自身已经包含：

```text
src/teacher_model/MSKA/data/CSL-Daily/gloss2ids.pkl
src/teacher_model/MSKA/configs/csl-daily_s2g.yaml
```

提取器只运行 S2G recognition 部分；不需要安装 TensorFlow、Transformers 或 einops。它会为官方源码中未执行的翻译/解码导入提供轻量占位模块。需要已有的 PyTorch CUDA、torchvision、OpenCV、NumPy 和 PyYAML。官方 DSTA 源码在 forward 中硬编码 `.cuda()`，所以本接入不支持 CPU 提取。

## 2. 单样本冒烟

输出根目录必须不存在。失败后换一个新目录名，不要覆盖旧缓存。

```powershell
& 'E:\python\python.exe' scripts\feature_extraction\extract_mska_teacher_logits.py `
  --teacher-root src\teacher_model\MSKA `
  --checkpoint weights\teacher\mska_csl_daily\best.pth `
  --mska-data-root data\CSL-Daily `
  --student-gloss-vocab data\csl_daily\vocabularies\gloss_vocab.json `
  --global-index-path data\csl_daily\vocabularies\global_index.json `
  --student-skeleton-dir processed\csl_daily\skeletons `
  --output-root processed\csl_daily\mska_dev_smoke_1 `
  --subset dev `
  --limit 1 `
  --device cuda:0 `
  --precision fp16
```

结果布局：

```text
processed/csl_daily/mska_dev_smoke_1/
├── hand/
│   ├── manifest.json
│   ├── features/<sample>.npy   # [T,512]
│   └── logits/<sample>.npy     # [T,2005]
└── fused/
    ├── manifest.json
    ├── features/<sample>.npy
    └── logits/<sample>.npy
```

`--limit` 缓存不能通过完整 Dev 门禁，也不能训练。

## 3. 提取完整 Dev

```powershell
& 'E:\python\python.exe' scripts\feature_extraction\extract_mska_teacher_logits.py `
  --teacher-root src\teacher_model\MSKA `
  --checkpoint weights\teacher\mska_csl_daily\best.pth `
  --mska-data-root data\CSL-Daily `
  --student-gloss-vocab data\csl_daily\vocabularies\gloss_vocab.json `
  --global-index-path data\csl_daily\vocabularies\global_index.json `
  --student-skeleton-dir processed\csl_daily\skeletons `
  --output-root processed\csl_daily\mska_dev_fp16 `
  --subset dev `
  --device cuda:0 `
  --precision fp16 `
  --log-every 25
```

与官方 Dev 预处理相比，本接入保留相同坐标归一化，但不删除末尾 `T % 4` 帧，而是复制最后一帧补齐到 4 的倍数，使教师长度严格等于学生 `ceil(T/4)`。超过 400 帧的全量样本会按不超过 400 帧的连续块推理再拼接；Dev 当前最长为 389 帧，不会触发分块。manifest 会显式记录该差异。

## 4. 分别验证 hand 与 fused

```powershell
& 'E:\python\python.exe' scripts\evaluation\validate_mska_teacher_cache.py `
  --cache-root processed\csl_daily\mska_dev_fp16\hand `
  --global-index-path data\csl_daily\vocabularies\global_index.json `
  --student-skeleton-dir processed\csl_daily\skeletons `
  --beam-width 5 `
  --token-top-k 50 `
  --max-greedy-wer 35.0 `
  --max-beam-wer 30.0 `
  --log-every 50

& 'E:\python\python.exe' scripts\evaluation\validate_mska_teacher_cache.py `
  --cache-root processed\csl_daily\mska_dev_fp16\fused `
  --global-index-path data\csl_daily\vocabularies\global_index.json `
  --student-skeleton-dir processed\csl_daily\skeletons `
  --beam-width 5 `
  --token-top-k 50 `
  --max-greedy-wer 35.0 `
  --max-beam-wer 30.0 `
  --log-every 50
```

验证器会锁定项目中的官方 18,401/1,077/1,176 split，检查完整 1077 条 Dev、所有来源与缓存张量哈希、张量形状/有限值、每条 skeleton 原始长度、manifest 记录长度和 logits 时间长度，并输出 greedy/beam WER。时间门必须满足：

```json
"exact_time_alignment": true,
"time_alignment_mismatches": 0
```

默认 beam 是本项目不依赖 `ctcdecode` 的 prefix beam，并把每帧候选裁到 top-50；因此报告会标记 `beam_wer_is_approximate: true`，它不能与 MSKA 官方 27.1 直接等同。若要消除该候选裁剪近似，可设 `--token-top-k 2005`（速度会明显下降）。greedy WER 不受这项近似影响。

Dev 缓存通过后仍会显示 `training_eligible: false`，因为它不包含 train/test。

## 5. Dev 达标后再提取全量

```powershell
& 'E:\python\python.exe' scripts\feature_extraction\extract_mska_teacher_logits.py `
  --teacher-root src\teacher_model\MSKA `
  --checkpoint weights\teacher\mska_csl_daily\best.pth `
  --mska-data-root data\CSL-Daily `
  --student-gloss-vocab data\csl_daily\vocabularies\gloss_vocab.json `
  --global-index-path data\csl_daily\vocabularies\global_index.json `
  --student-skeleton-dir processed\csl_daily\skeletons `
  --output-root processed\csl_daily\mska_all_fp16 `
  --subset all `
  --device cuda:0 `
  --precision fp16 `
  --log-every 25
```

随后将第 4 节两条验证命令的根目录改成：

```text
processed\csl_daily\mska_all_fp16\hand
processed\csl_daily\mska_all_fp16\fused
```

只有相应分支的 `quality_gate.json` 同时满足 `passed: true`、`training_eligible: true` 和零时间错位，训练入口才会接受它。

## 6. 后续训练命令（当前阶段不要运行）

融合分支：

```powershell
& 'E:\python\python.exe' src\student_model\train_cslt.py `
  --global_index_path data\csl_daily\vocabularies\global_index.json `
  --student_gloss_vocab_path data\csl_daily\vocabularies\gloss_vocab.json `
  --skeleton_layout hand42 `
  --teacher_cache_root processed\csl_daily\mska_all_fp16\fused `
  --kd_type native_frame `
  --kd_weight 0.25 `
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
  --early_stopping_patience 4 `
  --work_dir work_dir\CSL\mska_fused_native_kd_seed42 `
  --seed 42
```

手部分支对照实验只需将 `--teacher_cache_root` 改为 `...\hand`，并使用不同 `--work_dir`。建议两个分支分别训练，不要先混合 logits；这样才能判断跨骨架手部知识和全身融合知识哪一个真正改善学生。
