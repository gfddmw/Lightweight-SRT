# CoSign 主骨骼教师（CSL-Daily holistic77）

本适配把下载到 `src/teacher_model/CoSign` 的 CoSign 图卷积与时序模块作为实现基础，训练一个只在训练期使用的 CSL-Daily 骨骼教师。它不直接加载上游模型权重：当前数据是 MediaPipe `holistic77`，而上游配置使用不同的关键点布局，因此必须先在本项目的 CSL-Daily 标签上训练兼容检查点。

教师缓存使用学生原生类别空间：共 2005 类，实际 gloss ID 为 `4..2003`，CTC blank 为 `2004`。因此学生训练必须选择 `--kd_type native_frame`，不能把该缓存当成 blank=0、2001 类的 CorrNet 缓存。

## 数据与输入布局

- 主输入：`processed/csl_daily/skeletons77/*.npy`
- 高质量双手覆盖：`processed/csl_daily/skeletons/*.npy` 覆盖 77 点输入中的节点 `9:51`
- 模型分组：body9、left_hand21、right_hand21、face20、mouth6
- 输入通道：二维坐标与前向/后向二维运动，共 6 通道
- 教师输出：`[T_teacher, 1024]` 特征和 `[T_teacher, 2005]` logits
- 上游源码固定提交：`b74d810e78db21bec6840dd7ce6a4021c2b49911`

## 1. 教师训练

先做一个小规模 GPU 冒烟运行：

```powershell
python src/teacher_model/train_cosign_csldaily.py `
  --device cuda --fp16 `
  --epochs 1 --batch-size 2 --eval-batch-size 2 `
  --limit-train 8 --limit-dev 8 `
  --work-dir work_dir/cosign_holistic77_smoke
```

完整训练：

```powershell
python src/teacher_model/train_cosign_csldaily.py `
  --device cuda --fp16 `
  --epochs 40 --batch-size 4 --eval-batch-size 4 `
  --num-workers 0 `
  --skeleton-dir processed/csl_daily/skeletons77 `
  --hand42-skeleton-dir processed/csl_daily/skeletons `
  --work-dir work_dir/cosign_holistic77_teacher_seed42
```

默认保存：

- `best_model_by_dev_wer.pt`：按 dev greedy WER 选择，建议用于导出
- `last.pt`：每轮覆盖，可通过 `--resume` 继续训练

CPU 可用于接口检查，但完整 CoSign 训练很慢：

```powershell
python src/teacher_model/train_cosign_csldaily.py `
  --device cpu --epochs 1 --batch-size 1 --eval-batch-size 1 `
  --limit-train 1 --limit-dev 1 `
  --hidden-size 64 --level 0 `
  --work-dir work_dir/cosign_holistic77_cpu_smoke
```

注意：`--hidden-size 64` 产生的检查点只适合冒烟测试，不能导出到当前固定 1024 维特征 KD 流程。

## 2. 先做 30 样本缓存一致性检查

导出器拒绝复用已有输出目录。每次运行都应使用一个不存在的新目录。

```powershell
python scripts/feature_extraction/extract_cosign_teacher_features.py `
  --checkpoint weights/experiment_archive_20260907/checkpoints/cosign_holistic77_teacher_seed42/best_model_by_dev_wer.pt `
  --output-root processed/csl_daily/cosign_cache_pilot30 `
  --subset dev --limit 30 `
  --device cuda --fp16

python scripts/evaluation/validate_cosign_teacher_cache.py `
  --cache-root processed/csl_daily/cosign_cache_pilot30 `
  --mode pilot --pilot-count 30 `
  --device cuda
```

pilot 会用相同检查点在线重算 30 个样本，并逐项比较在线 logits 和缓存 logits。`quality_gate.json` 已存在时验证器也会拒绝覆盖。

## 3. 导出全量缓存并执行 dev 质量门

```powershell
python scripts/feature_extraction/extract_cosign_teacher_features.py `
  --checkpoint weights/experiment_archive_20260907/checkpoints/cosign_holistic77_teacher_seed42/best_model_by_dev_wer.pt `
  --output-root processed/csl_daily/cosign_cache_all `
  --subset all `
  --batch-size 4 --num-workers 0 `
  --device cuda --fp16

python scripts/evaluation/validate_cosign_teacher_cache.py `
  --cache-root processed/csl_daily/cosign_cache_all `
  --mode full-dev `
  --max-greedy-wer 45 --max-beam-wer 45
```

全量质量门按 `global_index.json` 中的原生 `gloss_ids` 计算完整 dev WER。只有 manifest 为 `complete`、subset 为 `all`，并且存在与当前 manifest 哈希匹配且通过的 `quality_gate.json`，学生训练器才会接受该缓存。

## 4. 用 CoSign 缓存训练学生

下面是只启用 logits KD 的最小示例；其余学生结构和优化参数可以沿用当前实验配置。

```powershell
python src/student_model/train_cslt.py `
  --skeleton_layout holistic77 `
  --skeleton_dir processed/csl_daily/skeletons77 `
  --hand42_skeleton_dir processed/csl_daily/skeletons `
  --teacher_cache_root processed/csl_daily/cosign_cache_all `
  --kd_type native_frame `
  --kd_weight 0.03 --kd_temperature 5 `
  --work_dir work_dir/cslt_cosign_native_kd
```

如需同时使用 1024 维特征监督，再添加适合当前学生分支的非零 `--feature_kd_weight` 与 `--feature_kd_loss`。建议先固定随机种子，分别跑无 KD、CoSign logits KD、CoSign logits+feature KD 三组，并以相同 dev/test 解码配置比较；骨骼教师并不保证自动优于现有 RGB 教师。

## 常见失败

- logits 形状为 2001：这是 CorrNet 类别空间，不能使用 `native_frame`。
- logits 形状为 2005 但 blank 不是 2004：检查点或 manifest 不兼容，导出与训练都应停止。
- 找不到手部覆盖文件：确认 `skeletons77` 与 `skeletons` 的样本 ID 和帧数一致；若必须禁用，可传空字符串 `--hand42-skeleton-dir ""`。
- quality gate 不匹配：不要手改 manifest 或复用缓存目录，重新导出到新目录并重新验证。
