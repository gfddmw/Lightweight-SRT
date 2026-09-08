# CSL-Daily 对齐感知 KD 重新训练

## 当前推荐：双教师 teacher-advantage N-best Sequence KD（V1）

`holistic77_cosign_path_kd_pcgrad_v1_seed42` 的最佳 greedy Dev WER 为 `40.5971%`，已完成的 calibrated beam WER 为 `38.6761%`，没有超过历史最佳 `38.6272%` 或普通 CoSign path-KD v1 的 `38.6517%`。更关键的是，启用 KD 的各轮有 `96.3%–98.7%` batch 出现 CTC/KD 梯度冲突：PCGrad 能移除反向分量，却不能修复路径教师与学生优化目标之间的语义错配。因此停止继续放大 `native_frame` 或 `native_ctc_path_posterior` 权重。

新 recipe `holistic77_dual_teacher_advantage_nbest_kd_v1` 采用以下约束：

- `kd_weight=0`，完全关闭逐帧 logits KD 和 CTC path-posterior KD；
- CoSign 与 CorrNet+ 分别离线解码 N-best，不对两个教师的帧级 logits 做平均；
- 各教师先通过 top-1 条件后验、长度归一化 score margin、真实序列相似度和候选后验阈值；
- 双教师在每个样本上按 `top1_posterior × target_similarity` 选择或加权候选，重复序列合并后重新归一化；
- 训练时把教师 top-1 与学生当前 greedy CTC 序列分别和真实 gloss 比较。只有 `teacher_similarity > student_similarity` 的教师才参与该样本的 KD；如果两个教师都不占优，该样本仅优化真实标签 CTC；
- Sequence KD 权重为 `0.01`，第 1 轮从 0 预热，第 6 轮开始衰减，第 8 轮回到 0。feature/self/auxiliary/C2ST KD 全部关闭。

### 1. 生成 CoSign 原生词表 N-best 缓存

```powershell
python scripts/cache_csl_daily_teacher_nbest.py `
  --teacher-cache-root processed/csl_daily/cosign_cache_all_epoch32_seed42 `
  --output-root processed/csl_daily/cosign_nbest_train_advantage_v1 `
  --teacher-vocab-mode native `
  --teacher-blank-id 2004 `
  --subset train `
  --beam-width 10 `
  --nbest-size 4 `
  --token-top-k 20 `
  --posterior-temperature 1.0 `
  --min-top1-posterior 0.50 `
  --min-score-margin 0.01 `
  --min-target-similarity 0.75 `
  --min-hypothesis-posterior 0.05 `
  --workers 8
```

原生模式从 CoSign cache manifest 校验 `num_classes=2005`、`blank_id=2004` 和学生词表 SHA-256，不再要求 CorrNet 的 gloss 映射文件。

### 2. 按样本合并 CoSign 与 CorrNet+ 序列候选

已有 CorrNet+ 缓存可直接使用 `processed/csl_daily/corrnet_plus_nbest_train_v1`：

```powershell
python scripts/merge_csl_daily_teacher_nbest.py `
  --source cosign=processed/csl_daily/cosign_nbest_train_advantage_v1 `
  --source corrnet=processed/csl_daily/corrnet_plus_nbest_train_v1 `
  --output-root processed/csl_daily/cosign_corrnet_nbest_train_advantage_v1
```

合并命令只组合序列及其条件后验，并在 manifest 中固定两个源缓存的哈希。任一缓存的样本集合、学生词表或 blank ID 不一致都会拒绝合并。

### 3. 从未被失败 KD 更新过的基线重新训练

```powershell
python src/student_model/train_cslt.py `
  --distillation_recipe holistic77_dual_teacher_advantage_nbest_kd_v1 `
  --sequence_kd_cache_root processed/csl_daily/cosign_corrnet_nbest_train_advantage_v1 `
  --skeleton_dir processed/csl_daily/skeletons77 `
  --hand42_skeleton_dir processed/csl_daily/skeletons `
  --load_model_checkpoint weights/experiment_archive_20260907/checkpoints/holistic77_d3_residual_phase1_seed42_20260802/best_model_by_dev_wer.pt `
  --optimizer adamw `
  --lr 2e-6 `
  --weight_decay 1e-4 `
  --encoder_lr_scale 0.25 `
  --batch_size 2 `
  --accumulation_steps 16 `
  --batch_checkpoint_interval 512 `
  --eval_interval 1 `
  --eval_batch_size 4 `
  --num_workers 0 `
  --lr_scheduler plateau `
  --lr_scheduler_factor 0.5 `
  --lr_scheduler_patience 1 `
  --min_lr 5e-7 `
  --early_stopping_min_delta 0.1 `
  --fp16 `
  --seed 42 `
  --work_dir work_dir/holistic77_dual_teacher_advantage_nbest_kd_v1_seed42
```

命名 recipe 会覆盖所有 KD 权重与 teacher-advantage margin。先检查合并 manifest 的总接受率和 `accepted_by_teacher`；若 epoch 4 后最佳 greedy Dev WER 未低于 `40.96%`，停止该 seed，不增加序列 KD 权重。只有 greedy checkpoint 达到既有候选门槛后，才运行统一口径的 calibrated beam 评估。

## 历史对照：CoSign 原生 CTC 路径后验 KD（V1，不再继续加权）

当前 `native_frame` 实验在 Epoch 2～4 的 Dev WER 为 `41.09% / 41.32% / 41.62%`。虽然原始 KD loss 持续下降，但加权 KD 梯度仅约为 CTC 的 `1%～4.6%`，且梯度夹角接近正交或轻微冲突。这说明问题不是简单增大/减小权重，而是逐帧插值强迫了两个 CTC 模型并不唯一的峰值位置对齐。

新增 `native_ctc_path_posterior`：仍直接使用 CoSign 与学生共享的 2005 类词表（blank 都是 2004），但只在真实 gloss 对应的 CTC 状态路径上蒸馏后验。`holistic77_cosign_path_kd_v1` 固定采用：

- 路径后验 KD 权重 `0.005`、温度 `1`，第 1 轮即生效；
- 第 6 轮开始线性衰减，第 10 轮降到 `0`，最后回到纯 CTC；
- feature/self/sequence/C2ST/辅助 CTC 全部关闭，只检验 CoSign 路径 KD；
- early stopping 在第 7 轮前只记录最佳 WER、不消耗 patience，避免在 KD 衰减前提前退出；
- 学习率由当前 `2e-5` 降到 `5e-6`，减小从 `40.96%` greedy 基线持续漂移的风险。

从清理后保留的基线 checkpoint 重新启动：

```powershell
python src/student_model/train_cslt.py `
  --distillation_recipe holistic77_cosign_path_kd_v1 `
  --skeleton_dir processed/csl_daily/skeletons77 `
  --hand42_skeleton_dir processed/csl_daily/skeletons `
  --teacher_cache_root processed/csl_daily/cosign_cache_all_epoch32_seed42 `
  --load_model_checkpoint weights/experiment_archive_20260907/checkpoints/holistic77_d3_residual_phase1_seed42_20260802/best_model_by_dev_wer.pt `
  --optimizer adamw `
  --lr 5e-6 `
  --weight_decay 1e-4 `
  --encoder_lr_scale 0.25 `
  --batch_size 4 `
  --accumulation_steps 8 `
  --batch_checkpoint_interval 504 `
  --eval_interval 1 `
  --eval_batch_size 4 `
  --num_workers 0 `
  --lr_scheduler plateau `
  --lr_scheduler_factor 0.5 `
  --lr_scheduler_patience 1 `
  --min_lr 1e-6 `
  --early_stopping_min_delta 0.1 `
  --fp16 `
  --seed 42 `
  --work_dir work_dir/holistic77_cosign_path_kd_v1_seed42
```

命名 recipe 会覆盖 `kd_*`、`epochs`、`early_stopping_patience` 和 `early_stopping_start_epoch`。Epoch 2 后若梯度诊断长期为负且绝对值明显增大，或到 Epoch 6 仍未优于 `40.96%` greedy Dev WER，应停止该 seed。达到 greedy 改善后，再用完全相同的 beam 参数与 Android 基线 `38.71%` 做最终比较。

## 失败对照：CTC 优先的非对称 PCGrad

`holistic77_cosign_path_kd_pcgrad_v1` 与上面的 CoSign V1 只相差梯度合成方式。它完整保留真实标签 CTC 梯度；当加权 KD 梯度与 CTC 冲突时，只删除 KD 在 CTC 反方向上的分量。该模式当前故意只允许 `CTC + logits KD`，若同时开启 feature/self/sequence/C2ST/辅助 CTC 会拒绝启动，避免这些损失被静默漏算。

```powershell
python src/student_model/train_cslt.py `
  --distillation_recipe holistic77_cosign_path_kd_pcgrad_v1 `
  --skeleton_dir processed/csl_daily/skeletons77 `
  --hand42_skeleton_dir processed/csl_daily/skeletons `
  --teacher_cache_root processed/csl_daily/cosign_cache_all_epoch32_seed42 `
  --load_model_checkpoint weights/experiment_archive_20260907/checkpoints/holistic77_d3_residual_phase1_seed42_20260802/best_model_by_dev_wer.pt `
  --optimizer adamw `
  --lr 5e-6 `
  --weight_decay 1e-4 `
  --encoder_lr_scale 0.25 `
  --batch_size 4 `
  --accumulation_steps 8 `
  --batch_checkpoint_interval 504 `
  --eval_interval 1 `
  --eval_batch_size 4 `
  --num_workers 0 `
  --lr_scheduler plateau `
  --lr_scheduler_factor 0.5 `
  --lr_scheduler_patience 1 `
  --min_lr 1e-6 `
  --early_stopping_min_delta 0.1 `
  --fp16 `
  --seed 42 `
  --work_dir work_dir/holistic77_cosign_path_kd_pcgrad_v1_seed42
```

日志中的 `GradCos(before/after)` 应在冲突 batch 上由负数变为约 `0`；`ConflictBatches` 给出整轮实际投影比例。由于每个 batch 需要分别求 CTC 与 KD 梯度，训练会比普通加权求和更慢。

## 当前推荐：置信度门控的多层 + N-best 混合 KD（V2）

`holistic77_corrnet_confidence_nbest_kd_v2` 针对 V1 训练中 logits KD 梯度过强、经常与 CTC 负相关，而 feature KD 梯度过弱的问题做了保守重平衡：

- CorrNet 多层 KD 外层权重由 `0.05` 降至 `0.0125`，内部 `frame/path/blank/peak/boundary` 为 `0.10/1.0/0.10/0.05/0.05`；
- 前 5 轮从 0 渐进升权，第 9 轮开始衰减，最后一轮降至 `0.0025`；
- 教师原始 softmax 平均 top-1 置信度低于 `0.55` 的样本不参与多层 KD；
- 教师 greedy CTC 序列与真实 gloss 的归一化编辑相似度低于 `0.75` 的样本不参与多层 KD；
- 通过门控的样本继续按 `confidence × target_similarity` 加权；
- 同时启用已离线过滤的 N-best 序列 KD，权重 `0.01`，以及 1024 维特征 KD，权重 `0.02`；
- N-best manifest 必须与本轮 CorrNet+ teacher manifest 完全一致，否则训练拒绝启动；
- V1 recipe 保持不变，已有实验仍可严格复现。

本机已有完整 N-best 缓存 `processed/csl_daily/corrnet_plus_nbest_train_v1`，覆盖 18,401 个 train 样本，接受 17,018 个（92.48%），不需要重新生成。应从未被失败 KD 更新过的学生基线重新启动，不要加载 V1 的 Epoch 6 checkpoint：

```powershell
python src/student_model/train_cslt.py `
  --distillation_recipe holistic77_corrnet_confidence_nbest_kd_v2 `
  --skeleton_dir processed/csl_daily/skeletons77 `
  --hand42_skeleton_dir processed/csl_daily/skeletons `
  --teacher_cache_root processed/csl_daily/corrnet_plus_cache_v1_all_fp16_20260730 `
  --sequence_kd_cache_root processed/csl_daily/corrnet_plus_nbest_train_v1 `
  --teacher_gloss_dict_path src/teacher_model/CorrNet_Plus/CorrNet_Plus_CSLR/preprocess/CSL-Daily/gloss_dict.npy `
  --load_model_checkpoint work_dir/holistic77_d3_residual_phase1_seed42_20260802/best_model_by_dev_wer.pt `
  --optimizer adamw `
  --lr 3e-6 `
  --weight_decay 1e-4 `
  --encoder_lr_scale 0.25 `
  --holistic77_split_lr `
  --transferred_lr_scale 0.10 `
  --batch_size 2 `
  --accumulation_steps 16 `
  --batch_checkpoint_interval 512 `
  --eval_interval 1 `
  --eval_batch_size 4 `
  --lr_scheduler plateau `
  --lr_scheduler_factor 0.5 `
  --lr_scheduler_patience 1 `
  --min_lr 5e-7 `
  --early_stopping_patience 4 `
  --early_stopping_min_delta 0.1 `
  --fp16 `
  --seed 42 `
  --work_dir work_dir/holistic77_corrnet_confidence_nbest_kd_v2_seed42_20260901
```

第 1 轮三种 KD 权重均为 0，是基线保护轮；第 2～5 轮逐步加入知识，而不是在第 2 轮直接使用完整权重。若 Epoch 5 后最佳 greedy Dev WER 仍未低于相同评测口径的 `40.96%`，或连续两轮总 KD 梯度与 CTC 明显负相关，应停止该 seed，不要继续堆叠轮数。

## CorrNet+ 完整帧多层 KD（2026-08-31）

新增 recipe `holistic77_corrnet_multilevel_kd_v1`。它在每个样本的有效时间轴内，将 CorrNet+ 完整 `[T, 2001]` logits 线性对齐到学生输出长度，并同时蒸馏：

- 完整类别 posterior；
- 真实 gloss 约束的 CTC 路径 posterior；
- blank/nonblank 二项 posterior；
- 真实目标序列中每个 gloss 在时间轴上的峰值分布；
- 相邻帧 posterior 变化形成的动作边界强度；
- CorrNet+ `[T, 1024]` 教师特征，经训练期 `1024 -> 512 -> 1024` MLP 对齐后的时序余弦 KD。

五个 logits 子项的内部权重依次为 `0.25 / 1.0 / 0.25 / 0.20 / 0.10`，再统一乘外层 `kd_weight=0.05`。特征 KD 权重为 `0.01`。两类 KD 均预热两轮，并从第 14 轮开始衰减，避免训练后期过度追随教师错误。N-best、self-KD、辅助 CTC、C2ST 和 HyperSign UACD 在该 recipe 中全部关闭，以便单独判断 CorrNet+ 完整帧蒸馏的收益。

从未被失败 KD 污染的 Holistic77 基线启动：

```powershell
python src/student_model/train_cslt.py `
  --distillation_recipe holistic77_corrnet_multilevel_kd_v1 `
  --skeleton_dir processed/csl_daily/skeletons77 `
  --hand42_skeleton_dir processed/csl_daily/skeletons `
  --teacher_cache_root processed/csl_daily/corrnet_plus_cache_v1_all_fp16_20260730 `
  --teacher_gloss_dict_path src/teacher_model/CorrNet_Plus/CorrNet_Plus_CSLR/preprocess/CSL-Daily/gloss_dict.npy `
  --load_model_checkpoint work_dir/holistic77_d3_residual_phase1_seed42_20260802/best_model_by_dev_wer.pt `
  --optimizer adamw `
  --lr 5e-6 `
  --weight_decay 1e-4 `
  --encoder_lr_scale 0.25 `
  --holistic77_split_lr `
  --transferred_lr_scale 0.10 `
  --batch_size 2 `
  --accumulation_steps 16 `
  --batch_checkpoint_interval 512 `
  --eval_interval 1 `
  --eval_batch_size 4 `
  --lr_scheduler plateau `
  --lr_scheduler_factor 0.5 `
  --lr_scheduler_patience 1 `
  --min_lr 5e-7 `
  --early_stopping_patience 4 `
  --early_stopping_min_delta 0.1 `
  --fp16 `
  --seed 42 `
  --work_dir work_dir/holistic77_corrnet_multilevel_kd_v1_seed42_20260831
```

训练程序会先验证缓存覆盖率、文件哈希、logits 与 feature 是否齐全，再开始训练。日志中的 `CorrNetKD(frame/path/blank/peak/boundary)` 会分别报告五个子项；`FeatureKD` 报告 1024 维特征项。所有新增模块都只在训练期存在，导出的 `CSLTModel` 结构、参数量和端侧计算量不变。最终是否改善必须以相同解码参数下的完整 Dev/Test WER 为准。

## 当前推荐：置信度过滤的 N-best 序列 KD

`holistic77_path_self_kd_v1` 的实际训练没有改善 Dev WER，因此不要继续在该 run 上追加轮数。新 recipe `holistic77_nbest_sequence_kd_v1` 隔离掉 frame/path KD、feature KD、辅助 CTC、self-KD、C2ST 和 HyperSign UACD，只保留主 CTC 与训练期 N-best 序列监督。

实现分成两步：教师 logits 只在离线阶段解码一次；训练时只读取很小的 JSON 序列记录，不读取教师 logits/feature。过滤条件为：

- N-best 条件后验的 top-1 概率不低于 `0.50`；
- top-1 与 top-2 的分差除以教师时间长度后不低于 `0.01`；
- top-1 与真实 gloss 的归一化编辑相似度不低于 `0.75`；
- 单条备选后验低于 `0.05` 时丢弃，剩余后验重新归一化；
- 样本权重为 `top1_posterior × target_similarity`。

### 1. 生成完整 train N-best 缓存

```powershell
python scripts/cache_csl_daily_teacher_nbest.py `
  --teacher-cache-root processed/csl_daily/corrnet_plus_cache_v1_all_fp16_20260730 `
  --output-root processed/csl_daily/corrnet_plus_nbest_train_v1 `
  --subset train `
  --beam-width 10 `
  --nbest-size 4 `
  --token-top-k 20 `
  --posterior-temperature 1.0 `
  --min-top1-posterior 0.50 `
  --min-score-margin 0.01 `
  --min-target-similarity 0.75 `
  --min-hypothesis-posterior 0.05 `
  --workers 8
```

如果进程中断，使用完全相同的参数并在末尾追加 `--resume`。参数或样本集合变化时脚本会拒绝复用旧缓存。完成后先查看 `processed/csl_daily/corrnet_plus_nbest_train_v1/manifest.json` 中的 `acceptance_rate` 和 `reason_counts`；不要在全量留存率未知时启动长训练。

### 2. 从未被失败 KD 污染的基线重新蒸馏

```powershell
python src/student_model/train_cslt.py `
  --distillation_recipe holistic77_nbest_sequence_kd_v1 `
  --sequence_kd_cache_root processed/csl_daily/corrnet_plus_nbest_train_v1 `
  --skeleton_dir processed/csl_daily/skeletons77 `
  --hand42_skeleton_dir processed/csl_daily/skeletons `
  --load_model_checkpoint work_dir/holistic77_d3_residual_phase1_seed42_20260802/best_model_by_dev_wer.pt `
  --optimizer adamw `
  --lr 2e-6 `
  --weight_decay 1e-4 `
  --encoder_lr_scale 0.25 `
  --batch_size 2 `
  --accumulation_steps 16 `
  --batch_checkpoint_interval 512 `
  --eval_interval 1 `
  --eval_batch_size 4 `
  --lr_scheduler plateau `
  --lr_scheduler_factor 0.5 `
  --lr_scheduler_patience 1 `
  --min_lr 5e-7 `
  --early_stopping_patience 3 `
  --early_stopping_min_delta 0.1 `
  --fp16 `
  --seed 42 `
  --work_dir work_dir/holistic77_nbest_sequence_kd_v1_seed42_20260829
```

该 recipe 的序列 KD 权重为 `0.02`：第 1 轮为 0，第 2～5 轮达到完整权重，第 6 轮衰减到 0。最终一轮回到纯 CTC，有利于解除教师约束。训练日志会输出 `SequenceKD/CTC` 梯度比例、`GradCos` 和实际 accepted 比例。

若完整 Dev WER 仍不改善，调参顺序应是：先将 `sequence_kd_weight` 做 `0.005/0.01/0.02` 单变量消融，再调整置信门槛；不要同时重新启用旧的 path/self/aux KD。命名 recipe 会覆盖权重，做权重消融时需使用 `--distillation_recipe custom` 并显式写全其余关闭项。

N-best 解码和蒸馏头都只存在于离线/训练阶段，`CSLTModel`、导出参数量、PTL 大小和 Android 端推理延迟均不变。

## 历史方案（不再推荐）

`holistic77_path_self_kd_v1` 是面向现有端侧 holistic77 ST-GCN 的训练 recipe：

- CorrNet+ 外部教师使用目标序列约束的 CTC 路径后验 KD，权重 `0.003`；
- 最终学生 CTC 输出以停止梯度方式蒸馏 encoder 辅助头，权重 `0.01`；
- encoder 辅助 CTC 权重 `0.05`；
- 外部 KD、self-KD 和辅助 CTC 均在第 9～12 轮衰减到零；
- feature KD、C2ST 和空间增强关闭，避免再次混杂实验变量；
- encoder 辅助头仅存在于训练 checkpoint，不属于 `CSLTModel`，不会增加导出的 PTL 大小或端侧推理计算量。

从当前 Android 模型对应的最佳 checkpoint 启动：

```powershell
python src/student_model/train_cslt.py `
  --distillation_recipe holistic77_path_self_kd_v1 `
  --skeleton_dir processed/csl_daily/skeletons77 `
  --hand42_skeleton_dir processed/csl_daily/skeletons `
  --teacher_cache_root processed/csl_daily/corrnet_plus_cache_v1_all_fp16_20260730 `
  --load_model_checkpoint work_dir/holistic77_d3_residual_phase1_seed42_20260802/best_model_by_dev_wer.pt `
  --optimizer adamw `
  --lr 5e-6 `
  --weight_decay 1e-4 `
  --encoder_lr_scale 0.25 `
  --holistic77_split_lr `
  --transferred_lr_scale 0.05 `
  --batch_size 2 `
  --accumulation_steps 16 `
  --batch_checkpoint_interval 512 `
  --eval_interval 1 `
  --eval_batch_size 4 `
  --lr_scheduler plateau `
  --lr_scheduler_factor 0.5 `
  --lr_scheduler_patience 1 `
  --min_lr 1e-6 `
  --early_stopping_patience 4 `
  --early_stopping_min_delta 0.1 `
  --fp16 `
  --seed 42 `
  --work_dir work_dir/holistic77_path_self_kd_v1_seed42_20260827
```

注意：命名 recipe 会覆盖它包含的同名 CLI 参数。只调整 batch、学习率等未由 recipe 固定的参数时可以继续使用上述命令；若要消融 KD 权重，应使用下面的 `custom` 配置。

## 外部路径 KD 权重消融

先固定 seed 42 比较 `0.001`、`0.003`、`0.01`。PowerShell 可直接运行：

```powershell
$kdWeights = 0.001, 0.003, 0.01
foreach ($kdWeight in $kdWeights) {
  $tag = ($kdWeight.ToString('0.000')).Replace('.', '')
  python src/student_model/train_cslt.py `
    --distillation_recipe custom `
    --skeleton_layout holistic77 `
    --skeleton_dir processed/csl_daily/skeletons77 `
    --hand42_skeleton_dir processed/csl_daily/skeletons `
    --teacher_cache_root processed/csl_daily/corrnet_plus_cache_v1_all_fp16_20260730 `
    --load_model_checkpoint work_dir/holistic77_d3_residual_phase1_seed42_20260802/best_model_by_dev_wer.pt `
    --kd_type ctc_path_posterior `
    --kd_weight $kdWeight `
    --kd_temperature 1 `
    --kd_warmup_epochs 2 `
    --kd_decay_start_epoch 9 `
    --kd_final_weight 0 `
    --self_kd_weight 0.01 `
    --self_kd_temperature 1 `
    --self_kd_warmup_epochs 2 `
    --self_kd_decay_start_epoch 9 `
    --self_kd_final_weight 0 `
    --aux_ctc_encoder_weight 0.05 `
    --aux_ctc_decay_start_epoch 9 `
    --aux_ctc_decay_end_epoch 12 `
    --aux_ctc_final_scale 0 `
    --epochs 12 `
    --optimizer adamw `
    --lr 5e-6 `
    --weight_decay 1e-4 `
    --encoder_lr_scale 0.25 `
    --holistic77_split_lr `
    --transferred_lr_scale 0.05 `
    --batch_size 2 `
    --accumulation_steps 16 `
    --eval_interval 1 `
    --eval_batch_size 4 `
    --lr_scheduler plateau `
    --early_stopping_patience 4 `
    --early_stopping_min_delta 0.1 `
    --fp16 `
    --seed 42 `
    --work_dir "work_dir/holistic77_path_self_kd_w${tag}_seed42_20260827"
}
```

选择 seed 42 的最佳权重后，再用 seed `43`、`44` 复验。不要只按训练 total loss 选择模型，应按完整 Dev WER 选择 `best_model_by_dev_wer.pt`。

## 训练期诊断与停止规则

每轮首个 batch 会输出：

- `LogitsKD ... KD/CTC`：外部教师加权梯度相对主 CTC 梯度；
- `SelfKD ... SelfKD/CTC`：中间层自蒸馏加权梯度相对主 CTC 梯度；
- `GradCos`：蒸馏梯度与主任务梯度余弦值。

建议外部 KD 保持约 `2%～8%`、self-KD 保持约 `3%～10%`，两者合计约 `5%～15%`。若连续两轮外部 `KD/CTC > 10%` 或余弦显著为负且 Dev WER 变差，应降低 `kd_weight`；若两项都低于 `1%`，说明蒸馏信号基本不起作用。

最终验收至少包括：

1. 完整 Dev 与 Test WER，不能用 10 条样本代替；
2. Android 原始视频 WER、失败率和实时因子；
3. 导出前后 `CSLTModel` 参数量相同，PTL 大小无显著增长；
4. 与当前 `38.70%` Dev WER 基线在相同解码参数下比较；
5. 至少 3 个 seed 的均值与标准差，确认收益不是单次随机波动。

该 recipe 是更合理的重新训练起点，不等于已经达到 `Test WER <= 30%`；实际提升必须由完整训练和测试集评估确认。
