# CSL-Daily 保留基线与候选训练方法

当前已验证的最优单学生仍采用 **CTC + student-native frame-logit
knowledge distillation**。下面先保留可复核基线，再记录 holistic77 候选方案
和统一评估协议；候选方法目前尚未超过基线。

## 已验证基线

- 输入：hand42 骨骼三流（joint、bone、motion）。
- 学生：MultiStream ST-GCN、legacy temporal adapter、2005 类 CTC head，其中 blank ID 为 2004。
- 教师信号：经过校准的 frame-logit ensemble，直接在学生原生 2005 类空间提供逐帧软目标。
- 损失：`L = L_CTC + 0.5 * L_KD`。
- KD 温度：`2.0`。
- 优化器：AdamW，学习率 `1e-5`，encoder 学习率缩放 `0.5`，weight decay `1e-4`。
- 有效 batch：`4 * 8`（batch size 4，梯度累积 8）。
- 训练：FP16、Dev WER plateau scheduler、early stopping patience 2。

## 解码与结果

- CTC prefix beam search。
- `temperature=1.9`。
- `blank_bias=-0.12`。
- `beam_width=10`。
- `token_top_k=12`。
- 完整 CSL-Daily Dev（1077 条）独立 FP32 复核 WER：**38.6272%**。

checkpoint：

`weights/experiment_archive_20260907/checkpoints/KD_accuracy_recovery_20260730/distilled_native_kd_l3/best_model_by_calibrated_dev_wer.pt`

这是候选方法必须在相同评估口径下超过的 anchor。

## 2026-10-13：统一训练期模型选择

当 `--eval_interval > 0` 时，训练器现在默认在完整 Dev 上使用 **FP32 校准
beam**，并将同一 WER 同时用于保存 best checkpoint、plateau scheduler 和早停。
`--fp16` 只控制训练前向，不影响 Dev 精度。默认参数如下，可显式指定：

```text
--eval_decoder beam
--eval_beam_width 10
--eval_beam_token_top_k 12
--eval_ctc_temperature 1.9
--eval_ctc_blank_bias -0.12
```

- 新训练在首次参数更新前评估 epoch 0，并将其纳入 best 候选。若后续训练退步，
  `best_model_by_dev_wer.pt` 仍保留 epoch 0 的模型；早停与调度也以它为起点。
- `run_metadata.json`、每轮 Dev JSON、best 和完整 epoch checkpoint 都记录
  `evaluation_config`，包括精度、解码参数、输入布局、primary part mode、
  batch size、数据索引及词表 SHA256。best checkpoint 也保存运行元数据。
- `--eval_decoder greedy` 可用于明确的对照实验；仍为 FP32，不能把其指标与
  beam 结果混报。旧式未校准 greedy 可显式设温度 1、blank bias 0。
- 使用 `--resume_checkpoint` 时必须保持评估协议一致，并保留其目录中的
  `best_model_by_dev_wer.pt`。恢复至新目录会同时带入历史最佳模型。
  旧 checkpoint 缺少协议或协议不一致时，使用 `--load_model_checkpoint`
  和新的 `--work_dir` 开始重新评估；不继承旧 greedy 的 best WER 或早停状态。
- best 文件仅用于选模/权重初始化，恢复优化器请使用 `epoch_N_loss_*.pt`。
  已有训练输出的目录不允许直接开始新训练，避免覆盖保留结果。

启用四组 part ablation 时，四组均使用同一 FP32 解码协议，仍只按
`--holistic_parts` 指定的 primary mode 选模。完整 beam 消融比旧 greedy 评估耗时更长。

本次已使用新训练期评估入口复核保留 hand42 checkpoint：完整 1077 条 Dev，
WER **38.6271870794%**，与归档四舍五入后的 38.6272% 一致。
复核结果：`output/cslt_dev_selection_verification_20261013.json`。

下一轮先建立仅 CTC 继续训练的对照，使用新的输出目录：

```powershell
python src/student_model/train_cslt.py `
  --skeleton_layout hand42 `
  --load_model_checkpoint weights/experiment_archive_20260907/checkpoints/KD_accuracy_recovery_20260730/distilled_native_kd_l3/best_model_by_calibrated_dev_wer.pt `
  --optimizer adamw --lr 1e-5 --encoder_lr_scale 0.5 --weight_decay 1e-4 `
  --batch_size 4 --accumulation_steps 8 --epochs 10 --fp16 `
  --eval_interval 1 --eval_batch_size 8 `
  --lr_scheduler plateau --lr_scheduler_patience 1 `
  --early_stopping_patience 3 --early_stopping_start_epoch 3 `
  --work_dir work_dir/CSL/hand42_ctc_calibrated_seed42_20261013
```

此对照已于 2026-10-13 09:33（Asia/Shanghai）启动，最多 10 轮，开启早停。
启动参数和进程信息保存在该实验目录的 `launch.json`；训练进度查看 `train.log`，
完整 Dev 结果查看 `dev_metrics_epoch_N.json` 和 `best_dev_metrics.json`。
训练已在 epoch 5 正常早停，检查任务 `45-csl` 已暂停。训练后的最低 Dev WER
为 epoch 4 的 **39.2634%**，比初始基线高 **0.6362 个百分点**；epoch 5 为
**39.7896%**。最终保留的 best checkpoint 来自 epoch 0，WER **38.6272%**。
因此本次仅 CTC 继续训练没有改善 WER。逐轮指标及最终结论保存于实验目录的
`training_summary.json`，原始最佳模型未被退步后的权重替换。

## 候选方法的优先级

1. 先保护已验证的 hand42 anchor：从上面的 checkpoint 迁移三条 hand stream、
   temporal adapter 和 CTC head；前两轮冻结这些模块，之后仅用主学习率的
   `0.1` 倍更新，并逐轮记录相对参数漂移。
2. 再验证 body/face 是否独立贡献：训练时可用 `--holistic_parts` 选择
   `hands`、`hands_body`、`hands_face` 或 `all`。开启
   `--evaluate_part_ablations` 后，每个验证轮次都用同一模型、同一 Dev 集评估
   四种组合，并把结果与三个流的 raw/effective gate 一并写入 JSON 和 checkpoint。
3. 最后替换不合理的严格逐帧 KL：`ctc_window` 允许每个 teacher CTC 帧在学生
   时间轴的局部窗口内选择最低 KL 匹配，并降低高 blank 概率帧的权重。默认候选
   使用半径 `2`、blank-frame weight `0.1`。

这套顺序能区分三类变化：anchor 是否被改坏、body 或 face 是否真正降低 WER、
以及蒸馏收益是否来自更合理的 CTC 时间对齐。

## 推荐候选配方

```powershell
python src/student_model/train_cslt.py `
  --skeleton_layout holistic77 `
  --skeleton_dir processed/csl_daily/skeletons77 `
  --hand42_skeleton_dir processed/csl_daily/skeletons `
  --load_hand42_model_checkpoint weights/experiment_archive_20260907/checkpoints/KD_accuracy_recovery_20260730/distilled_native_kd_l3/best_model_by_calibrated_dev_wer.pt `
  --fused_teacher_cache_root processed/csl_daily/mska_teacher_all_fp32_rawlen/fused `
  --kd_type ctc_window `
  --fused_kd_weight 0.1 `
  --kd_temperature 2.0 `
  --kd_window_radius 2 `
  --kd_blank_frame_weight 0.1 `
  --kd_warmup_epochs 2 `
  --kd_decay_start_epoch 8 `
  --kd_final_weight 0.02 `
  --anchor_freeze_epochs 2 `
  --anchor_lr_scale 0.1 `
  --holistic_parts all `
  --evaluate_part_ablations `
  --optimizer adamw `
  --lr 5e-5 `
  --encoder_lr_scale 0.5 `
  --weight_decay 1e-4 `
  --batch_size 2 `
  --accumulation_steps 16 `
  --epochs 15 `
  --fp16 `
  --eval_interval 1 `
  --eval_batch_size 8 `
  --lr_scheduler plateau `
  --lr_scheduler_factor 0.5 `
  --lr_scheduler_patience 1 `
  --min_lr 1e-6 `
  --early_stopping_patience 3 `
  --early_stopping_start_epoch 3 `
  --work_dir work_dir/CSL/holistic77_anchor_calibrated_selection_seed42_20261013
```

`dev_metrics_epoch_N.json` 中的 `part_ablations` 用于比较 body/face 的即时边际
贡献；checkpoint 中的 `anchor_relative_drift` 和
`holistic_gate_diagnostics` 用于检查收益是否以破坏 hand42 anchor 为代价。

## 实验判定

- 先看 `hands_body` 与 `hands_face` 相对 `hands` 的 Dev WER 变化，再决定保留哪个
  分支；不要只依据 gate 数值判断贡献。
- 候选模型只按配置的 primary mode 选择 best checkpoint，默认是 `all`；四组消融
  不参与相互挑选，避免在 Dev 上额外择优。
- 旧选模协议下的窗口蒸馏已在 epoch 9 早停：epoch 2 的校准 beam WER 为
  **38.6272%**；按 greedy 选出的 epoch 6 在 beam 下为 **38.9942%**。
  冻结 anchor 的 body/face 单独训练，已复评 checkpoint 中最低值分别为
  **38.9942% / 39.0065%**。这些实验尚未超过保留基线。
- 上述新目录命令使用统一选模协议，是后续实验入口，不代表已经完成新训练。
  模型质量的最终结论仍须由完整 Dev、固定 FP32 calibrated beam 和冻结方案后的
  Test 评估支持。

2026-10-13 已启动 hand42 同初始化的词序约束 / 窗口蒸馏对照。完整设计、
评估口径、运行目录与限制见 [蒸馏对照记录](csl-daily-alignment-comparison.md)。

随后完成的 [逐句错误与BN统计诊断](csl-daily-bn-diagnostics.md) 显示：恢复初始化BN
统计可减少三组退步，但仍未超过保留基线；下一轮优先验证训练期间固定BN统计。
