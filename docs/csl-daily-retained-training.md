# CSL-Daily 当前最优学生训练方法

当前最优单学生采用 **CTC + student-native frame-logit knowledge distillation** 训练。

## 训练配置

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

训练与评估入口目前只保留 CTC、native-frame KD、greedy/beam 解码以及复现该模型所需的通用缓存与评估组件。
