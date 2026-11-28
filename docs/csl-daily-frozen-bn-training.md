# CSL-Daily：训练期间固定 BN 统计对照

2026-10-13，先验证仅CTC训练，隔离BN运行统计更新的作用。实验目录：
`work_dir/CSL/hand42_ctc_frozen_bn_seed42_20261013`。

## 唯一干预

每轮 `model.train()` 和已有模块冻结设置之后，对全部BatchNorm层调用eval，使前向使用初始化的运行均值/方差并停止更新计数器。BN的affine weight/bias仍参与梯度和优化；其他模块维持原训练行为，包括Dropout。

新增 `--freeze_bn_stats` 默认关闭。首次加载初始化后捕获BN参考；每轮首个batch和轮末逐张量精确比较运行统计，并检查BN训练模式。若统计变化或BN意外进入train模式则停止。均值/方差和计数器共210个buffer的SHA256保存在元数据、日志、每轮Dev JSON和完整checkpoint中。

恢复训练必须保持相同freeze_bn_stats策略和原始参考哈希；旧实验若要切换策略，应从模型权重新建实验，不能继承原优化器和早停历史作为同一个运行。

## 对照与判据

- 初始化：`weights/experiment_archive_20260907/checkpoints/KD_accuracy_recovery_20260730/distilled_native_kd_l3/best_model_by_calibrated_dev_wer.pt`。
- 已完成的更新BN对照：`work_dir/CSL/hand42_ctc_calibrated_seed42_20261013`。epoch 4训练后最佳39.263428%，epoch 5早停。
- hand42、seed42、AdamW lr1e-5、encoder scale0.5、weight decay1e-4；batch4、累积8、FP16训练；无KD、无空间增强。
- 最多10轮，每轮完整Dev评估；plateau factor0.5/patience1/min_lr1e-6，早停patience3/start_epoch3。
- 完整1077条Dev，FP32 prefix beam：temperature1.9、blank_bias -0.12、beam_width10、token_top_k12，LM和长度奖励均为0。
- epoch 0必须精确复现38.627187079407804%。它始终参与最佳模型选择；降低训练loss不算WER改善。

报告固定BN训练后最佳与“更新BN训练后最佳”的差异，也必须单独报告与初始化的差异。即使优于39.263428%，只要仍高于38.627187%，就不能宣称超过保留模型。另可参考后处理恢复BN的CTC结果38.761777%，但后处理与训练时固定BN是不同干预。

启动命令由已完成CTC对照的launch.json复制，替换work_dir并添加 `--freeze_bn_stats`。具体参数、PID、初始checkpoint和源码哈希保存在新目录。独立日志与checkpoint不覆盖既有实验。

## 验证与监控

测试验证跨两轮模式切换、评估恢复、统计零变化、affine仍更新、默认关闭、非跟踪BN拒绝、恢复策略一致性。真实训练的每轮首batch与轮末日志应显示 `changed_buffers=0`、`all_bn_eval=true`，哈希应与run_metadata.json中的bn_reference_sha256一致。

复用45分钟检查任务监控本实验；只在新训练后最佳WER、正常结束、异常或需要处理时通知。结束需结合末轮checkpoint、完整Dev、早停/第10轮日志确认，不能只凭进程消失。结束后暂停检查，不自动启动蒸馏组。
