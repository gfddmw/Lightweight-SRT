# 选择性蒸馏显存优化与调试（2026-10-14）

## 结论与限制

新增 `--activation_offload`：将 autograd 为反向传播保存的中间张量存到普通 CPU 内存，按需复制回 GPU。保持 batch4、累积8、学习率、词级损失、样本顺序和学生 BN 更新方式不变；不重算前向，所以不会额外更新 BN 或重采样 dropout。参考模型仍为冻结 FP32 eval 副本。代价是更多主机内存、数据传输及较慢训练。

原实验在第1轮最后记录3550/4601后报CUDA OOM，只有epoch0 checkpoint；缺少故障样本及当时显存记录，**不能确定原故障的精确触发批次或排除显存碎片/外部占用**。重建seed42顺序后，附近3557批次包含410帧样本；此前1276批次含全训练集最长898帧样本，已经通过过。因此不能简单断言原故障就是最长样本引起。

本次重放原实现的162、410、727、898帧批次均能通过，但898帧峰值达到4843.28 MiB，缓存保留6170 MiB，显示余量有限。优化降低了可测的显存压力；短压力测试不能保证整轮在任意外部显存占用下绝不OOM。

## 实际验证

同初始化、同一批数据、同精度，四个首轮batch的CTC/KD/保留/总loss逐项完全相同：

| 最大帧数 | 原实现峰值 MiB | CPU卸载峰值 MiB |
| ---: | ---: | ---: |
| 162 | 1025.81 | 247.66 |
| 410 | 2349.55 | 469.36 |
| 727 | 3969.25 | 685.83 |
| 898 | 4843.28 | 797.44 |

898帧配对峰值下降约83.5%。另用集成后的上下文重复4组，共16个长短交替batch（重复使用16条视频，共64次样本处理）、2次累积优化器更新，全部完成；含AdamW状态后的最高已分配显存916.57 MiB，最高reserved1460 MiB。参考模型参数及缓冲区哈希不变。

最初尝试PyTorch `save_on_cpu(pin_memory=True)`，在727帧批次的锁页主机内存分配处也报告CUDA OOM，因此最终使用 `pin_memory=False`，不依赖大规模锁页分配。

相关回归：**231 passed，3 subtests passed，42 warnings**。CPU及真实CUDA小网络测试逐项验证loss、梯度和BN缓冲区完全一致；训练器集成测试覆盖开关两种模式、epoch0保留及metadata落盘。警告为现有AMP接口弃用和CPU pin-memory提示。真实完整模型验证了loss一致性、有限梯度更新及参考不变；未宣称完整模型全部梯度逐位比较。

## 故障可观测性

训练器每个batch在CUDA操作前原子写入 `current_batch.json`，包含epoch/batch、样本ID、原始帧数、allocated/reserved/peak/free显存。运行时异常写入 `failed_batch.json`，保留原错误及失败后显存快照，再抛出错误；不会跳过样本、自动缩batch或重试。

## 产物及下一次运行

- `output/selective_oom_batch_audit_20261014.json`：原seed42第一轮全部batch及帧长。
- `output/debug_selective_memory_20261014.py`：一次性CUDA探针，不保存checkpoint。
- `output/selective_memory_before_20261014.json`：原实现4批重放。
- `output/selective_memory_offload_20261014.json`：锁页方案失败证据。
- `output/selective_memory_offload_pageable_20261014.json`：普通CPU内存方案16批压力测试。
- `output/selective_memory_integrated_20261014.json`：使用训练器最终上下文的16批压力测试。
- `output/selective_memory_tests_20261014.log`：回归测试日志。
- `work_dir/CSL/hand42_selective_offload_prepared_20261014/experiment_manifest.json`：更新后的源码哈希及单组最多10轮命令，已开启CPU卸载。

完整训练尚未重新启动，监控任务仍暂停。旧失败实验及checkpoint保持原样。由于没有训练后的checkpoint，下次应从38.627187079407804%的初始化重新训练，不能称作从第3550批续训。新配置仍使用完整1077条Dev、FP32 beam10/topk12/T1.9/blank_bias=-0.12进行模型选择，当前没有新的WER改善结论。

## 完整训练重启记录

2026-10-14用户授权后，已在新目录 `work_dir/CSL/hand42_selective_offload_seed42_20261014` 从原始初始化重启单组完整训练（最多10轮，早停patience3/start_epoch3）。67项输入哈希核验通过，activation_offload=true；epoch0完整1077条Dev精确复现38.627187079407804%，参考哈希及评估口径一致。训练PID22564、监督PID38116，实际身份以launch.json和命令行为准。已进入第1轮，45-csl监控恢复ACTIVE、每45分钟检查。尚无训练后Dev结果。
