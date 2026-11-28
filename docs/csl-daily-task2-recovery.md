# Task 2：E2 中断诊断与恢复

2026-10-16（Asia/Shanghai）检查确认：E0/E1均在第5轮早停，训练后最佳Dev分别39.275664%、39.226722%，未优于初始38.627187%。E2时间增强第2轮为38.455891%（1077句、8173个参考gloss，S=1894、D=1024、I=225），相对基线少14个编辑错误；第3轮为38.578245%。尚未达到35%。

## 中断证据

原目录 `work_dir/CSL/edge_task2_20261016/` 保留失败状态。E2在第4轮第2784批、2026-10-16 14:50遇到非有限梯度；队列随后停止，E3未启动。`E2/failed_batch.json` 保存最后微批的样本与增强后长度：

| 样本 | 帧数 |
|---|---:|
| S001112_P0008_T00 | 258 |
| S007227_P0000_T00 | 130 |
| S007354_P0003_T00 | 178 |
| S005132_P0009_T00 | 99 |

异常来自 `clip_grad_norm_(error_if_nonfinite=True)`，此前损失有限。旧实现在 `GradScaler.step/update` 前直接抛异常，阻断了AMP的动态缩放恢复。第3轮checkpoint scale=65536，growth_tracker=1728，growth_interval=2000；第4轮第272次更新后会升到131072，与后续溢出相符。但旧记录缺少前7个累积微批、完整RNG状态与故障时权重，不能断言是哪一条样本或哪个算子首先溢出。

## 修复契约

- 先unscale并检查各梯度元素。AMP出现inf/NaN时，通过公开GradScaler API跳过本次完整累积更新并降低scale；不对NaN做裁剪，不更新权重或Adam状态。
- 所有样本仍参与数据遍历和训练损失统计，但该累积窗口的梯度更新会被舍弃。这是明确记录的数值恢复，不是数据过滤。每次事件保存全部累积样本ID、帧数、批次、前后scale、异常梯度张量数、累计及连续跳过次数到 `amp_overflow_events.jsonl`，并进入每轮指标与checkpoint。
- 连续3次溢出仍停止；FP32异常、非有限损失、以及有限梯度元素导致的非有限范数仍报错，不屏蔽持续数值问题。
- 部署学生结构、参数量和解码协议不变。无异常时保持原梯度裁剪阈值与优化器更新流程。

## 恢复边界

使用 `E2/epoch_3_loss_0.5149.pt` 恢复模型、Adam、scheduler、GradScaler和早停状态，从第4轮整轮重跑，仍以第2轮38.455891%的权重为当前最佳。原checkpoint未保存worker及全部RNG状态，因此这次是有明确记录的继续训练，不能称为中断点逐位精确恢复。E3仍从原始anchor独立初始化。

新入口 `scripts/train/resume_cslt_task2_experiments.py` 只接受“E0/E1已结束、E2失败、E3等待”的父实验；要求新输出目录和通过源码/数据/checkpoint哈希检查的CUDA预检。复制的epoch0–3 Dev历史明确标记为继承历史，不假称重新测量。恢复点额外复测完整Dev并验证已加载Adam状态的实际反向更新。E2成功结束后才启动E3。

```powershell
E:/python/python.exe scripts/evaluation/smoke_cslt_task2.py --activation-offload --resume-checkpoint work_dir/CSL/edge_task2_20261016/E2/epoch_3_loss_0.5149.pt --output-dir output/edge_wer_roadmap/20261016_task2_preflight_v3
E:/python/python.exe -u scripts/train/resume_cslt_task2_experiments.py --parent-root work_dir/CSL/edge_task2_20261016 --output-root work_dir/CSL/edge_task2_recovery_20261016 --preflight output/edge_wer_roadmap/20261016_task2_preflight_v3/preflight.json
```

原始实验、最佳权重及失败证据不覆盖。恢复实验完成前，时间增强只具有单次运行的小幅改善证据，不宣称统计显著或端侧实时验收通过。

## 验证与启动记录

修复后的综合回归202项通过，随后新增的连续3次溢出停止集成测试也通过（含相关重跑20项通过）。真实CUDA预检 `output/edge_wer_roadmap/20261016_task2_preflight_v3/preflight.json` 状态为passed：原anchor复现38.627187%，第3轮恢复点复现38.578245%；E0/E1/E2/E3与恢复点共5组长序列训练探针均通过。人工注入溢出时scale由8降至4，权重/Adam状态不变，随后有限梯度正常更新。

恢复队列于2026-10-16 16:42（Asia/Shanghai）启动，状态文件为 `work_dir/CSL/edge_task2_recovery_20261016/manifest.json`，启动日志在 `output/edge_wer_roadmap/20261016_task2_recovery_launch/`。E0/E1结果沿用父实验；E2新的每轮结果和E3结果写恢复目录。
