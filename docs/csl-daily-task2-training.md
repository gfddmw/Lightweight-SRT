# CSL-Daily Task 2：时间增强与训练期辅助监督

目标仍为 Dev WER <35%，再向30%靠近；本轮只建立并验证训练改进，不以训练损失下降代替完整 Dev 结果。目标体验为边做手语边显示可修订结果，停手后约1秒定稿；手机端延迟仍须后续实测。

## 实现与边界

- 时间增强在 padding 前对整段 joint 线性重采样，再同步重算 bone/motion；第一帧 motion 为零。恒等倍率保留 joint，缺失关键点不被插值成有效观测。GT 不变，输出长度遵守含连续重复 gloss 的 CTC 最短路径要求。
- Dev/Test 禁用数据增强；时间增强与无法同步的逐帧教师缓存组合显式报错。本轮仅使用 GT CTC。
- 三个辅助头属于 `MultiTaskLoss`，不属于部署学生。输入是 STGCN 已下采样的 joint/bone/motion 分支特征，头使用 kernel=5、stride=1、padding=2。有效长度为 ceil(原始帧数/4)，头内 FP32 计算支持 AMP 编码器输出。
- E3 先冻结学生参数和 BN 状态，仅预热外置辅助头200步、lr=0.001，再联合训练，辅助权重0.1。预热使用独立数据加载器并恢复随机状态，不改变正式训练采样顺序。
- 每轮记录主/辅助损失、第一批分支梯度范数与加权比例、显存和逐句 Dev 预测。训练 checkpoint 分开保存辅助头状态；按 Dev 选择的部署候选只保存学生权重。
- 不可对齐样本默认报错。全量实际 NPY 长度审计没有不可对齐样本；S006642_P0000_T00 索引旧长度10，实际24帧，按实际长度处理，不删除样本。

## 独立对照

| 实验 | 相对 E0 唯一研究变量 |
|---|---|
| E0 | 当前 anchor 继续 GT CTC，作为同预算新控制 |
| E1 | 以0.5概率做±5°空间旋转；尺度1、平移0 |
| E2 | 全样本0.8–1.2倍时间重采样 |
| E3 | 三分支辅助 CTC，独立预热后权重0.1 |

四组均从同一 `distilled_native_kd_l3/best_model_by_calibrated_dev_wer.pt` 初始化，seed=42，AdamW lr=1e-5，encoder倍率0.5，weight_decay=1e-4，batch=4，累积8，AMP，2 workers，torch_threads=1。最多10轮，Dev plateau降学习率与早停规则一致。所有组统一开启已有的 activation offload：将反向所需激活移至主机内存，不重新计算 BN/dropout 前向。

Dev 固定 hand42、FP32、batch=8、beam=10、top-k=12、temperature=1.9、blank_bias=-0.12、无语言模型。每组 epoch 0 必须复现38.627187079407804%；每轮必须覆盖1077句、8173个参考 gloss。源码、checkpoint、输入文件、词表和逐句预测均保存哈希，任一异常即停止队列，不自动重试或改配方。

## 验证与运行

相关12组回归测试共196项通过（2026-10-16），包括真实 hand42 编码器时间轴、半精度特征、重复 gloss 可行性、缺失点插值、持久 worker 的采样顺序、预热冻结 BN、辅助状态恢复及队列完整性。现有 AMP 弃用与 CPU pin_memory 提示不影响通过状态。

预检入口：`scripts/evaluation/smoke_cslt_task2.py`。预检包含完整 Dev、最长四条实际训练样本、时间增强1.2倍上限、辅助预热和主模型不变验证，以及包含梯度累积与已建立 Adam 状态的两次参数更新。预检中的每次更新仅累积2个微批用于内存压力验证，损失除数仍为8；正式实验累积8个微批。

初次预检记录保留于 `output/edge_wer_roadmap/20261015_task2_preflight_v1/`：Dev 与 E0/E1/E2 通过，E3 暴露重复时间下采样错误。该失败记录不可用作启动凭证。修复后必须生成新的完整通过记录。


修复后的 `20261016_task2_preflight_v2/preflight.json` 已通过，完整 Dev WER=38.627187079407804%，学生参数15,231,674，E3额外训练参数7,705,215（不部署）。预检辅助预热2步，学生状态哈希保持不变；正式实验预热200步。

| 探针 | 输入最大帧数 | 峰值 allocated MiB | 结果 |
|---|---:|---:|---|
| E0 | 898 | 566.3 | 有限损失、梯度与参数更新通过 |
| E1 | 898 | 568.6 | 有限损失、梯度与参数更新通过 |
| E2_max_duration | 1078 | 630.8 | 有限损失、梯度与参数更新通过 |
| E3 | 898 | 686.4 | 有限损失、梯度与参数更新通过 |

上述为 RTX 4060 Laptop GPU 的 PyTorch 训练分配峰值，未包含主机卸载内存、CUDA上下文或其他进程；不是手机推理占用。

运行命令（输出目录必须不存在）：

```powershell
E:/python/python.exe scripts/evaluation/smoke_cslt_task2.py --activation-offload --output-dir output/edge_wer_roadmap/20261016_task2_preflight_v2
E:/python/python.exe scripts/train/run_cslt_task2_experiments.py --output-root work_dir/CSL/edge_task2_20261016 --preflight output/edge_wer_roadmap/20261016_task2_preflight_v2/preflight.json
```

2026-10-16 00:04（Asia/Shanghai）已启动串行队列，目录为 `work_dir/CSL/edge_task2_20261016/`；启动日志位于 `output/edge_wer_roadmap/20261016_task2_launch/`。当前进入E0，后续E1/E2/E3等待前组成功完成。

队列 `manifest.json` 记录各实验状态；每组子目录保留命令、训练日志、每轮 checkpoint、逐句预测和最终 `training_summary.json`。训练期间不要修改冻结源码或输入；任何实际改动应在新目录重新验证。

截至2026-10-16下午，E0/E1训练后最佳分别39.2757%/39.2267%；E2第2轮达到38.4559%，第4轮因非有限梯度中断。修复和新恢复队列详见 `docs/csl-daily-task2-recovery.md`。不能宣称已达到35%或端侧实时。辅助监督不增加部署学生参数；时间增强不增加推理算子。手机速度、导出大小和压缩损失仍在后续任务验收。
