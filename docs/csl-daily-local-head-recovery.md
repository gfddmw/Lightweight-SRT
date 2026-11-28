# 无收益微调后的局部辅助头恢复实验

2026-11-15。上一轮控制/MWER各5轮均未超过共同初始模型38.11329988988132%，
因此本轮检查继续训练的状态，而不是叠加新损失。Test及安卓产物保持原状。

## 诊断发现

局部分类头属于训练criterion，不在部署student中。此前用`--load_model_checkpoint`只加载student，
即使student来自已完成局部分类训练的epoch6，辅助头仍重新随机初始化。
这不是原命令违反约定，但会改变继续训练的初始梯度，需要单独对照。

从Train固定抽取64条（seed20261115），同一初始student、同一输入、eval模式下比较GT CTC和辅助分类对编码器特征的梯度：

| 指标 | 随机辅助头 | epoch6训练好的辅助头 |
|---|---:|---:|
| 分类loss中位数 | 7.5259 | 5.0524 |
| 加权辅助梯度/GT梯度范数比中位数 | 0.11136 | 0.11396 |
| 与GT梯度夹角cosine中位数 | -0.000517 | 0.008947 |
| 与GT梯度方向相反的样本数 | 35/64 | 9/64 |

探针重新生成的随机头哈希与上一轮真实初始辅助头一致；完整epoch6的student张量字节也与当前最佳student完全一致。
这些值支持验证辅助头恢复，但不证明随机头是性能退步的主因。
探针只比较GT CTC方向，不等于所有蒸馏梯度之和，也不等于准确率。

完整1077条Dev的BN反事实诊断（其他参数不变，只换回初始模型BN统计）：

| 条件 | 原训练末轮WER | 换回初始BN后的WER |
|---|---:|---:|
| 控制组epoch5 | 38.3213% | 38.1867% |
| MWER组epoch5 | 38.3091% | 38.2112% |

两者仍未超过初始38.1133%。这些是Dev诊断，不能视为部署改进；本轮不改变BN训练策略，避免同时改变两项因素。
原模型完整Dev逐句输出已复现，独立审查重新计算了三份诊断预测的全部编辑错误。

产物：`output/mwer-recovery-diagnostics-20261115/`，包含Train探针、三份完整Dev预测、BN诊断与状态。

## 新增功能

训练器新增显式`--load_local_gloss_checkpoint`。在新实验中，它只恢复局部分类头；要求：

- 已通过`--load_model_checkpoint`加载student，且局部分类开启；不能与完整resume或预训练encoder加载混用。
- 来源完整检查点中的student与当前student全部键、形状、dtype、张量字节完全相同，包括BN计数和统计。
- 局部分类配置一致，criterion状态恰好包含有限且形状/dtype匹配的局部头张量。
- 来源文件加载前后SHA256一致；元数据记录来源路径、SHA、epoch及载入头哈希。

优化器/调度器重新创建，不读取来源优化器；这不是完整断点恢复。
在后续合法resume中，来源记录保留，训练器按正常resume恢复当时的辅助头，不重新打开最初来源文件。
默认不开启此选项，原训练行为保持一致。

实际来源：`work_dir/CSL/local_gloss_20261113/local/epoch_6_loss_0.9567.pt`。
SHA256：`6f3cb6e8c17b2361f5cf22c27c0098ec85f9860ec618a767ef7ea2d5b1bc5303`。
训练好的头SHA256：`4fb821bba19fdc0335ff05dd389a18e866f5cee49e3e5a27d7b3badf3ac07acf`。

## 对照与验证

两组均用当前最佳student、seqKD0.1、local0.05、时间增强0.8–1.2、seed42、AdamW1e-5、encoder LR×0.5、
batch2/accumulation16和AMP；MWER均关闭，BN策略一致。
组间只改变辅助头初始状态：fresh为原随机头，restored为匹配epoch6的训练好头。

139项定向回归通过（辅助头恢复、原训练器、局部分类、序列KD、MWER及BN测试）；独立审查无预检阻塞问题。
先进行每组32 microbatch、两次真实更新的CUDA预检，检查student/头/优化器有限、更新实际发生、来源头载入已建立，
并逐句复现相同初始完整Dev。只有同源码/输入/初始化的预检完成后，才允许正式运行每组最多5轮的对照。
训练状态以manifest为准，短训末轮WER不能视为精度收益。

```powershell
Set-Location E:\A-NJU\Lightweight-SRT
& E:\python\python.exe -u -X utf8 scripts/evaluation/diagnose_cslt_training_recovery.py --output output/head-diagnostics-NEW --samples 64
& E:\python\python.exe -u -X utf8 scripts/train/run_cslt_local_head_recovery.py --output-root output/head-smoke-NEW --diagnostics output/head-diagnostics-NEW --smoke
& E:\python\python.exe -u -X utf8 scripts/train/run_cslt_local_head_recovery.py --output-root work_dir/CSL/head-recovery-NEW --diagnostics output/head-diagnostics-NEW --preflight output/head-smoke-NEW --epochs 5
```

所有输出目录必须不存在，旧实验保留。当前预检目录为`output/head-recovery-smoke-20261115`；
正式目录计划为`work_dir/CSL/head_recovery_20261115`，是否已启动/完成请查manifest。

## 已核验的启动记录

两组CUDA预检均完成，参数及优化器状态有限，各发生2次真实更新，无AMP跳步。初始student与Dev逐句输出一致，辅助头初始哈希按预期不同，恢复组头哈希为4fb821bba19fdc0335ff05dd389a18e866f5cee49e3e5a27d7b3badf3ac07acf。
短训末轮fresh/restored的Dev分别38.2479%/38.2357%，仅用于运行验证，不是精度收益证据。
正式runner PID37304已在后台启动，日志output/head-recovery-launch-20261115。每组最多5轮，先fresh后restored；完整训练结果尚待产生。
