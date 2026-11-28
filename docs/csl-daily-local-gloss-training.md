# 局部词片段分类：代码、验证与训练命令

本轮只增加训练期局部词分类，不自动启动完整训练。控制组与实验组均沿用时间增强和序列蒸馏。是否降低WER或时延，需要完整对照和后续部署验证。

## 实现

使用学生自己的GT-CTC Viterbi路径，把同一词出现位置对应的非blank帧作为自动词片段。对这些帧的编码器特征均值池化，再由独立LayerNorm+Linear头做词分类。对齐路径和置信度不反传；分类损失可更新编码器和辅助头。重复词按出现位置处理，padding不进入对齐或池化。

这些是自动伪边界，默认允许只有一帧的片段；置信度阈值不能证明真实边界准确。低置信度或无法对齐的词只跳过辅助损失，完整样本仍参加GT CTC和序列KD。辅助损失除以全部GT词数，避免只保留少量容易词后放大损失。

辅助头属于criterion，完整训练检查点保存其权重和优化器状态；用于导出的学生检查点只保存学生模型。默认辅助权重0，旧模式不创建该头。恢复训练时禁止静默改变权重、阈值或最短片段长度。

核心文件：

- `src/student_model/architecture/local_gloss_classification.py`：局部分类与对齐筛选。
- `src/student_model/architecture/logit_loss.py`：GT CTC＋序列KD＋可选局部分类。
- `src/student_model/train_cslt.py`：CLI、优化器、诊断、保存及恢复。
- `scripts/train/run_cslt_local_gloss_experiment.py`：新目录保护、来源校验、预检、完整对照命令及结果审计。

## 固定的两组设置

| 项目 | control | local |
|---|---|---|
| 初始化 | 原序列KD第2轮，完整Dev WER38.333537% | 相同 |
| 主损失 | GT CTC＋0.1×序列KD | 相同 |
| 局部分类权重 | 0 | 0.05 |
| 最低对齐GT平均概率 | 0.3（不启用头） | 0.3 |
| 最短分配非blank帧数 | 1（不启用头） | 1 |
| 时间增强 | 0.8–1.2倍，训练集 | 相同 |
| batch/累积 | 2/16，有效32条 | 相同 |
| 训练预算 | 最多10轮，patience3/start3 | 相同 |

seed42，AdamW lr1e-5、encoder倍率0.5、weight_decay1e-4，AMP，不卸载激活，CUDA allocator上限0.7。Dev固定1077句/8173参考词、FP32、batch8、beam10/topk12、temperature1.9、blank bias−0.12。只使用现有完整Train序列候选缓存；Test不参与训练/选模。

## 直接启动完整对照

在PowerShell执行：

```powershell
Set-Location -LiteralPath "E:\A-NJU\Lightweight-SRT"
& "E:\python\python.exe" -X utf8 scripts/train/run_cslt_local_gloss_experiment.py `
  --variant both `
  --preflight output/local-gloss-smoke-20261111 `
  --output-root work_dir/CSL/local_gloss_20261111 `
  --epochs 10
```

`both`会先跑control，再跑local，两组串行。只想启动局部监督组时，将`--variant both`改为`--variant local`。正式运行必须使用匹配的已完成smoke；不因检查通过自动发布或替换APK。

启动阶段会先读取并校验Train/Dev骨架、缓存和源码，完成后才输出`Started control`。训练器的逐批输出写入各组日志，不会全部显示在启动窗口。

查看实际展开的完整训练器命令（只打印，不训练）：

```powershell
& "E:\python\python.exe" -X utf8 scripts/train/run_cslt_local_gloss_experiment.py `
  --variant both --output-root work_dir/CSL/local_gloss_20261111 --print-only
```

如果改动了训练源码、骨架、初始化、标签、候选缓存或局部权重，需要重新预检并选择一个不存在的输出目录：

```powershell
& "E:\python\python.exe" -X utf8 scripts/train/run_cslt_local_gloss_experiment.py `
  --smoke --variant both --output-root output/local-gloss-smoke-20261111-v2
```

然后正式命令的`--preflight`改为新预检目录；正式输出目录也应保持全新。预检每组仅32个微批、2次优化器更新，初始和结束都会评估完整Dev。预检的短训练WER不能当成方法收益。

## 查看日志

```powershell
Get-Content "E:\A-NJU\Lightweight-SRT\work_dir\CSL\local_gloss_20261111\local\train.log" -Tail 30 -Wait
```

control运行时先查看`control/train.log`，local目录在后续启动时生成。`manifest.json`记录总体状态，`launcher.stderr.log`含进度、警告和异常。Ctrl+C退出日志查看不会停止训练；在前台启动命令所在窗口按Ctrl+C则会终止这次实验。

新增日志字段：`LocalGloss`、`coverage`、`accepted_tokens`、`low_confidence_tokens`、`invalid_alignment_samples`。每轮Dev JSON和完整checkpoint保存同名诊断；接受率低不应自动降低阈值，需先审核片段质量并新开对照。

## 验证边界

本轮相关回归243项通过，独立审查修正了控制组空配置读取、预检未绑定实际骨架和未证明参数更新的问题。预检审计要求：所有模型/头/优化器张量有限、没有AMP跳过、至少两次成功优化器更新、学生参数变化、局部头相对初始哈希变化，并有实际被接受的词片段。

初始学生哈希`dafaaffae0c4d93638c48a793a1bcebbbe34c09ea2ee4a5b8bcd7e5f262b704e`；候选缓存哈希`1c22eaf287062f4af14e644046801f3c160452aeb4c014d982d79dbb9168931d`。实际Train/Dev骨架整体哈希也进入预检身份，特征改变后不能复用旧预检。

实际smoke已完成：两组各32微批、2次成功Adam更新，均无AMP跳过；初始完整Dev WER均复现38.333537%。学生参数保持15,231,674；仅局部组新增1,543,381个训练期辅助参数。局部组接受388/420个GT词出现位置（92.38%覆盖），其余32个因低置信度跳过，无无法对齐样本；这不是准确率。保存的局部头、学生及优化器状态均有限，学生和局部头相对初始状态确实变化。

完整训练尚未启动。预检记录：`output/local-gloss-smoke-20261111/manifest.json`；实际展开的命令：`output/local-gloss-training-commands-20261111.json`。未完成或失败的预检不能启动完整训练；短训结束Dev数值不用于宣称方法提升。
