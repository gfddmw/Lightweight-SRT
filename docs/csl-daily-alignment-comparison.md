# CSL-Daily hand42：同初始化蒸馏对照（2026-10-13）

## 实验设计

比较相同初始化下的 continued CTC、窗口蒸馏、词序约束蒸馏。先运行词序约束组，再顺序运行窗口组；仅 CTC 组已完成，不重复训练。

| 组别 | 损失 | 目录 |
| --- | --- | --- |
| CTC 基线 | GT CTC | `work_dir/CSL/hand42_ctc_calibrated_seed42_20261013` |
| 词序约束 | GT CTC + 0.1 × ctc_gloss KD | `work_dir/CSL/hand42_alignment_comparison_seed42_20261013/ctc_gloss` |
| 窗口对照 | GT CTC + 0.1 × ctc_window KD | 同上根目录下 `ctc_window` |

三组都完整加载 `weights/experiment_archive_20260907/checkpoints/KD_accuracy_recovery_20260730/distilled_native_kd_l3/best_model_by_calibrated_dev_wer.pt`，而非从 CTC 继续训练的末轮加载。原始 Dev WER 为 **38.627187079407804%**，保留为 epoch 0；新模型必须超过它才能替换最佳 checkpoint。

共同设置：seed=42、AdamW lr=1e-5、encoder LR scale=0.5、weight decay=1e-4、batch=4、累积8步、FP16训练、不启用空间增强、最多10轮。每轮评估，plateau factor=0.5/patience=1/min_lr=1e-6；早停 patience=3、start_epoch=3，以同一 Dev WER 决策。预算上限相同，实际轮数可以因早停而不同。

两蒸馏组使用 `processed/csl_daily/mska_teacher_all_fp32_rawlen/fused` 的已验证 MSKA fused logits，KD temperature=2、weight=0.1，无 warmup/decay。窗口半径=2、blank frame weight=0.1；词序组的教师置信阈值=0.1。无 hand-head KD。

## 词序约束实现

1. 学生与教师分别在原生时间轴上，对**训练集 GT gloss 序列**求 CTC Viterbi 路径；路径计算和教师后验均不反传。
2. CTC 状态使用词的出现位置。相邻重复词必须跨过 blank，不能把相同词的不同出现位置合并，也不能任意跨词匹配。
3. 对同一出现位置，汇聚各自非 blank 状态帧的温度后验，再归一化为非 blank 类分布，计算 KL(teacher || student)。不对时间序列做插值。
4. 教师在该词状态帧上的原始 GT 词概率均值为置信度；小于0.1跳过，其余项乘该置信度。最终按**所有 GT 词数**归一化并乘 temperature²，避免低覆盖率放大少数词。
5. 无合法路径的样本跳过 KD 并计数。完整 GT CTC 始终存在，负责 blank 和序列监督；blank 不参与词级 KL。

诊断日志记录总词数、接受词数、低置信词数、无法对齐的样本数、置信度总和。Dev 解码不使用 GT 强制对齐，GT 只用于计算评估指标。

两种 KD 的汇聚方式、blank 处理和置信加权不同，因此本轮比较的是完整训练方法，不能将全部差异归因于词序约束这一个因素；同一 KD 系数也不代表梯度强度相同。单 seed 结果属于初步验证，若有收益再设计匹配损失形式的消融和多 seed 确认。

## 统一评估与判据

完整1077条 Dev，FP32 CTC prefix beam；beam_width=10、token_top_k=12、temperature=1.9、blank_bias=-0.12、LM weight=0、word bonus=0。不得把训练损失下降或训练集强制对齐结果视为 WER 改善。

CTC 已于 epoch 5 早停：全程最佳仍是 epoch 0 的38.627187%；训练后最佳为 epoch 4 的39.263428%（比初始化差0.636241个百分点）。最终对照同时报告“含 epoch 0 的最佳值”和“训练后最佳值”，与初始化及 CTC 同轮/最佳训练后结果比较。

## 启动与状态

`scripts/train/run_cslt_alignment_comparison.py --output-root work_dir/CSL/hand42_alignment_comparison_seed42_20261013`

该队列只运行上述两组，无自动重试。`comparison.json` 保存 PID、完整命令、代码/初始化 checkpoint/教师 manifest 哈希、各组退出码和结果。第二组开始前再次检查哈希；已有实验输出会拒绝覆盖。进程退出必须同时有最终评估、对应 epoch checkpoint、早停或第10轮完成证据，才算正常结束。每组日志、launch.json、run_metadata.json、dev_metrics_epoch_N.json、best_dev_metrics.json 均在该组目录下。

真实 CUDA 冒烟验证覆盖4个 batch、16个训练样本：两组损失与梯度均有限。词序组接受90/94个词，低置信跳过4个，无无法对齐样本。原始记录为 `output/cslt_alignment_cuda_smoke_20261013.json`；这是实现验证，不是效果结论。

## 最终结果（2026-10-13）

两蒸馏组均在第5轮正常早停、退出码0；已核对末轮和训练后最佳 checkpoint 的 epoch、WER、有限损失及早停状态。队列于北京时间13:41:46结束。完整1077条Dev和所有评估配置一致，两个epoch 0均精确复现38.627187079407804%。

| 方法 | 训练后最佳epoch | 训练后最佳WER | 相对初始化（百分点） | 相对仅CTC训练后最佳（百分点） |
| --- | ---: | ---: | ---: | ---: |
| 仅CTC | 4 | 39.263428% | +0.636241 | 0 |
| 词序约束KD | 4 | 39.226722% | +0.599535 | -0.036706 |
| 窗口KD | 4 | 39.043191% | +0.416004 | -0.220237 |

**三组含初始化的最佳均为epoch 0，WER 38.627187%，相对初始化变化为0。** 此次继续训练均未带来超过初始化的收益。窗口组的训练后最佳比词序组低0.183531个百分点；本次单seed结果不支持当前词序约束实现优于窗口KD，也不能推广为所有词序对齐方法无效。

词序组每轮接受127960/133720个词（约95.69%），低置信跳过5760个，无法对齐样本为0。全部记录的训练损失有限，日志未见NaN、Inf或梯度相关异常；此诊断不代表WER改善。

保留最佳模型位于各组目录的 `best_model_by_dev_wer.pt`，内容对应epoch 0。训练后最佳仅用于对照分析：

- 仅CTC：`work_dir/CSL/hand42_ctc_calibrated_seed42_20261013/epoch_4_loss_0.3215.pt`
- 词序组：`work_dir/CSL/hand42_alignment_comparison_seed42_20261013/ctc_gloss/epoch_4_loss_0.4972.pt`
- 窗口组：`work_dir/CSL/hand42_alignment_comparison_seed42_20261013/ctc_window/epoch_4_loss_0.5011.pt`

机器可读汇总及所有绝对checkpoint路径见队列根目录的 `comparison_summary.json`。两组结束后已暂停45分钟检查任务；未启动下一组实验。
