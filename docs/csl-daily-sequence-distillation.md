# CSL-Daily：时间增强＋整句 CTC 序列蒸馏

2026-11-11。本轮落实文献调研后的第一项实验：沿用现有数据、MSKA教师和hand42学生，在训练期传递完整gloss候选的概率。新的Dev收益须以训练完成记录为准；功能接入、缓存生成和预检不是准确率成果。

## 方法和对照

R0只用GT CTC和0.8–1.2倍整句速度增强；R1增加整句N-best序列KD。两组从现有时间增强最好权重初始化，完整Dev已重新复现 **38.45589134956564%**。不继承旧优化器。

教师候选仅使用18,401条Train缓存。每条用原始logits独立beam8/topk12生成至多8个不同gloss序列，另加入缺失的GT；不使用GT限制候选词、不加推理温度/blank bias/语言模型/词奖励。随后用CTC前向算法重算每条候选所有合法对齐路径的概率，候选集内归一化为教师目标。合法词表为4–2003，blank2004，全2005类仍参与原始softmax概率计算。

学生在增强后的骨架输入上重算完整候选的CTC概率并反传。重复词的额外blank时间要求参与可行性检查；不可行候选过滤后重新归一化，不能用静默零损失代替。GT CTC始终保留，候选权重不反传。

**两组GT损失与KD均按该batch总GT词数归一化。** 这与旧实验的逐句归一化不同，因而必须用新的R0公平对照，不能将旧38.46%与新R1的全部差异归因于KD。

## 已完成验证

- 254项相关回归检查通过，覆盖CTC概率穷举、重复词、空候选序列、padding、教师detach、真实CUDA反向、Train/Dev边界、映射/哈希、训练主入口、恢复目标一致性和实验启动器。
- 独立审查后修正了预检样本候选附加、AMP初始scale不一致及预检源码覆盖检查。
- 8条真实Train候选生成成功；随后完整Train候选生成完成，共 **152,052条候选**。平均候选熵1.3604，GT在候选集内平均概率0.3671。这些是Train目标诊断，不是Dev准确率。
- 全量缓存、索引/词表、教师manifest/质量门、逐文件tensor和源码均记录哈希。缓存加载拒绝Dev/Test ID、标签改变、缺少Train、特殊token、重复候选和损坏来源。部分缓存不能进入正式训练。
- 预检在完整1077句、8173参考词上复现初始WER，未使用Test。

## 内存策略调整的依据

首次不卸载激活、batch4的最长序列压力测试在motion GCN前向触及显存上限（PyTorch已分配约5.17GiB；进程上限为整卡的70%）。它没有进入正式训练，失败记录保留在 `output/sequence-kd-20261111/preflight-no-offload/`。

随后为两组同时测试batch2、累积16次，保持每次更新32个样本。历史训练使用过batch4/累积8和CPU激活卸载；新组微批大小变化也由新的R0控制。是否启用卸载以新CUDA预检为准，两个组必须一致。小批次并不保证更快，也不能当成手机推理速度改进。

第二次真实CUDA预检已通过：batch2/累积16、不卸载激活，两组各完成两次真实Adam更新，覆盖1.2倍时长的最长训练序列；PyTorch峰值已分配内存R0约2.95GiB、R1约2.99GiB。R1加权KD/GT的logits梯度范数比约0.09144，有限且非零，正式KD权重固定0.1。预检耗时是实现/内存探针，不能比较推理速度。

## 文件与运行

- 损失：`src/student_model/architecture/sequence_ctc_kd.py`。
- 缓存：`src/common/sequence_kd_cache.py`、`scripts/feature_extraction/cache_ctc_teacher_sequences.py`。
- 接入：`src/common/datasets/cslt_dataset.py`、`src/student_model/architecture/logit_loss.py`、`src/student_model/train_cslt.py`。
- 预检：`scripts/evaluation/smoke_cslt_sequence_kd.py`。
- 同预算两组启动及完成审计：`scripts/train/run_cslt_sequence_experiment.py`。

候选缓存：`processed/csl_daily/mska_sequence_train_20261111/sequence_cache.json`，SHA256 `1c22eaf287062f4af14e644046801f3c160452aeb4c014d982d79dbb9168931d`。来源是原有MSKA fused缓存，不重新提取教师、不使用外部数据。

初始学生：`work_dir/CSL/edge_task2_recovery_20261016/E2/best_model_by_dev_wer.pt`，SHA256 `60879b7f3cca54104a34f40adf8774756c093e3a1d8942f046e3854b143dbbdf`。

```powershell
E:/python/python.exe -X utf8 scripts/evaluation/smoke_cslt_sequence_kd.py --cache processed/csl_daily/mska_sequence_train_20261111/sequence_cache.json --output-dir output/sequence-kd-20261111/<new-preflight-dir> --kd-weight 0.1 --batch-size 2
E:/python/python.exe -X utf8 scripts/train/run_cslt_sequence_experiment.py --cache processed/csl_daily/mska_sequence_train_20261111/sequence_cache.json --preflight output/sequence-kd-20261111/<passed-preflight-dir>/preflight.json --output-root work_dir/CSL/<new-run-dir> --kd-weight 0.1 --batch-size 2 --epochs 10
```

所有输出使用新目录。源码和输入在启动及组间/完成时复核；发现改变则不把运行标记成功。每轮保存逐句Dev预测、S/D/I、检查点和训练诊断，正常结束后才生成比较结果。恢复训练必须保持候选缓存、归一化和KD权重/调度一致。

配置：seed42、AdamW lr1e-5、encoder倍率0.5、weight_decay1e-4、AMP；每组最多10轮、Dev plateau与patience3/start3早停。Dev固定FP32、batch8、beam10/topk12、temperature1.9、blank bias−0.12。R1先跑、R0随后串行，两组不并发抢同一显卡；报告各自训练后最佳与包括epoch0的最佳。

## 结果边界

目标仍为完整Dev WER<35%（至多2860个编辑错误），之后需多seed及独立Test确认。当前部署资产保留。本方法不增加学生推理主路径算子，也不自动降低已有推理耗时；压缩与手机测速属于下一步独立验证。

本轮正式实验目录为 `work_dir/CSL/sequence_kd_20261111/`，状态以其中 `manifest.json` 为准，启动证据与预检在 `output/sequence-kd-20261111/`。两组现已完成，最终结果如下；源码和实验原记录均保留。

启动观察：R1已实际进入第1轮，记录于output/sequence-kd-20261111/verified-launch.json；R0等待串行执行。尚无训练后Dev WER，不能宣称准确率改善。

诊断读取提示：训练器将每batch诊断数值累计，累计candidate_entropy字段不是最终均值；平均候选熵应使用candidate_entropy_sum/total_samples。此字段不参与损失、选模或早停。

## 最终结果（完整Dev复核）

两组均正常退出码0，第5轮早停，最好检查点均为第2轮。完整1077句、8173参考词，每轮预测覆盖、参考标签、S/D/I、预测文件哈希及选中权重哈希已再次审计。北京时间2026-11-11 03:44完成全部队列。没有运行新Test或替换安卓部署。

| 方法 | 最好Dev WER | 替换S | 漏词D | 插入I | 编辑错误合计 |
|---|---:|---:|---:|---:|---:|
| 初始时间增强权重 | 38.455891% | 1894 | 1024 | 225 | 3143 |
| R0：GT CTC＋时间增强 | 38.419185% | 1921 | 979 | 240 | 3140 |
| R1：R0＋序列KD，权重0.1 | 38.333537% | 1924 | 977 | 232 | 3133 |

相对初始权重R1少10个编辑错误（−0.122354个百分点）；相对同预算R0少7个（−0.085648个百分点）。R1对比R0有22句编辑数下降、15句上升、1040句编辑数不变；2句从完全正确变为有错，没有句子从有错变为完全正确。WER略降不等于整句语义正确率提高。

额外做了20000次配对句级bootstrap（固定seed20261111），R1−R0 WER差值的95%百分位区间约为 **[−0.2331,+0.0605]个百分点**，跨过0；该区间也没有消除单seed和Dev选模偏差。因此当前证据只支持微小数值改善，不支持稳定/显著收益。双方均记录1次AMP溢出跳过并自动回退scale，后续正常完成；它们的训练预算和跳过次数一致，不能声称逐位确定性。

达到严格35%以下仍需从R1的3133错净减少273错。主要错误仍是替换与漏词，相对R0改善主要来自插入减少8个，替换还增加3个，尚未解决核心词辨识瓶颈。不建议仅凭这一结果扩大同配方训练或将其直接发布。下一阶段候选仍为训练期局部词片段监督及输入/对齐审计，并分别做对照。

R1最佳权重：`work_dir/CSL/sequence_kd_20261111/R1/best_model_by_dev_wer.pt`，SHA256 `dafaaffae0c4d93638c48a793a1bcebbbe34c09ea2ee4a5b8bcd7e5f262b704e`。R0权重SHA256 `9337952bbc7498a43ab9f364f652e0cd937236305c6508f5318ae64008522ef4`。

完整复核：`output/sequence-kd-20261111/final-result-audit.json`；自动比较：`work_dir/CSL/sequence_kd_20261111/comparison.json`。本轮训练图以外没有新的推理结构/量化改动，尚无手机时延改善结论。
