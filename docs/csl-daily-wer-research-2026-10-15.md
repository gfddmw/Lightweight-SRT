# 降低 CSL-Daily 学生模型 WER：项目证据与文献调研

日期：2026-10-15。范围：hand42 三流 ST-GCN 的连续手语 gloss 识别，兼顾 Android 部署成本；不是 WLASL 孤立词 Top-1，也不是中文翻译 BLEU。本文完成资料核查和已有预测统计，没有启动新训练。下面的候选方法均尚未在本项目证明降低 WER。

**建议先做速度增强与局部表征监督，再考虑直接优化 WER。** 最新实验不支持继续重复同配方 CTC、固定 BN、窗口/词序/选择性 KL 或小型 n-gram 重排序。主要判断依据是：继续训练的收益未能泛化；低频词识别明显较差；训练中的选择性新教师监督覆盖率很低。输入质量和 padding 也值得先做小规模排查，但目前不能认定它们就是瓶颈。

**1. 当前结果：以实际产物为准**

共同口径：完整 Dev 1077 句、8173 个参考词，FP32，CTC prefix beam10、top-k12、temperature=1.9、blank_bias=-0.12，无 LM/词奖励。表中训练方法报告“训练后最佳”，没有把保留下来的 epoch0 当成新方法的成果。

| 方法 | Dev WER | 相对 anchor / 百分点 | 证据 |
|---|---:|---:|---|
| 保留 hand42 anchor | **38.627187%** | 0 | `output/cslt_bn_diagnostics_20261013/anchor.json` |
| 仅 CTC 继续训练 | 39.263428% | +0.636241 | `docs/csl-daily-alignment-comparison.md` |
| 词序约束 KD | 39.226722% | +0.599535 | 同上 |
| 窗口 KD | 39.043191% | +0.416004 | 同上 |
| 训练期间固定 BN | 39.398018% | +0.770831 | `work_dir/CSL/hand42_ctc_frozen_bn_seed42_20261013/training_summary.json` |
| 选择性 KD + 旧学生保留，CPU activation offload | 39.190016% | +0.562829 | `work_dir/CSL/hand42_selective_offload_seed42_20261014/training_summary.json` |
| 三元 LM 重排序，Dev 搜索最佳 | 38.651658% | +0.024471 | `docs/csl-daily-lm-reranking.md`；解码配置不同，单列比较 |

固定 BN、选择性蒸馏均已在第 5 轮早停；两者包含初始化的最佳仍为 epoch0。部分说明文档只写到启动，因此不能据此再把它们列作未验证的新方向。恢复旧 BN 的推理干预曾减少退步，但训练期间固定 BN 的完整实验没有改善；两项干预不能混为一谈。

现有 MSKA fused 教师 Dev greedy WER=28.655329%、beam WER=28.068029%，来自 `processed/csl_daily/mska_teacher_all_fp32_rawlen/fused/quality_gate.json`。其输入是 HRNet wholebody，beam5/top-k50，与学生的输入、结构和解码均不同：教师有明显参考价值，但这个差距不是学生可通过蒸馏直接兑现的空间。

**2. 本次新增的错误分析**

读取训练索引和已经保存的 anchor Dev 逐句预测，未重新解码、未访问 Test。脚本校验全部 Dev ID、参考词、S/D/I 和总编辑数一致；记录输入 SHA256。机器可读结果：`output/wer_research_20261015/data_audit.json`。

| 训练中该 gloss 出现次数 | Dev 参考词数 | 替换数 | 漏词数 | (替换+漏词)/参考词 |
|---|---:|---:|---:|---:|
| 1–10 | 64 | 43 | 15 | 90.6250% |
| 11–50 | 1620 | 719 | 270 | **61.0494%** |
| 51–200 | 2383 | 541 | 258 | 33.5292% |
| >200 | 4106 | 588 | 513 | **26.8144%** |

这里按训练 token 频次分桶，不是按视频数分桶；指标不含插入，不能称为桶内 WER。最低频一组只有 64 个参考词，解释时要考虑小样本。频率与难度相关不证明频率是唯一原因，也可能混合检测质量、词形相似度等因素。

其他事实：

- anchor 总错误为替换 1891、删除 1056、插入 210。重点需要减少词形混淆和漏识别，而不仅是限制插入。
- 1077 条 Dev 的 gloss-ID 序列中，1076 条未在训练集原样出现。只有 1 条完全重合，不能据此比较“见过句子”和“没见过句子”的准确率；它说明方案需要适应新的词组合。
- 现有错误报告中，11 词以上句子的 WER=43.7198%、删除率=17.6329%；1–5 词句子的删除率=8.1344%。这是关联，尚未控制词汇难度。
- 按当前 4 倍下采样计算，Dev 输出步数/参考词数的中位数为 5.5、最小值约 2.43；考虑相邻重复词后的 CTC 最低长度约束，1077 条均可行。因此不能把漏词简单归因于“CTC 时间步不够”，更不应直接把帧率翻倍。
- 选择性 KD 的 epoch4：新教师有效监督 3908/133720 个 GT 词（2.9225%），旧学生保留覆盖 92.5905%。两项均按全部 GT 词归一化，再乘教师置信度等因子；实际梯度强弱还取决于分布和模型，不能仅从覆盖率推算。训练集上的“旧学生已经正确”并不代表它在新句子、新速度上也会正确。

**3. 优先方案 A：速度增强，配合轻度旋转**

这是最便宜、最适合先验证的泛化方案：训练时改变同一句的签字速度，保持 gloss 顺序和内容；推理网络不增加参数或计算。

文献依据：MSKA 原论文 Table 4(a) 在 PHOENIX-2014T 上报告，Dev WER 从无增强的 24.98 降到时间增强的 20.25，再加旋转为 20.09；继续加平移、缩放反而退步。这个数值属于另一模型和数据集，不可作为本项目预期收益。[MSKA 原文与消融](https://arxiv.org/html/2405.05672v1)

本项目最近的 hand42 对照均未开启空间增强；已有 `src/common/transforms/cslt_augment.py`，但没有对应的速度重采样流程。建议：

- 先用现有参数做纯旋转对照：`spatial_augment_probability=0.5`、rotation=5°、scale_min=scale_max=1、translation=0。数值是本次提出的小范围起点，不是论文最优配方。
- 再实现整句速度变化，起点为目标长度倍率 0.8–1.2，保持全部动作内容，不随机截掉带标签的首尾。训练时检查 `T_out >= gloss数 + 相邻重复词数`。
- 先重采样 joint，再重新计算 bone/motion，并更新有效长度。不能仅改 joint，或把已有 motion 原样复用；缺失点掩码也要同步处理。
- 第一轮用 GT CTC 隔离增强作用。当前 `ctc_selective` 明确拒绝空间增强，旧教师逐帧缓存也不能在改变时间轴后直接沿用。后续结合 KD 时，应使用同步视图教师或真正的序列级目标。
- 左右翻转不是默认选项；手语方向、惯用手、左右身份和标签语义需要单独验证。

若只有增强组的训练 loss 较高、Dev 较低，这是可接受结果。若训练集继续拟合更好而 Dev 更差，不能仅增加训练轮数。

**4. 优先方案 B：辅助 CTC 与低频词表征监督**

当前 `CSLTModel` 已返回 `branch_features`，但 `logit_loss.py` 的识别主目标仍来自 fused `ctc_logits`；没有对 joint/bone/motion 分支分别施加 gloss CTC。可以用训练期辅助头让编码器更直接地学会区分动作，推理时丢弃这些头。

文献依据：VAC 用局部视觉辅助监督和预测一致性缓解特征提取器训练不足；ICCV 2025 的骨架识别工作进一步研究局部时序卷积、区域辅助监督与多阶段共享分类器。前者不是本项目的骨架实验，后者也不是 CSL-Daily 同协议对照，适合作为机制依据。[VAC](https://openaccess.thecvf.com/content/ICCV2021/html/Min_Visual_Alignment_Constraint_for_Continuous_Sign_Language_Recognition_ICCV_2021_paper.html)、[局部时序与区域编码](https://openaccess.thecvf.com/content/ICCV2025W/MSLR/html/Tran_Generalizable_Sign_Language_Recognition_via_Local_Temporal_Convolutions_and_Region-Aware_ICCVW_2025_paper.html)

建议分两步，避免一次加入多个损失：

- B1：`L = L_fused_CTC + λ_aux × mean(L_joint_CTC, L_bone_CTC, L_motion_CTC)`，先试 λ_aux=0.1。新头先在冻结主模型的特征上预热，再低学习率联合训练；主模型初始输出必须复现 anchor。三种流不一定都有独立完整识别能力，应记录各辅助头的性能和梯度，必要时先只保留 joint 辅助头。
- B2：若低频词仍差，使用训练 GT 的 CTC 对齐区间构造 gloss 片段特征，做词级分类或 supervised contrastive/prototype 约束。跨视频的同 gloss 为正例，易混 gloss 为负例；按词出现位置处理重复词。边界置信度不足的片段跳过辅助损失，仍保留整句 CTC。

B2 是根据本地错误分布提出的工程假设，不是声称已复现某篇论文。优先覆盖训练出现 11–50 次的词，采样权重只能来自 train，并设上限；不能根据 Dev 的具体错词定向重训或无限放大极少数样本。首轮也不建议直接把类别权重硬塞进标准 CTC，因为这会改变 blank/路径概率关系。

推理开销：训练期辅助头和对比投影可移除。若新增时序特征块保留在主路径，则要另测开销。已有 `residual_multiscale` 选项不能默认算成新成果；切换它也不等于完整继承 legacy adapter，需显式核对初始化，避免将重新初始化造成的变化误算为结构收益。

**5. 优先方案 C：N-best 最小词错误风险训练（MWER）**

本地 beam50 的 oracle WER=24.5320%，而真实 Top-1=38.7618%，说明现有候选中有更好的序列。小 n-gram LM 没有稳定选中它们，不等于学生本身无法学习更合理的候选排序。

MWER 的做法是在训练集上，直接让模型给低编辑距离候选更高的概率。文献在注意力语音识别中验证了 N-best 风险训练；迁移到本项目的 CTC 骨架模型仍属待验证假设。[MWER 原始研究](https://research.google/pubs/minimum-word-error-rate-training-for-attention-based-sequence-to-sequence-models/)

一个可实现的目标：

`L = L_CTC + λ × [Σ_i Σ_h qθ(h|x_i) · (Edit(h,y_i) − b_i)] / Σ_i |y_i|`

其中候选由训练输入独立解码，`qθ` 是在该样本 N-best 内归一化的序列概率，`b_i` 是不反传的样本基线。候选搜索和编辑距离不反传，但候选概率必须通过当前学生 logits 重新计算并可反传。

- 先试 K=8 或 16，不直接上 beam50；去重候选，并统计是否存在不同风险的有效候选。大量完全正确训练样本可能提供很弱的风险梯度，速度增强后再生成候选值得单独比较。
- 用 CTC forward 算法求每条固定候选的序列 log-probability，包含 blank 和所有合法对齐路径；不要把已缓存、已 detach、受 beam 剪枝影响的 prefix 分数当训练梯度。
- 保留 GT CTC 避免风险目标漂移。λ 的候选起点 0.01/0.05 需结合损失归一化和梯度量级检查，不是可直接照抄的最优值。
- 新训练使用 train 的候选和 GT；已有 Dev N-best 只用于诊断，不能进入损失。不能利用 oracle rank 作为推理特征。

推理结构和解码预算可以保持不变；额外成本集中在训练期候选生成和多次 CTC 概率计算。oracle 只是 GT 辅助的候选集诊断，不能承诺把学生降到 24.53%。

**6. 后续方案：真正的序列蒸馏、输入质量与语义预训练**

| 方向 | 与已有失败方案的区别 | 何时值得做 | 成本 |
|---|---|---|---|
| 序列级 N-best KD | 蒸馏整条 gloss 序列概率，学生 CTC 自行边缘化时间对齐；不是 GT 区间里的 nonblank KL | 增强/局部监督后仍有教师可提供的增量 | 离线教师候选与训练期 CTC 成本；推理可不变 |
| 关键点质量与身体相对位置 | 先验证缺失/插值/左右跳变，再考虑紧凑的 wrist-to-body 特征或部位交互 | 错误集中在检测异常或位置相关易混词时 | 重提取/重训；输入改变后需对齐 Android |
| 骨架—文本语义预训练 | 用训练语料增加词义约束和跨样本表示学习，不只模仿输出 logits | 小规模方案无收益、可承担更长训练时 | 较高；文本模块可只在训练使用 |

序列级 KD 可用 `−Σ_h q_teacher(h|x) log P_student_CTC(h|x)`，并保留真实标签 CTC；教师分布来自完整候选的 CTC 概率重评分。2018、2019 的 CTC 语音研究已经讨论帧级目标错配和序列/片段级候选蒸馏，但这些不是手语模型的直接效果保证。[CTC 序列蒸馏](https://www.isca-archive.org/interspeech_2018/huang18d_interspeech.html)、[片段级 N-best 蒸馏](https://www.isca-archive.org/interspeech_2019/ding19b_interspeech.html)

输入方向有 CoSign 的部位 GCN、互补正则化作为依据，但本项目已尝试 body/face 分支而未超越 anchor，不能只以“加全身点”作为新方案。hand42 已包含图像坐标，并非完全没有手部位置；新增身体参照应保留有用的绝对位置，不能直接把每只手减去腕点后丢掉手与身体的位置关系。[CoSign](https://openaccess.thecvf.com/content/ICCV2023/html/Jiao_CoSign_Exploring_Co-occurrence_Signals_in_Skeleton-based_Continuous_Sign_Language_Recognition_ICCV_2023_paper.html)

提取器代码的 `interpolate_max_gap` 默认值为 999，并会首尾延拓。这提示应保留原始检测有效性和插值长度做分层审计；本次没有核验历史缓存生成参数，不能声称当前缓存一定按该默认值生成，更不能从插值后的非零坐标推断检测可靠。

Sigma（本次阅读的是标注 Under review 的 2025 arXiv v1）研究骨架语义预训练，论文报告 CSL-Daily Dev/Test 26.12/25.92。它说明该方向有研究价值，但其模型、预训练数据和成本不能与 hand42 anchor 直接等同；不建议下一步立刻换大教师。[Sigma 原文](https://arxiv.org/html/2509.21223v1)

**7. 先排除一个实现层面的混杂因素**

`cslt_collate_fn` 将骨架补零到 batch 最长序列；ST-GCN 的 BN/时序卷积前向没有接收有效长度 mask。CTC 中传入有效长度只裁掉损失中的 padding，不会自动消除 padding 对前面层的影响。因此建议用固定 FP32 eval 权重，对同一样本单独输入、与短样本成组、与长样本成组，比较有效区间 logits、尾部预测与 WER；再检查训练 BN 统计与 padding 比例。

这是代码结构提示的待验证风险，本次没有运行该模型探针，也没有证据量化它对 38.6272% 的影响。若影响显著，再比较长度分桶、逐层 mask 或 masked normalization；单纯冻结 BN 的失败不排除 padding 问题，也不能直接支持任何新修复。修改 batch/padding 后应以新协议同时重评 anchor 与候选，不能混用历史指标。

**8. 推荐的最小实验顺序**

| 顺序 | 实验 | 唯一主要变化 | 决策 |
|---|---|---|---|
| 0 | padding 一致性与低频词样本抽查 | 只做诊断 | 决定是否先处理数据/评估混杂 |
| 1 | A1：CTC + 轻旋转 | 复用现有增强，关闭缩放/平移 | 与同初始化、同预算 CTC 对照 |
| 2 | A2：CTC + 速度变化 | 保留整句、重算 motion | 看总 WER 与长句删除是否同时改善 |
| 3 | B1：辅助 CTC | 先不混入新教师 KD | 看低频词与总 WER；训练头导出前移除 |
| 4 | C：CTC + MWER | 训练集 N-best 风险 | 看真实 Top-1 改善，不看 oracle 作为成果 |
| 5 | 只组合单独有效的改动 | 有限组合 | 多 seed 复核后才进入 Test |

所有训练从 38.627187% anchor 或明确注明的结构兼容初始化独立开始；保留 epoch0。A1 可复用最近 CTC 组的 lr=1e-5、encoder scale=0.5、batch4/累积8作为控制配方。A2/B1/C 需要实现后才能运行，本文没有准备可直接启动它们的命令。前两轮可快速筛查明显退化，不能凭两轮负结果判定方法无效；预先固定最多 10 轮和同一早停策略，避免给某组额外调参预算。

成功标准先定为：固定 Dev 口径低于 38.627187%，同时报告 S/D/I、句长分层、词频分层和每句配对变化。1 个编辑错误约等于 0.012235 个百分点，只有几个错误的变化应看作弱证据。可将降低 0.5 个百分点（约 41 个错误）作为值得扩大验证的工程门槛，但不是统计显著性阈值；仍需配对 bootstrap 与多个 seed。方案冻结后再做一次完整 Test，并验证导出模型/Android 的精度和延迟。

**复核与产物**

重现本次新增统计：

```powershell
E:/python/python.exe -X utf8 output/wer_research_20261015/audit_existing_predictions.py
```

脚本检查通过：1077 条完整 Dev，8173 个词，3157 个编辑错误，重新汇总 WER=38.627187079407804%；词频分桶的参考词数及 S/D 数与全量结果一致。本次未改动训练实现、权重或原预测，只新增本报告、诊断脚本和 JSON。
