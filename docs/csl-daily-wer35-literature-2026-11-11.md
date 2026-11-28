# 现有数据与教师条件下，将学生 Dev WER 降到 35% 以下

调研日期：2026-11-11。任务是 CSL-Daily 连续手语 gloss 识别，另受安卓推理成本约束。本文核对本地产物、训练损失代码及原始论文；没有启动训练或产生新 WER。下述方法是研究建议，不能承诺达到目标。

## 判断与目标差距

**保留现有 CSL-Daily 和 MSKA 教师是合理起点；优先改变知识传递方式，再做局部表征训练。继续原样调蒸馏权重或增加轮数，目前缺少收益证据。** 如果“现有模式”限定为原蒸馏损失、筛选规则和输入均不改，无法给出可靠的达标方案。

已核对的 hand42 时间增强实验最好 Dev WER 为 **38.455891%**：1077 句、8173 个参考词，S=1894、D=1024、I=225，共3143个编辑错误。严格 WER<35% 要求错误数至多2860，即至少净减少 **283个错误 / 3.455891个百分点 / 约9.00%的现有错误**。2860/8173=34.993271%。先前时间增强相对原anchor只少14个错误，远不足以支撑达标承诺。

这些是 hand42/FP32/batch8 的保留实验成绩。当前安卓部署 holistic77/raw77 的实际Lite全Dev仍须另测，不能把 hand42 或历史手部overlay成绩移植到它上面。训练准确率目标、实际Lite精度、手机时延必须分别验证。

## 现有证据告诉我们什么

| 已完成项目 | 结果 / 含义 |
|---|---|
| MSKA fused 教师缓存 | 完整Dev beam5/topk50 WER=28.068029%，greedy=28.655329%；HRNet wholebody输入；有质量门，但解码及输入不同于学生 |
| CTC继续训练、窗口KD、词区间KD | 已完成同初始化对照，均未超过旧anchor38.627187%；不能当作未试的新方向 |
| 时间增强 | 最好38.455891%，单次小幅收益；可保留作控制配方，不指望单靠它补足3.46个百分点 |
| 三分支辅助CTC | 最好仍为epoch0；简单再加一个CTC头没有已证实收益 |
| 选择性KD+旧学生保留 | 训练后最好39.190016%；该轮新教师接受覆盖仅2.9225% GT词，旧学生保留覆盖92.5905% |
| 原anchor低频词 | Train出现11–50次的词在Dev有1620个参考位置，替换+删除989个（61.05%）；这是不含插入的错误率，且不是因果证明 |

选择性KD的覆盖率不等于梯度贡献比例；其旧学生在训练集上很强，不代表对新组合泛化好。旧学生正确即优先保留的规则，可能限制教师泛化信息进入，这是假设，需要消融验证。

完整教师缓存虽然含所有split，**训练只允许使用Train ID的教师输出和Train GT**。Dev用于统一选模，Test冻结。

## 第一优先：整句 N-best CTC 序列蒸馏

### 文献依据及容易混淆的地方

CTC帧峰值具有稀疏性和位置不一致性。Kurata与Audhkhasi研究了显式引导峰值对齐；Ding等比较动态帧对齐和片段N-best模仿。这支持我们重新审查帧级蒸馏，但不能据此认定本项目失败完全由峰值错位造成。[峰值对齐，Interspeech 2019](https://www.isca-archive.org/interspeech_2019/kurata19_interspeech.html)、[Ding等，原文](https://www.isca-archive.org/interspeech_2019/ding19b_interspeech.pdf)

**“时间长度一致”不等于“识别峰值一致”。** 本地质量门的`exact_time_alignment=true`验证输出长度契约，不是逐gloss峰值位置相同。`SequenceKDLoss`虽然名字包含Sequence，代码仍按对齐后的逐帧分布做KL；`ctc_gloss`是GT强制对齐后汇聚非blank词区间做KL，均不是整句候选分布交叉熵。

还应区分两类论文方法：Huang等2018的目标利用GT和教师CTC前向后向得到状态占用后验，仍以帧监督形式实现；它不等于下面的整句N-best概率蒸馏。Ding等2019明确讨论Sequence-CE，并在自己的语音任务上发现片段N-best方法更好；其结果不是CSL-Daily收益保证。[Huang等，原文第2.3节](https://www.isca-archive.org/interspeech_2018/huang18d_interspeech.pdf)

### 项目可验证的版本

保留现有教师、学生输入和推理图，首先测试：

\[
L=L_{GT\text{-}CTC}+\lambda_{seq}\left[-\sum_{h\in H(x)}q_T(h\mid x)\log P^{CTC}_S(h\mid \widetilde{x})\right].
\]

- 仅从Train教师缓存生成去重N-best，首个候选数K=8；候选集另含GT并重新评分。这是本项目拟定的工程版本，不宣称逐项复现某篇论文。
- 教师权重由完整候选的CTC序列log-probability在候选集内归一化得到；它是有限候选近似，不是完整输出空间分布。先固定不使用推理blank bias、LM或词奖励生成训练概率，避免把解码奖励当作概率。
- 每个候选的学生概率通过**当前logits的CTC前向算法**计算并反传，求和合法blank/重复路径。不能对缓存beam分数反传，也不能仅用Viterbi一条路径代替CTC序列概率。
- 保留GT CTC；教师给出的错误序列不能无条件覆盖真值。首轮记录教师候选GT概率、候选风险和质量权重，不使用“旧学生训练内已对即优先自保”门槛。若要加旧学生保留项，单独作为消融而非默认混入。
- 对学生使用已验证的轻度速度增强，先保留完整动作内容、重算bone/motion。教师可用干净视图给序列标签，学生用增强视图；同一gloss序列无需帧帧对应。严重遮挡、裁剪或会改变词义的增强不属于这个假设。
- 检查增强后每个候选的CTC可行性（含重复词），过滤不可能候选并重归一化，记录损失覆盖，禁止靠`zero_infinity`静默吞掉全部候选。
- 首轮用相同GT词数归一化各项，记录GT与KD的梯度范数；建议先在Train探针确定一个系数，再冻结正式配方，不把`0.1`当作跨损失通用强度。

额外成本集中在离线候选生成和训练期多个CTC概率计算，**不增加部署学生主路径算子**。实际训练时间和显存仍要测量。若整句候选过度集中或效果弱，再评估片段级N-best；不应第一步就叠加两种机制。

## 第二优先：让编码器学会低频词和局部动作

SMKD（ICCV2021）针对短时视觉与长期上下文的失衡，结合分类器共享、gloss分段监督及分阶段训练；它不是“任意增加几个辅助CTC头”。其实验为PHOENIX14/14-T，不能把收益直接套到CSL-Daily。[SMKD原论文](https://openaccess.thecvf.com/content/ICCV2021/papers/Hao_Self-Mutual_Distillation_Learning_for_Continuous_Sign_Language_Recognition_ICCV_2021_paper.pdf)

结合本地低频词和漏词分布，建议独立测试训练期词片段监督：用Train GT及可靠CTC对齐产生词出现区间，对编码器短时特征做词分类或原型对比。重复词按出现位置区分；不确定边界不用于该辅助损失，但整句CTC样本仍保留。训练采样按Train词频平滑加权并设上限，不根据Dev具体错词补标签。

这属于受SMKD启发的适配方案，并非SMKD原式复现。第一版只选择词分类或对比目标中的一个，额外投影头导出前移除。此前三分支辅助CTC失败，不能用同一配方换名称再试。

2025年《A Closer Look at Skeleton-based Continuous Sign Language Recognition》还比较了短期/长期预测在未见句子任务上的表现，提醒我们检查组合泛化；其SignEval任务不是CSL-Daily，其35.6%等数字不能与本项目横比。[原论文](https://openaccess.thecvf.com/content/ICCV2025W/MSLR/papers/Min_A_Closer_Look_at_Skeleton-based_Continuous_Sign_Language_Recognition_ICCVW_2025_paper.pdf)、[作者代码](https://github.com/VIPL-SLP/MSLR_ICCV2025)

## 第三优先：有候选排序空间后，再测试MWER

已有旧anchor beam50诊断的Top1约38.76%、oracle约24.53%；oracle使用GT选答案，只说明该候选集里有更好的输出，不能当作可达识别成绩，也不能成为推理选择器。

MWER使用Train候选的编辑距离来优化期望错误数。Prabhavalkar等的原论文针对注意力语音识别；迁移到本项目CTC仍需验证。做法应保留GT CTC，候选风险不反传，候选概率由当前学生CTC重算并反传。先检查K=8候选有无不同风险、训练新增信号是否足够，再决定是否正式训练。[MWER原始研究](https://research.google/pubs/minimum-word-error-rate-training-for-attention-based-sequence-to-sequence-models/)

由于还没有序列KD证据，不建议现在将MWER、词片段损失和KD一次全加。顺序比较才能知道有效来源，也能控制研究预算。

## 什么时候需要改输入或学生结构

CoSign说明部位专门建模与互补正则化有价值；MSKA在其CSL-Daily设置下报告Dev/Test WER=28.2/27.8，说明骨架方案具有低于35%的研究先例，但不证明MediaPipe轻量学生能靠原损失直接达到。[CoSign](https://openaccess.thecvf.com/content/ICCV2023/html/Jiao_CoSign_Exploring_Co-occurrence_Signals_in_Skeleton-based_Continuous_Sign_Language_Recognition_ICCV_2023_paper.html)、[MSKA原文Table1](https://arxiv.org/html/2405.05672v1)

若前两类不同机制均没有稳定收益，应优先诊断：

1. **教师可见信息与学生输入的差距**：教师HRNet wholebody，学生MediaPipe hand42或holistic77。对同视频审核漏检、左右交换、长间隔插值和手相对身体的位置；教师有而学生检测丢失的信息，输出蒸馏不保证能恢复。
2. **固定权重的padding敏感性**：同样本单独输入与不同长度伙伴成批输入的有效区间logits差异。CTC传有效长度不会自动屏蔽前端卷积/BN的padding影响。先量化，再决定长度分桶/逐层mask；不能把冻结BN旧实验当成已经验证padding修复。
3. **区分输入和结构原因**：预算允许时做同结构、同训练预算的HRNet手点与MediaPipe手点离线对照，按共同关节和一致坐标通道设计输入；HRNet第三通道confidence不能当MediaPipe的z。这个实验用于定位信息损失，不意味着安卓要部署HRNet。
4. **轻量部位交互**：只有当输入中确有可用body/face信息时，再验证紧凑交互/正则化。项目已试过加入body/face而未超过anchor，单纯再加点不是新证据。

Sigma的语义预训练是更长期方向。本文查阅的v1标注Under review，包含不同预训练/模型设置；其Dev26.12%不能用于保证本项目收益。首阶段不将整套预训练迁移列为必要条件。[Sigma v1](https://arxiv.org/html/2509.21223v1)

检索还发现CSLR-XL作者预告页，但页面标注WACV2027、Paper/Code coming soon，因此截至本次调研只作为线索，不作为可复现的达标配方或证据。[作者页面](https://cogvis-cvssp.github.io/papers/cslrxl/)

## 建议下一轮的有限对照

| 顺序 | 方案 | 固定内容 / 决策 |
|---|---|---|
| 0 | 审核基线、padding/输入及教师目标 | 统一1077句Dev与部署输入，冻结ID、源码/模型/缓存哈希，不重训教师 |
| 1 | R0：GT CTC+现有时间增强；R1：同配方+整句序列KD | 同初始化、优化器预算和早停；先Train探针检查概率/梯度，再跑全量18401条Train |
| 2 | 在有收益配方上增加一种词片段监督 | 不同时改变推理结构；若R1无收益，局部监督也可作为独立R0对照 |
| 3 | 仅在候选风险探针支持时增加MWER | 未训练N-best不能借Dev oracle构造监督；冻结单个正式系数 |
| 4 | 有稳定精度收益后，比较512时序头/0.75宽度与量化 | 沿用既有压缩计划，但不能把未训练小结构当作提速成果 |

同结构首批R0/R1可预设最多10轮、相同patience3/start3；先保留各自epoch0，报告包含初始化及训练后最佳两个值。新结构/新头的训练预算需另定，不能用两轮结果判死刑。至少两个确认seed只用于最有希望的一套配方，报告每个seed，不能挑幸运seed。

首轮若仅降低几个错误，不急于叠方法；降低≥0.5个百分点可作为扩大实验的工程筛选线，**不是显著性证明**。达标以完整Dev≤2860错误为准；做配对句级bootstrap和跨seed核查，方案冻结后才做一次独立Test，保留逐句输出。长期多次使用同一Dev有选模偏差，即使跨过35%仍须独立评估。

## 与降时延的兼容性

前三类建议主要改训练目标，可保持当前学生的部署图和beam预算，因而不会直接增加主路径推理算子；它们也不自动降低已有耗时。提高精度后，再把获得的教师监督迁移到512维头或较窄编码器，比较准确率和实际Lite/手机时延。建议先争取浮点WER≤34.5%留余量，量化损失≤0.3个百分点；这些是工程门槛而非论文承诺。

如果为更低延迟提前压缩，应保留未压缩同配方控制，分别判断损失目标是否有效、压缩是否损伤精度。部署仍优先单学生，教师、词片段投影头和训练风险搜索留在离线训练端。

本次结论：**最值得先实现的是Train-only、GT保底的N-best CTC序列蒸馏；其次是局部词片段监督。目标有研究依据，但现有实验尚不足以断言一定达到35%。**

本地核查记录：`output/wer35-literature-20261111/project-evidence.json`。原实验和既有计划均保留。
