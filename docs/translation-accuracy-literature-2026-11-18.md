# 从识别与模型结构提高中文翻译准确性：文献与项目路线

调研日期：2026-11-18。本文核对论文原文、作者代码/权重页面和本地实验产物，提出后续实验路线。本文没有产生新的模型准确率结果。

## 结论

优先验证两条路线：改善输入和识别信息质量；让中文生成器直接利用骨架编码特征，并保留识别监督。数据侧同步处理真实识别噪声与句式多样性。现有证据不支持把单纯增加训练轮数、原样叠加损失或直接换大语言模型作为主要方案。

最适合先建立离线对照的是已有代码基础的 MSKA-SLT，以及有公开 CSL-Daily 权重的 Uni-Sign。先判断同一批样本的语义收益，再决定移动端压缩和迁移。

## 1. 已核对的项目证据

### 同一批 Dev100 的配对结果

来源：[Qwen3-1.7B 离线基线结果](../deliverables/qwen3-1.7b-offline-baseline-20261102/离线基线结果.md)。这是同一批 ID、参考中文和真实识别输入，不混用旧 Test100。

| 原始输出语义正确 / 100 | 当前 T5 Lite 候选 | Qwen3-1.7B，未微调、固定 8-shot |
|---|---:|---:|
| 标准 gloss，含边界项 | 37 | 44 |
| 真实识别 gloss，含边界项 | 8 | 13 |
| 标准 gloss，不计边界项 | 28 | 32 |
| 真实识别 gloss，不计边界项 | 6 | 8 |

经过相同关键事实检查后，真实识别输入下的明确正确输出均为 6/100；含边界项分别为 8/100 和 10/100。拒绝仍计入全部 100 条分母。这些是助手复核的开发结果，不是独立真人标注或新 Test 准确率。

解释：识别结果和生成器对错误输入的适应能力都值得改进。标准 gloss 下也远未可靠；gloss 本身又可能省略非手部语义，因此 37/100 不是理论上限。37→8 的差距包含识别错误与噪声适应的交互，不能全部归因于某一个模块。Qwen 的单轮 8-shot 结果也不能证明所有大模型或领域微调均无用。

### 当前训练与部署需要分开看

- 安卓仍部署 holistic77 模型，部署清单的历史 Dev WER 为 38.7006%。11 月 18 日的 UI 改造未修改权重；这个历史 WER 也不是当前手机摄像头实测成绩。
- hand42 的训练支线：序列 KD 对同预算控制组仅改善约 0.0856 个百分点，配对 bootstrap 区间跨 0；后续局部监督单 seed 最好达到 38.1133%。MWER 与局部头恢复均未超过各自共同初始模型。
- 不把 hand42 的 38.1133% 移植为安卓 holistic77 成绩。WER 是词序列编辑错误率，与句子语义正确率不是同一指标。
- MediaPipe/HRNet 同结构来源对照的正式 manifest 为 interrupted，HRNet 组 not_started，记录为用户要求停止。目前没有完整来源对照结论。
- 生成训练只有 6,595 种不同 gloss/中文配对。此前 8,282 条扩充中，8,228 条属于人称替换，动作和复杂句式扩展有限。
- 生成训练采用识别器的训练内预测，记录 WER 6.54%，而相应 Dev 记录为 37.72%；这是值得验证的分布差距，不是噪声训练已经匹配部署输入的证明。
- 安卓生成清单 `use_recognition_alternatives=false`；候选输入策略已经比较过，当前选择 top1。不能仅打开 top3 开关就声称改进。

相关记录：[序列 KD](csl-daily-sequence-distillation.md)、[关键点来源对照](csl-daily-keypoint-source-comparison.md)、[数据优化结果](../deliverables/android-sentence-data-optimization-20261102/实验结果.md)。MWER、局部头恢复和局部监督的最新状态另核对了各自 `work_dir/CSL/*/comparison.json` 与 `manifest.json`。

## 2. 优先阅读和借鉴的论文

### A. MSKA：从识别特征直接生成中文

[Guan et al., Multi-Stream Keypoint Attention Network for Sign Language Recognition and Translation，2024 论文版本](https://arxiv.org/html/2405.05672v1)，[作者代码与权重](https://github.com/sutwangyan/MSKA)。

论文用多部位骨架建模，SLT 分支把融合头的编码特征经 MLP 接入 mBART，并联合识别损失与翻译交叉熵。它提供了与当前硬 gloss 级联不同的结构依据。作者仓库包含 CSL-Daily 的 SLR 和 SLT 配置及权重链接。

本项目适配建议：先建立 MSKA-SLT 的 Dev 离线对照，查清动作特征直接生成中文是否优于当前级联。移动端候选使用现有轻量骨架编码器、小型投影/时序适配层和中文 T5；保留 CTC 头作为辅助监督。这个轻量版本是工程适配方案，不是论文复现或已有收益。

### B. TwoStream：RGB 与关键点的互补信息

[Chen et al., Two-Stream Network for Sign Language Recognition and Translation，NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/6cd3ac24cdb789beeaa9f7145670fcae-Abstract-Conference.html)。

论文分别编码 RGB 与关键点，通过跨流连接、辅助监督和自蒸馏促进交互，再接翻译网络。骨架能描述位置和运动，但 RGB 可保留一些关键点未表达的手形、遮挡和外观细节。

本项目适配建议：将多模态模型先用作离线参考或教师，单独验证其信息是否比现有 MSKA 识别教师更有价值。教师的识别 logits 蒸馏已经试过；新实验应明确新增的是视觉/翻译表征监督，而非重跑旧 KL 配方。安卓是否增加 RGB 分支，需由收益与真机成本决定。

### C. Uni-Sign：大规模中文手语预训练与直接翻译

[Li et al., Uni-Sign: Toward Unified Sign Language Understanding at Scale，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/260a14acce2a89dad36adc8eefe7c59e-Abstract-Conference.html)，[官方代码](https://github.com/ZechengLi19/Uni-Sign)，[官方权重](https://huggingface.co/ZechengLi19/Uni-Sign/tree/main)。

论文用 CSL-News 的 1,985 小时视频—文本做生成式预训练，将下游任务统一为翻译，并设计关键点/RGB 融合与采样。官方权重页当前列有 `csl_daily_pose_only_slt.pth`（约 1.19 GB）及 RGB-pose 权重；这是权重文件体积，不能据此推算手机内存或速度。

本项目适配建议：优先评估现成的 pose-only CSL-Daily 模型作为强对照；再决定是否需要 RGB-pose。先核对关节顺序、置信度、坐标归一化、采样和句子范围，不能直接把现有 MediaPipe/HRNet 数组塞入预训练模型。作者权重的读取、转换、逐句 Dev 输出和语义复核完成后，才讨论训练或蒸馏；不先从头复现大规模预训练。

### D. Sigma：让骨架表示学习语言语义

[Pu et al., Sigma: Semantically Informative Pre-training for Skeleton-based Sign Language Understanding，arXiv v3，2026-03 修订](https://arxiv.org/html/2509.21223v3)。该版本 HTML 标注 Journal: Pattern Recognition；本次未另核出版社最终版本。

论文结合早期视觉—语言交互、全局与局部层级对齐、匹配和语言建模，骨干采用 mT5-base。其消融讨论了只训练解码器、只训练编码器与联合训练的差异，支持审视视觉语义表征，而不只加强语言流畅性。

本项目适配建议：先做简化的骨架特征—中文句向量对齐，并以联合 CTC/中文生成组为控制；全局对齐通过后，再单独验证短时片段与词组对齐。投影头可限于训练阶段；只有真正改变推理图的模块才算入端侧额外成本。GT 中文仅作为训练监督，推理不提供参考答案。

### E. SignBT：扩大真实语言结构，而非只换人称

[Zhou et al., Improving Sign Language Translation with Monolingual Data by Sign Back-Translation，CVPR 2021](https://arxiv.org/abs/2105.12397)。

论文从单语文本反译 gloss，并利用 gloss-to-sign bank 在特征层拼接配对手语序列，补充端到端训练。这不同于简单随机替换几个词。

本项目适配建议：中文→gloss→中文回译生成更多日常动作、施受关系、时序和否定结构；只保留词表、事实绑定、语言质量和来源审核通过的 Train 样本。如果只扩充 gloss/中文而不生成手语特征，应明确称为受 SignBT 启发的文本配对扩充，不算原方法复现。

### F. Pseudo Gloss：生成后还要校正手语语序与对齐

[Guo, Li and Cohn, Bridging Sign and Spoken Languages: Pseudo Gloss Generation for Sign Language Translation，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6fca3ed3c54ffeae947ae668a0841ab2-Abstract-Conference.html)。

论文先用 LLM 生成伪 gloss，再通过弱监督学习纠正顺序，并结合 CTC 对齐和分阶段训练。它针对缺少 gloss 标注的场景，不意味着当前有 CSL-Daily gloss 的项目应丢弃已有标签。

本项目适配建议：把伪 gloss 和回译用于 Train 语言结构扩展，真实 gloss 作为校准；生成数据需抽查动作—人物—对象关系，不把 LLM 生成结果直接视为人工真值。标准输入和真实识别输入分别评估，检验数据扩充的收益来源。

### G. SignDPO：后续候选，先审核资源与数据协议

[Pu et al., SignDPO: Multi-level Direct Preference Optimisation for Skeleton-based Gloss-free Sign Language Translation，2026 预印本](https://arxiv.org/html/2604.18034v1)。

论文在空间、时间和语言层构造偏好信号，用骨架特征和 mT5-base 生成中文。它采用预训练骨干和冻结参考模型，报告使用 4 张 A100 80 GB 及 ZeRO-3；当前项目的 8 GB GPU 不是可直接照搬的复现环境。

另需审核评估协议：原文 §3.5.1 明确提到收集 development/testing 输出并用参考答案过滤、评分来训练扰动模型。这存在需要澄清的测试信息使用风险。本项目应仅在 Train 内部构造相应数据，Dev 用于选型，Test 保持封存；不能照抄这一数据流程或把其分数当作本项目可达保证。

可借鉴的是：在已有可靠联合模型后，用人物互换、否定反转、数量和时间错误等难负例验证忠实性训练。先 SFT/联合训练，再讨论偏好优化。

## 3. 推荐实验次序

| 阶段 | 实验 | 保持与比较内容 | 决策依据 |
|---|---|---|---|
| 0 | 固定实际部署基线与评估数据 | 明确 holistic77/hand42、输入通道、权重、解码、保护规则和 ID；保留旧 Dev100作诊断 | 不混用不同模型、不同样本或不同 WER/语义指标 |
| 1 | MSKA-SLT / Uni-Sign pose-only 离线对照 | 相同 Dev ID、参考、句子边界；模型各按其原输入契约处理 | 判断更强视觉—语言模型的实际语义收益；BLEU 不是正确率 |
| 2 | 关键点信息与端侧一致性审计 | 共同关节、左右手、坐标、帧率、缺失率、长插值、身体参照；对现有来源对照先检查完整状态 | 根据输入差异定位收益，不预设 HRNet 必胜；目前来源实验已中断 |
| 3 | 当前 T5 的噪声与语言结构改造 | 控制组、匹配噪声组、句式扩充组先分别比较 | 确认真实识别输入收益，而非只改善干净输入 |
| 4 | 轻量骨架编码器＋中文生成器联合模型 | CTC＋中文 CE 为基础；先冻结编码器训练接口，再与小学习率联合微调比较 | 检查是否缓解硬 gloss 信息压缩；与相同数据/预算的级联对照 |
| 5 | 简化语义对齐或更强教师蒸馏 | 每次只增加一项机制，最有希望配方至少做两次确认运行 | 同时验证语义正确、关键事实、计算开销与稳定性 |
| 6 | 端侧导出、量化和真实摄像头验证 | 重新核对 Lite 算子、77/42点输入契约、权重与词表；旧 APK保留 | 论文指标与电脑时延不能替代手机结果 |

匹配噪声的工程方案：先用 Train 内部划分的小探针比较训练内预测与未参与相应识别器训练的预测；有价值再做 3 折等折外缓存。按去重句子配对分组，避免相同语言配对跨折造成过度乐观。不能用 Dev/Test 参考答案产生训练噪声、训练负例或更新识别器。新增识别缓存还要绑定 checkpoint 和解码配置。

对于候选信息：已有 top1/top3 策略比较不支持直接开关升级。若重新利用 N-best，应先用匹配噪声训练其输入表示，并验证候选概率校准和中文事实保真；序列相对分数不是正确概率。关键事实缺失时，需要额外视觉证据或重新表达机制，不能假定语言模型能唯一恢复答案。

## 4. 建议的轻量联合结构

```mermaid
flowchart LR
    A[手部/身体/脸部关键点] --> B[轻量共享骨架编码器]
    B --> C[CTC 识别头]
    B --> D[小型映射或时序适配层]
    D --> E[中文生成器]
    C -.可选候选辅助输入.-> E
```

第一版只验证 `L = L_CTC + lambda * L_中文`。两项按各自有效 token 正确归一化，先测梯度量级再固定系数；不把相同数值权重看作相同监督强度。语义对齐、偏好损失和新的部位交互随后独立消融。

这是基于 MSKA 等文献提出的适配结构，当前项目尚未训练或部署该版本。骨架编码器的输出特征、时序长度、中文模型输入维度和缓存式解码接口都要实际核对，不能承诺接上线就会提高准确率。

## 5. 验证标准

- 固定 Dev100 已反复使用，继续保留其诊断价值；另预先固定未查看的开发子集作匿名配对复核，不把它称为新的独立 Test。
- 同一批样本同时保存标准 gloss→中文、真实识别 gloss→中文和新联合模型→中文输出，分别统计结果，避免串接不同样本的比例定位原因。
- 识别报告完整 Dev WER、S/D/I、低频词及词类错误；中文报告原始语义正确、明确正确、部分正确、关键事实错误与输出覆盖率。
- 拒绝和运行失败均计入整体分母。数字、否定、人物/施受关系、时间和主要动作分别核查；BLEU、ROUGE、向量相似度不能替代语义正确率。
- 最有希望的方案做配对句级不确定性分析和确认 seed；有人工作标注时说明标注者与一致性，避免单一助手结论被当作金标准。
- Test 只在权重、输入、解码和保护规则冻结后做最终评估；先获得离线语义收益，再测手机延迟、内存、发热和连续分句。

本次建议不承诺 WER<35%、8/100翻倍或其他固定收益。当前最值得推进的是“强联合模型对照→识别/输入信息审计→匹配噪声与句式扩展→轻量联合学生”，避免重复已有无稳定收益的微调配方。
