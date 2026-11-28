# CSL-Daily 端侧学生：WER <35% → 30% Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 先交付 Dev WER <35% 的端侧学生，再向 ≤30% 推进，同时满足可修订中间结果、停手后约 1 秒定稿、受控模型体积与持续实时运行。

**Architecture:** 优先保持 hand42 三流输入和单学生推理，用增强、训练期辅助监督改善泛化，再用收窄通道、低维时序头及量化控制部署成本。手机采用采集/关键点/识别解耦和容量为一的待处理队列，中间结果允许修订；自然中文翻译使用独立的小型 gloss-to-text 模块并计入同一个延迟预算。

**Tech Stack:** Python/PyTorch、CTC、ST-GCN、Kotlin/CameraX/MediaPipe、现有 PyTorch Lite 1.13.1 导出链；ExecuTorch/XNNPACK 仅作为隔离的运行时候选。所有新实验独立目录、来源哈希、FP32 完整 Dev 选模。

状态：2026-10-15 已执行 Task 1（统一基线和成本账本），其余任务未启动。本计划尚未启动新训练或修改生产推理代码。用户已明确选择“边做手语边显示可修订结果，停手后约 1 秒定稿”。下列性能与大小门槛是本项目拟定的工程预算，不是行业平均值，也不是已达到的指标。30% 是研究目标，不能保证按固定轮数实现。

## 1. 当前基线与关键约束

| 项目 | 已核查事实 | 含义 |
|---|---|---|
| 最优 hand42 | 完整 Dev WER 38.627187%；15,231,674 参数；FP32 参数存储约 58.10 MiB | 用作训练 anchor 和误差比较基线 |
| Android holistic77 | 当前结构 19,684,769 参数；现有 PTL 79,094,184 bytes =约 75.43 MiB | 当前手机资产不是上述 hand42 模型 |
| Android 部署指标 | manifest 声明 Dev WER 38.700600%、blank_bias=-0.16；手部overlay/batch4源模型控制精确复现；raw77/batch8源模型为38.982014% | 已核实输入协议影响；实际PTL/Android完整Dev仍待测，不能直接沿用manifest成绩 |
| 辅助检测资产 | hand/pose/face 三份 .task 合计 17,355,447 bytes，约 16.55 MiB | 不能只报识别器大小而忽略前端 |
| 历史固定特征手机测试 | 10 条，延迟 P50=697 ms、P95=1106.45 ms | 只是旧版本小样本，不能代表完整 Test 或新 APK |
| 历史摄像头 canary | `p0-task4-camera-capacity-one-smoke/gpu-12fps.jsonl`：仅 12 个配对计时样本，frame age P95=360.3 ms、load factor均值=1.174，未通过 initial G5 | 降 WER 和实时前端都要推进，已有队列不代表性能通过 |
| 当前文本输出 | `LightweightTranslator.translate()` 将 CTC token ID 交给 vocabulary.render | 是 gloss 识别，尚不是完整自然中文翻译 |
| 当前时序显示 | 首次 32 帧、之后间隔 16 帧；默认 maximumFrames=160 限定中间触发范围；endpoint静止阈值700 ms | 长句可能停止中间刷新；不能把变量名误解为已经安全截断/缓存 |
| 当前设备 | 本次 ADB 未发现连接设备 | 可以准备实现和离线实验，手机验收待参考机连接；不据此阻塞计划制定 |

参数量由当前代码在 CPU 实例化后统计，不含 optimizer/checkpoint 附带内容；PTL 大小来自实际磁盘文件。所有性能记录均标记历史来源，不能作为本计划的通过证据。

调查依据与负结果：`docs/csl-daily-wer-research-2026-10-15.md`。固定 BN、普通词序/窗口/选择性 KD、扩大 beam、小 n-gram LM 均未超过 38.6272%，本计划不重复相同配方。

## 2. 验收目标：精度、大小、速度必须同时成立

MiB 均为 2^20 bytes。参数量只算部署学生；临时辅助头、离线教师不计入部署，但训练成本单独记录。

| 指标 | 阶段 A：首个可交付版本 | 阶段 B：接近 30% 的版本 |
|---|---|---|
| 桌面 FP32 完整 Dev WER | **<35%**；训练争取 ≤34.5% 留部署余量 | **≤30%**；训练争取 ≤29.5% |
| 导出/压缩学生在相同规范特征上的 Dev WER | **仍 <35%**；相对对应 FP32 候选损失≤0.3个百分点 | **仍 ≤30%**；损失≤0.3个百分点 |
| 学生参数量上限 | **≤15.3M**，不超过当前 hand42 规模 | **≤10M**，优先 7.73M 候选 |
| 单份学生部署文件上限 | **≤60 MiB**；争取≤30 MiB | **≤25 MiB**；争取≤15 MiB |
| 全部随包模型资产 | ≤85 MiB；另报 APK、native库和首次复制后的安装占用 | ≤50 MiB；自然中文模块也在预算内 |
| 模型forward＋CTC解码，暖态batch1、T=96 | P95≤250 ms | P95≤180 ms |
| 模型forward＋CTC解码，T=160 | P95≤350 ms | P95≤250 ms |
| 32帧模型推理＋解码 | P95≤120 ms | P95≤100 ms |
| 首次非空中间结果 | 从标注的动作开始计时，P95≤1.8 s | P95≤1.5 s |
| 活跃签字时中间刷新 | 目标每0.5–0.8 s；最长静默刷新间隔P95≤1.0 s | 目标每0.4–0.6 s；间隔P95≤0.8 s |
| 停手至最终文本显示 | P50≤1.0 s，**P95≤1.2 s**；争取P95≤1.0 s | **P95≤1.0 s** |
| 摄像头到关键点完成frame age | P95≤100 ms，沿用已有P0门槛 | 同左 |
| 并发负载与耐久 | 每个异步边界最多1个待处理项；30分钟无延迟持续增长、崩溃或未核销帧 | 同左；热稳态也满足延迟目标 |
| Android全视频Dev WER | 比同一候选规范特征Dev高≤2个百分点 | 同左 |
| 连续流最终gloss WER | 比匹配的whole-clip结果高≤1个百分点 | 同左 |

“Dev<35%”首先指可复核的 CSL-Daily 完整句识别指标，不等于实时手机链路自动<35%。阶段A手机whole-clip最高容许接近37%，连续流再单列，不隐藏这两项额外误差。最终宣传/论文必须同时列出各层结果。

速度测试要求：锁定参考手机型号、SoC、Android版本、APK/模型哈希、线程数、前端CPU/GPU配置和采样率；模型孤立测量与摄像头并发测量都报告。T=32/96/160只是固定长度微基准，还须覆盖真实完整Dev的长句及T=256/400压力样本。不能丢掉长句再宣布P95合格。

先以现有参考设备为优化对象，恢复连接后记录型号而不预设它是旗舰机。第一阶段不承诺所有低端手机都达标；支持范围由实测设备名单界定。

## 3. 技术路线与取舍

**第一选择是增加训练信息，不扩大部署网络。** 速度增强、轻旋转、分支辅助CTC和MWER都可在推理时不增加主模型参数。教师只在训练或离线缓存使用；不部署多学生集成、beam50、大型LM或mBART来换WER。

**骨架输入默认先走hand42，但不直接替换现有77点资产。** 为hand42建立新的输入/骨向量/词表/解码manifest，验证PC与Android同特征一致性，再比较全视频输入。hand42不意味着可立即关闭pose：身体姿态可能仍用于左右手身份或ROI定位，需以精度和端侧时间的配对实验决定。face不进入hand42识别器时再评估移除face前端。

**精度与压缩交替验证。** 每个有希望的FP32候选尽早导出并做短基准，不等训练全部完成。保持“最佳精度研究模型”和“所有端侧门槛合格的发布模型”两条记录，慢模型只能作为离线教师，不替换发布模型。

**不把实时误解为严格因果识别。** 当前ST-GCN带双侧时间卷积，前缀多次推理允许修订，适合已选体验。直接缓存旧特征会受到新增右上下文影响；只有验证了感受野、重算边界和等价性，才允许复用计算。相关在线识别研究也需要专门处理流式协议。[在线SLR研究](https://arxiv.org/abs/2401.05336)

## 4. 实验矩阵与预算

所有组固定数据split、初始anchor、原hand42解码协议；每次只改一个主要因素。初筛seed42，进入候选后补seed43/44。GT与采样统计只取train，Dev用于选参，Test不用于模型选择。

| ID | 独立实验 | 初始设置 | 预算/进入条件 |
|---|---|---|---|
| E0 | 复现anchor与CTC控制 | 完整FP32 Dev；复用旧控制仅当输入/实现协议可比 | 哈希不匹配或行为变化时重建控制 |
| E1 | CTC＋轻旋转 | p=0.5、±5°；缩放=1、平移=0 | 最多10轮；与E0同训练配方 |
| E2 | CTC＋整句速度增强 | 长度倍率U[0.8,1.2]，不裁掉动作；重算bone/motion | 最多10轮，独立初始化 |
| E3 | CTC＋分支辅助CTC | 辅助权重0.1；新头先在冻结主模型特征上预热 | 最多10轮；主输出epoch0复现 |
| E4 | 最多两个有效方法组合 | 只组合E1–E3中有独立证据的变化 | 最多10轮；无单项收益则跳过 |
| E5 | CTC＋MWER | N-best=8，GT CTC保留；先检查梯度再固定一个λ | E1–E4仍未<35%时进行；最多10轮 |
| V | 最佳候选多seed确认 | seed43/44；相同预算，不挑seed作为唯一结果 | 仅一套方案进入此步骤 |
| C1 | 1024→512时序/CTC头 | 先冻结encoder训练新头，再低LR联合 | 先做形状/有限梯度/导出探针，再最多15轮 |
| C2 | 0.75宽度＋512头 | 用最佳离线模型做训练教师，GT CTC保留 | 阶段B优先；结构变更需最多40轮、patience5，不用2轮否定新模型 |
| Q | FP32→PTQ；必要时QAT | 仅train校准，分长度和缺失质量采样 | 每个入围结构只做1个PTQ配方和必要的1个QAT修复 |

E1/E2继承控制lr1e-5、encoder比例0.5、batch4/累积8、FP16训练、FP32 Dev选模。训练期间BN维持已记录策略，不把冻结BN再次作为默认改进。E3新辅助头预热时主模型保持eval/no-grad，联合阶段再恢复训练；先报告主/辅梯度比，避免随机头破坏anchor。

E5只在训练样本生成候选，使用当前logits计算可微CTC序列概率；禁止拿Dev oracle或缓存的detach prefix分数构造训练梯度。可检查λ=0.01和0.05的单步量级，但正式训练前固定一个值；额外完整训练计入预算。

阶段A首批最多E1–E5五个训练配方，最多两个确认seed；控制如需重建单列。初筛明显退化可按预设早停终止，但不能每轮临时改规则。连续三种不同机制都无稳定收益时，停止扩大网格，回到检测质量、对齐和低频词样本审计。文献的收益不能当作本项目必须达到的收益。

阶段B按35%→33%→31%→30%记录检查点，最多再选六个训练配方。优先次序：7.73M学生的压缩恢复、低频词片段监督、真正的序列级KD/更好的训练期语义监督；不要将三者一起加入后无法归因。阶段A方案若不能保住35%，先恢复精度再冲30%。

## 5. 压缩候选：已有代码可构造的明确结构

本次仅实例化统计参数，以下小模型没有已训练权重或WER结果。

| 结构 | 三流每流通道 | 拼接维度→时序维度 | 实测参数量 | FP32参数字节/MiB |
|---|---|---|---:|---:|
| anchor | 64,64,64,64,128,128,128,256,256,256 | 768→1024 | 15,231,674 | 58.10 |
| C1 | 同anchor | 768→512 | 12,237,498 | 46.68 |
| C2 | 48,48,48,48,96,96,96,192,192,192 | 576→512 | 7,729,194 | 29.48 |

C2相对anchor参数少约49.3%；实际延迟下降比例未知，不能用参数比例代替手机实测。C2理论FP16纯参数约14.74MiB、INT8约7.37MiB；文件还含图、量化参数和可能的FP32算子，最终以导出文件为准。

优先压缩时序投影/CTC头：anchor这两部分约5.99M参数。新512维头不能完整加载旧1024维权重；日志应明确哪些层复制、哪些层重新初始化，先冻结encoder训练新头，不能声称epoch0与旧模型完全相等。宽度变化同理，若做通道选择必须保存可复核的索引并一致处理残差、BN和投影。

量化先离线做PTQ，校准样本从train固定抽取512条，覆盖长度四分位及低质量骨架。敏感层可留浮点；若WER损失>0.3个百分点或手机延迟变慢，进入一次QAT或回退。float16存储不保证CPU加速，非结构化置零也不自动加速，均只按实测选。

现有导出器锁定PyTorch Lite1.13.1；先复用已验证链。若量化算子、动态长度或性能无法满足预算，再建立独立ExecuTorch/XNNPACK canary，同时保留老运行时对照，不把一次运行时迁移与结构改造、训练改造混在一起。[官方XNNPACK说明](https://docs.pytorch.org/executorch/stable/backends/xnnpack/xnnpack-arch-internals.html)

## 6. 可执行工作包

### Task 1：建立统一的精度/成本账本

**Files:** 新建 `scripts/evaluation/profile_cslt_edge_candidate.py`、`tests/evaluation/test_cslt_edge_candidate.py`；复用 `scripts/evaluation/android_run_contract.py`、`scripts/evaluation/summarize_camera_live_ab.py`；结果写新目录 `output/edge_wer_roadmap/<run_id>/`。

- [x] 将模型哈希、源码哈希、输入layout、参数量、导出字节、分长度延迟、设备/线程/热状态、Dev WER/S/D/I写到同一JSON；缺少实测字段记null，不能记0。当前device整体为null，APK/native库/安装占用另记null。
- [x] 编写门槛判定的边界测试：阶段A WER=35.0必须失败，34.999且其他字段齐全才可通过；缺少device latency一律为“未完成”，不能通过。精确小数阈值与整数编辑数/8173的实际语料边界分开测试。
- [x] 校验训练控制和导出源控制：hand42=38.627187%；旧holistic77历史overlay/batch4=38.700600%，raw77/batch8=38.982014%。差异通过输入协议对照定位，blank_bias保持不变；PTL及Android运行时完整Dev仍为null。
- [x] 运行要求的三组测试及采集脚本、现有评估器、逐句误差分析测试，共163通过，零失败。

执行记录：`docs/csl-daily-baseline-cost-ledger.md`；最终账本 `output/edge_wer_roadmap/20261015_baselines_v2/ledger.json`。本项完成不等于模型验收通过：三个控制的A/B均为incomplete；未连接设备，且已有WER/holistic77成本超标。raw77相对历史manifest仍保留mismatch标记，不覆盖原值。

判定接口固定为 `assess_candidate(record, stage) -> {status, failed_gates, missing_fields}`，status只能是`pass/fail/incomplete`。例如无设备的候选有离线结果后仍应是incomplete，而不是fail或pass。

### Task 2：补齐时间增强和训练期辅助监督

**Files:** 修改 `src/common/transforms/cslt_augment.py`、`src/common/datasets/cslt_dataset.py`、`src/student_model/train_cslt.py`、`src/student_model/architecture/auxiliary_ctc.py`（外置训练头）、`src/student_model/architecture/logit_loss.py`；测试 `tests/test_cslt_augmentation.py`、`tests/test_train_cslt.py`；新建 `tests/test_cslt_auxiliary_ctc.py`。

- [x] 时间增强输入输出契约使用`joints [C,T,V]`、新的`input_length`、同步bone/motion；数据变换发生在padding前。
- [x] 测试恒等倍率完全保持joint，重采样后motion第一帧为零、后续为joint差分；GT gloss不变，连续重复词仍满足CTC可行长度；Dev/Test不开随机增强。
- [x] 对无法同步教师时间轴的增强+逐帧缓存组合显式拒绝；首批E2只用GT CTC。
- [x] 为branch_features添加训练专用辅助头，主forward输出契约不变；测试移除辅助头后的主logits一致、辅助梯度有限且能到达对应encoder。
- [x] 运行 `E:/python/python.exe -m pytest tests/test_cslt_augmentation.py tests/test_cslt_auxiliary_ctc.py tests/test_train_cslt.py tests/test_logit_loss.py -q`，再做真实CUDA单步，记录峰值显存和有限梯度。
- [ ] 生成E1/E2/E3独立manifest并按实验矩阵串行运行；保留完整epoch0和每轮逐句Dev预测。

实现与验证记录：`docs/csl-daily-task2-training.md`。相关回归196项通过；CUDA完整Dev及四组长序列反向传播通过，部署学生参数不变。串行实验包含新增同预算E0控制；训练结果尚未完成，最后一项保持待验收。

### Task 3：早期导出hand42与压缩探针

**Files:** 修改 `scripts/deploy/export_for_android.py`、`scripts/deploy/csl_daily_contract.py`、`src/student_model/train_cslt.py`；新增候选配置字段`encoder_width`、`adapter_channels`；测试 `tests/deploy/test_export_csl_daily_android.py`、`tests/deploy/test_csl_daily_contract.py`、`tests/test_train_cslt.py`。

- [ ] 将当前固定77点contract扩展为明确的hand42候选contract，保留旧77点manifest及资产。导出文件使用新名称，不覆盖发布文件。
- [ ] 传入实际`3*encoder_output_channels`给adapter；checkpoint存完整channel_cfg/adapter_channels，禁止仅靠文件名推断结构。
- [ ] 先导出未压缩候选，验证T=32/96/160/256/400及真实样本的PC/手机logits与token一致性；数值误差和token变化单独报告。
- [ ] 分别做C1、C2形状与导出冒烟，再按阶段预算训练；训练专用辅助头不打包。
- [ ] 运行 `E:/python/python.exe -m pytest tests/deploy/test_export_csl_daily_android.py tests/deploy/test_csl_daily_contract.py tests/test_train_cslt.py -q`。真正PTL导出仍使用项目的1.13.1导出环境，不能拿训练环境PyTorch版本直接替代。
- [ ] PTQ先验train校准、完整Dev；只有量化已带来体积/设备延迟收益才进入QAT修复。

### Task 4：使真实摄像头满足可修订结果与约1秒定稿

**Files:** `android/app/src/main/java/com/example/srt_app/ml/HolisticSequenceBuffer.kt`、`InferenceRequestScheduler.kt`、`GestureEndpointDetector.kt`、`StableTranslationPrefix.kt`、`TranslationPresentationPolicy.kt`、`LightweightTranslator.kt`、`MainActivity.kt`及相应JUnit测试；沿用P0工作中的CameraX计时与帧生命周期设施。

- [ ] 为32/48/…/160/176/192/256/400帧序列添加触发测试：跨过160后仍能刷新。不要直接截掉长句或拼接滑窗词序列；先用完整前缀重算建立正确性对照。
- [ ] 最新provisional替换待执行provisional，final优先；当前正在执行的旧推理不可假设能取消，其等待时间必须计入final延迟。长前缀触发使预算不合格时进入受验证的缓存/有限右上下文设计，而不是隐瞒积压。
- [ ] 区分“候选”“暂稳”“最终”；用户允许修订，错误暂稳前缀必须可修正，不能永久钉住最早两个相同预测。用输入`A B → A B → A C → final A C`验证最终显示为A C。
- [ ] endpoint只在标注连续流上做500/600/700ms三点比较；减少等待不能破坏手语中的合法停顿。沿用P0漏切≤2%、误切≤2%、早切≤1%等边界指标。
- [ ] 计时从人工标注的最后一个有效手语动作帧开始，到最终自然中文UI显示结束；endpoint判定时间、排队、识别、文本生成、UI都在内。禁止只报“endpoint触发后”延迟。
- [ ] 参考延迟分配为：endpoint与尾部等待500–650ms、最后识别/解码250–350ms、文本生成≤100ms、UI≤50ms；这些预算有重叠/并发，直接测端到端P95，不能相加各阶段P95冒充端到端分位数。
- [ ] 运行 `android/gradlew.bat -p android :app:testThreeTasksDebugUnitTest :app:assembleThreeTasksDebug`；canary改动另跑对应holisticCanary任务。测试通过后，在实际机上跑至少200条有边界标注的连续句及30分钟耐久，包含长句、停顿、无手、换人和快速交叉手。

前端10/12/15 FPS、CPU/GPU只做有限配对比较；选择最小满足精度与freshness的配置。30 FPS插值不是30 FPS真实观测。负载均值≤1、P95≤1.2、frame ageP95≤100ms沿用既有P0；队列容量为一只限制积压，不会自动降低服务时间或恢复丢失动作。

### Task 5：把gloss识别接到真正的自然中文翻译

**Files:** 新建 `src/student_model/architecture/gloss_text_model.py`、`scripts/train/train_gloss_text.py`、`scripts/evaluation/evaluate_gloss_text.py`、`tests/test_gloss_text_model.py`；Android新建 `ml/GlossTextTranslator.kt`，保留原gloss token输出用于独立WER评估。

- [ ] 基线T0为现有gloss渲染；T1为小型encoder-decoder，建议起点2层encoder/2层decoder、d_model=128、4 heads、FFN=512、中文字符词表、共享中文embedding/output，先实算参数确保≤5M。
- [ ] train读取CSL-Daily gloss/中文配对，中文词表与规范化规则只在train建立；Dev选择，Test冻结后评估。神经中文模型的部署资产目标≤8MiB、生成最多64字符，首阶段greedy；到达上限要标记截断且纳入质量统计。
- [ ] 分别报告GT gloss→中文和预测gloss→中文。训练噪声先由train内部保留子集/交叉预测估计，不能把已见训练样本的低错误率当真实错误分布；必要时对train gloss做受控S/D/I扰动。
- [ ] 用固定分词规范的BLEU-4、chrF和人工关键语义错误率比较T0/T1；重点检查否定、人称、数字、时间，不能只用句子是否通顺判断。WER仍在翻译前的gloss上计算。
- [ ] 人工先标注独立Dev评测样本200句；T1相对T0的关键语义错误率不得上升，配对结果无明确改善则不宣称翻译模块有效。30%以上gloss错误可能限制翻译质量，不能通过语言模型补写看似合理的内容掩盖识别问题。
- [ ] 中间gloss变化后去抖再触发中文生成，final立即刷新。中文模块与识别器并发运行时也必须满足约1秒总预算；超预算则缩模型/缓存不变输入，并保留明确标注的gloss输出模式，不将它冒充自然翻译。

已有`architecture/decoder.py`中的mBART可作离线研究参考，不默认装入手机。T1的结构/参数/体积/延迟均须实际验证，目前没有训练效果依据。

### Task 6：联合发布与回退

**Files:** 复用 `scripts/evaluation/run_android_csl_daily_evaluation.py`、`android_oracle_ladder.py`、`android_run_contract.py`；更新 `docs/android-csl-daily-evaluation.md`；候选产物使用独立bundle和run ID。

- [ ] 用Dev完成canonical PC → 同特征Android → 全视频Android → 连续流最终输出逐层配对，不以历史10条或280条Test结果选参。
- [ ] 先验证新hand42布局、point order、bone/motion、decoder、镜像与坐标变换，再判断端侧WER差距。压缩损失>0.3点回退压缩方案；前端差距>2点回查首个偏离层。
- [ ] 方案冻结后跑完整1176条Test与真实摄像头耐久；未完成、失败、空输出均明确计入报告。不得只评成功样本。
- [ ] 输出FP32/压缩模型Dev/Test、手机全链路WER、自然中文质量、参数/字节/全部模型资产、P50/P95、内存峰值、热状态与能耗观测；Test成绩不作为下一轮选择本版参数的反馈。
- [ ] 保留上一发布bundle；新模型仅在精度、速度、体积、前端质量、翻译质量所有相应门槛通过后替换。没有连接设备时状态为“离线候选”，不是“端侧实时已完成”。

## 7. 停止条件、资源与执行顺序

顺序为T1账本/诊断 → T2增强与辅助监督 → T3早期导出与压缩 → T4实时闭环 → T5中文 → T6联合验收；每个有希望候选都尽早走T3/T4小规模检查。这里的T编号指Task，翻译基线T0/T1另按其上下文解释。

第一阶段不假设“增强一定下降3.6点”；达到35%所需的是至少约297个Dev编辑错误的净减少。第二阶段到30%需要相对当前净减少至少706个错误。若某阶段预算耗尽仍未达到，交付真实最佳与失败分析，不能把目标改写成已完成。

训练时一张GPU串行跑，沿用已验证batch/累积和必要的activation offload；不因为OOM静默改变batch、跳样本或修改BN策略。先用一轮实测报告耗时，再估算剩余预算，不预先承诺几天必达35%或30%。

工作区目前有大量未提交修改。实施时先记录来源哈希、保存新文件和新实验目录；提交只能包含该任务审查过的文件，不批量提交或回滚其他改动。本次计划不创建分支、不提交、不启动训练。

## Self-Review

- [x] 已确认用户选择的实时体验，明确候选可修订和约1秒的计时起点。
- [x] 区分hand42训练anchor、当前77点手机模型及其不同解码协议。
- [x] 为35%与30%设立部署后质量、大小、速度门槛，压缩后的模型仍须达到目标。
- [x] 计算三种结构参数量，未把未训练结构写成已达WER结果。
- [x] 覆盖长句、端点等待、旧推理阻塞、前端丢帧和热稳态；没有用短序列微基准替代全链路。
- [x] 区分gloss WER与中文翻译，新增自然中文模块的质量与预算要求。
- [x] 所有研究分支有有限实验预算、失败条件和回退方式。
- [x] 没有把历史Test烟测当作完整Test或新版本性能证明。
