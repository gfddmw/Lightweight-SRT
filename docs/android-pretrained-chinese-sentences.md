# 安卓中文预训练模型优化

本轮保留原来的 GRU 安装包，增加中文 T5-small 微调、真实识别错误训练、关键事实检查和验证集语义相似度评估。最终效果与交付校验记录在 `deliverables/android-pretrained-sentences-20261102/优化结果.md`。

冻结 Test100 的助手逐句复核：原始生成正确17条（含5条边界项），旧GRU为14条（含4条边界项）；最终通过检查74条，其中正确15条。标准gloss原始生成正确35条。改善有限，生成端和识别端都仍有明显错误。保守不计边界项时，新版原始正确12条，旧版10条；小样本且有重复句，不能据此宣称显著提升。

实际Lite电脑CPU两线程生成平均170 ms、P95 274 ms；同轮识别平均1369 ms，模型计算均值相加约1.54秒，不含摄像头、特征提取和句末等待。无手机连接，真机兼容性及延迟未验证。量化主包之外提供浮点备用包。

## 使用

安装新包后，在“中文句子生成”设置中选择“本机离线”。不需要 API 密钥，不会自动联网兜底。摄像头识别后，译文按顺序追加，可以复制和朗读。

遇到数字、人称、时间等信息不确定，或者译文改变了明确的关键事实，应用会提示重新表达这句，保留失败条目，不把被拒绝的译文追加或朗读。重新表达会生成新条目；切换生成模式后也可以重试保留的失败条目。

## 模型与数据

- 生成模型：[UER 中文 T5-small](https://huggingface.co/uer/t5-small-chinese-cluecorpussmall)，固定 revision `17b148003055516673e35e99aa367e4a5f3fdd5c`，实际 54,925,824 参数。
- 仅用 CSL-Daily Train 构建微调配对：18,401 条标注对应 6,595 种不同的 gloss/中文配对。重复演员视频不会被当作新的语言配对。
- 真实识别输入由原 CTC checkpoint 推理得到，模型与校准配置不变。首先用 Train 1,024/Dev 256 条代表性样本验证，再扩展全部 6,595 种 Train 配对，进行补充噪声微调。
- 原 checkpoint 的 GPU 推理与安卓同版本 CPU PTL 在 20 条 Dev 上，最优和前三候选 token 均完全一致；源权重、PTL、词表、逐个特征文件均有哈希校验。
- Train 的 CTC 错误是**训练内预测**，不是交叉验证预测，错误分布比实际验证数据更乐观。训练提高真实错误样本的抽样权重，但这不能消除训练/实际环境差异。
- 噪声训练混合正确 gloss 与真实识别 gloss，保留最多三个候选和相对权重。相对权重不是“识别正确概率”。验证集比较候选输入策略；即使正文只采用最优序列，关键事实检查仍使用全部三个候选。
- 数字、否定、人称、时间相关目标 token 赋予较高损失权重。特殊符号采用原始 BERT 词表：输入/解码起点 101，结束符 102，补零 0。没有将预训练配置里默认的 1 错用成中文句子的结束符。

## 语义与安全检查

评估分别报告数字、否定及其范围、人称、时间、可解析的简单人物/动作绑定。支持常见中文/阿拉伯数字及同义表达，例如“四”与“4”。“不能一直上网”和“不能上网”属于不同范围。

简单角色检查覆盖明确的代词—动词—代词单句，例如“我喜欢你”不能变成“你喜欢我”；目前动词集合有限，复杂手语语序、名字、被动句、单位绑定、跨句指代和其他动作并未得到通用语义解析。检查会漏报，也可能误拒，不能称为完整语义验证。

另一项指标使用本地 [BGE-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) 计算中文句向量相似度；它只用于电脑端选版本，不进入安卓安装包。相似度不是正确率：否定相反、主客体交换的句子也可能得到很高的相似度，所以不能仅用这个分数挑模型。

最终版本只按 Dev 选择，结合文本质量、关键事实保留、句子相似度和拒绝后的总体表现。每一个被拒绝的样本都计入分母，不能通过只统计剩余句子来夸大效果。原来的前 100 条 Test 在权重、精度、解码和规则全部固定后才做一次最终对照，不用于回调模型。

## 安卓运行

原 CTC 模型保持不变。中文 T5 使用单独线程和缓存式逐步解码，每次只输入一个未补零的 WordPiece 序列，输出最多 96 步。Java/Kotlin 与训练分词使用共同的黄金测试；大模型文件使用流式复制和 SHA-256，避免把整份权重一次读进 Java 堆。

导出复用现有 PyTorch Android Lite 1.13.1，先在训练运行时验证 Hugging Face 与便携实现，再验证实际 Lite 输出。浮点/动态 int8 和单候选/宽度四的解码均按 Dev 实际结果比较。桌面 int8 使用 FBGEMM；真机 ARM 的实际加载、算子和性能需要设备验证，不能从电脑计时直接推断。

设备测试类 `LocalSentenceGeneratorDeviceTest` 会核对实际打包模型、分词结果和关键事实拒绝结果。没有连接设备时，只报告测试 APK 编译通过，不声称真机测试通过。

## 主要复现入口

仓库根目录为 `E:/A-NJU/Lightweight-SRT`。依赖安装在 `.tools/sentence-training-libs/`，没有替换共享 Python/PyTorch。

```powershell
# 真实识别缓存（具体选择范围、源 checkpoint 和资源限制见保存的 manifest）
E:\python\python.exe scripts/feature_extraction/cache_sentence_recognition.py --help

# 预训练微调；--initial-checkpoint 是新实验的权重热启动，--resume 是同一实验的续训
E:\python\python.exe scripts/train/finetune_chinese_sentence_t5.py --help

# Dev checkpoint、候选输入策略、实际 Lite 精度/解码的分阶段选择
E:\python\python.exe scripts/evaluation/select_chinese_sentence_t5.py --help
E:\python\python.exe scripts/evaluation/compare_chinese_t5_evidence_policy.py --help
.tools/python310/python.exe scripts/deploy/export_chinese_sentence_t5.py --help
.tools/python310/python.exe scripts/evaluation/evaluate_chinese_t5_lite_dev.py --help
E:\python\python.exe scripts/evaluation/rank_chinese_t5_lite_candidates.py --help

# 只有最终冻结标记与权重、规则哈希一致后，才允许读取/评估原 Test100
.tools/python310/python.exe scripts/evaluation/evaluate_chinese_t5_frozen_test.py --help
```

训练目录保存 `run-input-identity.json`、逐轮日志、权重和 RNG 状态。同一实验续训会核对数据、词表、缓存、代码与超参数，拒绝不兼容的历史状态；旧热身目录没有这些字段，不能冒充完全可复现的续训。

最终报告区分：原始生成、通过检查的输出比例、全部样本中的语义正确数、已输出句子的正确比例，以及助手复核的局限。电脑耗时仅为固定特征与模型部分，未包含真实摄像头、句末等待、手机 UI 和朗读启动。
