# 句子生成诊断与配对数据优化

2026-11-02。本轮先实施生成端诊断和可审计的Train配对扩充，保留上一版冻结Test100、保护规则、原模型与安装包。实际结果以 `deliverables/android-sentence-data-optimization-20261102/实验结果.md` 为准。

## 已实现的能力

- `scripts/evaluation/diagnose_chinese_sentence_learning.py`：从Train去重配对固定抽64组，同一父权重比较原分隔标记和普通空格输入；检查decoder右移、CLS101、EOS102，分别记录过拟合前后Train和固定128条Dev输出。
- `src/common/sentence_pair_augmentation.py`：只从唯一Train父样本同步修改gloss/中文，记录父ID、原配对、替换规则和内容派生ID；重新生成合法变体以验证来源，拒绝被篡改、重复或来自Dev/Test的父样本。
- 数字只支持少量明确数量/年龄/时钟结构；时间只支持简单出行计划和天气模板。禁用“自我”“一点也不”“一年半载”、完成动作与未来冲突、复杂否定和疑问范围等不安全改写。最终8282组中人称8228、数字15、否定35、时间4，不能声称覆盖了广泛数字/时间语义。
- 微调支持 `--augmentation-file`、`--augmentation-ratio`、`--recognition-input`、`--source-format`；数据与配置进入续训身份，拒绝不兼容续训。`ratio=.5`替换一半干净样本，不增加epoch更新次数。
- 原输入格式与普通格式均贯通Python、词表清单和安卓分词器；旧清单默认原格式。本轮没有证据支持换成普通格式，保留原格式。
- Dev选型、原生Lite验证与匿名A/B助手语义核对分开保存。`SkipAndroidCopy`可在验证门槛通过前避免更新安卓资产；不是联网或真机安装操作。

## 本轮实验边界

两组都从上一版完整噪声模型开始，使用相同种子、学习率、batch24/accumulation2、6轮真实噪声混合和最优gloss输入。每轮13190条、275次优化器更新，合计1650次。对照组为6595干净+6595真实识别；扩充组为3298干净+3297合成+6595真实识别。采样操作不同，小批次顺序不同；不是逐批完全一致的配对计算。

真实识别缓存仍为训练内预测，WER6.54%，不能称为折外噪声。本轮不启动昂贵的识别器折外重训，也不修改旧保护规则或实现通用语义重排。更丰富的语言结构、动作施受关系及独立真人核对仍需后续工作。

固定100种不同句子配对的Dev识别输入用于语义核对，选样先于新模型预测；它们仍属于开发集，不能报告成新的独立测试正确率。旧Test100不参与本轮调参或重跑。确认新版本后，下一轮最终盲测应预留未查看的测试样本。

## 复现入口

在仓库根目录运行，依赖与运行时延续上一版：

```powershell
E:\python\python.exe -X utf8 scripts/evaluation/diagnose_chinese_sentence_learning.py --checkpoint work_dir/chinese_t5_sentences_fullnoise_20261031/best.pt --output-dir output/sentence-learning-diagnostic-20261102

E:\python\python.exe -X utf8 scripts/feature_extraction/build_sentence_pair_augmentation.py --output work_dir/sentence-pair-augmentation-20261102/train-augmentation-final.json

E:\python\python.exe -X utf8 scripts/train/finetune_chinese_sentence_t5.py --help
E:\python\python.exe -X utf8 scripts/evaluation/select_chinese_sentence_t5.py --help
E:\python\python.exe -X utf8 scripts/evaluation/compare_sentence_data_experiments.py --help
E:\python\python.exe -X utf8 scripts/evaluation/prepare_sentence_dev_semantic_review.py --help
```

生产模型仍是5493万参数T5，默认离线。代理分数与余弦相似度不是语义正确率；拒绝的句子计入全部样本分母。电脑CPU耗时不等于手机端或摄像头到译文的时延。没有连接真机时，仅报告编译、签名、资产和桌面原生运行证据。
