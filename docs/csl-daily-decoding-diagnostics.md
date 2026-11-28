# CSL-Daily：FP32 logits 缓存、解码搜索与 N-best 漏词诊断

本工具针对保留的 hand42 / legacy temporal adapter 模型。只读取模型权重和 Dev，
不训练、不更改 checkpoint。缓存与搜索分为两个命令，搜索不需要 GPU 或教师模型。

## 缓存与复用

```powershell
E:/python/python.exe scripts/evaluation/search_cslt_decoding.py cache `
  --checkpoint weights/experiment_archive_20260907/checkpoints/KD_accuracy_recovery_20260730/distilled_native_kd_l3/best_model_by_calibrated_dev_wer.pt `
  --cache output/cslt_decode_search_20261013/anchor.raw_logits.pt
```

重复执行同一命令会核对来源后复用缓存。来源变化则拒绝复用，请指定新路径。
独立的 version 2 格式保存 **原始 FP32 logits、全部类别、真实有效时间步、样本 ID、
参考词 ID、输入帧数和词表**，不预先做温度、blank 偏置或 softmax。
旧版 FP16 log-probability 缓存继续用于原有工具，本工具拒绝将它混作精确校准缓存。

来源记录包括 checkpoint、索引、词表、每个输入骨架文件和推理源码的 SHA256，
以及样本顺序、batch size、seed、模型配置和运行环境。提取结束再次检查来源哈希，
仅在完整成功后发布缓存。缓存拒绝非有限数、重复 ID、异常长度或精度；文件不覆盖。
默认要求完整 1077 条 Dev；`cache --limit N` 仅用于冒烟验证。

## 小范围搜索

```powershell
E:/python/python.exe scripts/evaluation/search_cslt_decoding.py search `
  --cache output/cslt_decode_search_20261013/anchor.raw_logits.pt `
  --output-dir output/cslt_decode_search_20261013/search `
  --reference-predictions output/cslt_bn_diagnostics_20261013/anchor.predictions.jsonl
```

默认固定 temperature=1.9、LM weight=0，以如下基线和单因素改动组成 **9 组**：

| 参数 | 基线 | 对照值 |
| --- | ---: | --- |
| blank_bias | -0.12 | -0.24、0 |
| word_bonus | 0 | 0.1、0.2 |
| beam_width | 10 | 25、50 |
| token_top_k | 12 | 24、50 |

每组输出完整 Dev 的语料 WER、S/D/I、按参考句长分组的统计、相对基线的逐句变化和
解码时间。CPU 解码默认单线程，时间不含模型推理和 GT 错误诊断，不代表手机端延迟。
选择标准始终为 **Top-1 语料 WER**；搜索只是解码配置选择，不是模型训练收益。

第一组必须保持原基线配置。默认核验 WER=38.627187079407804%，失败则停止，
不继续搜索；可用 `--expected-baseline-wer` 指定其他候选在同配置下已知的基线。
`--reference-predictions` 还会验证逐句预测、参考词和样本 ID 完全一致。
`--baseline-only` 只运行基线，`--configs file.json` 可传入完整配置字典的列表
（首项必须为基线，字段见 `BASELINE`），每次使用全新输出目录。
局部缓存必须显式 `--allow-partial`；此时不声称复现完整 Dev 指标。

## N-best 指标的含义

- 候选由 logits 独立生成，参考答案只在解码完成后参与评分；不限制为 GT 中的词。
- 默认最多导出 50 个候选，实际数量受当前 beam 宽度和有限分数的有效候选数限制。
  每句保存候选 token ID、分数、各候选 S/D/I、Top-1 和 oracle 对齐。
- **Oracle WER**：每句从当前 N-best 中选择编辑距离最低的候选，再按全语料参考词总数
  计算 WER；平局选模型分数较高者。它使用参考答案，只是候选集诊断下界，不是实际
  识别结果，也不是无限搜索或模型能力的下界。不同 beam 的候选数不同，报告保留此信息。
- **可恢复的 Top-1 删除位置**：Top-1 编辑对齐中被删除的某个参考词出现位置，在至少
  一个候选的对齐中正确匹配。重复词按位置分别计数，不能用词集合代替。
- 恢复位置取跨候选并集，可能无法在同一句候选中同时实现；没有候选恢复的位置也
  只能说明本次候选集未覆盖，不能证明输入不包含该信息。对齐平局规则会影响位置归属。
- 长句统计使用 1–5、6–10、11+ 参考词三个分组，同时列出 Top-1 与 oracle 的 S/D/I。

## 文件与验证

`anchor.raw_logits.status.json` 记录缓存提取状态；搜索目录的 `status.json` 记录
当前配置/样本进度与失败原因。`baseline.nbest.jsonl`、`config_NN.nbest.jsonl` 保存
逐句候选；对应 `.json` 保存汇总，`summary.json` 仅在全部成功后生成。
搜索汇总记录输入缓存 SHA256，方便确认每组使用同一份缓存。

测试覆盖 FP32 无损缓存、原接口兼容、来源不一致拒绝复用、禁止覆盖、完整样本覆盖、
CTC 穷举路径概率、重复词、GT 不参与解码、总词数加权、Top-1 选模和基线不一致中止。
Dev 上的搜索收益必须单列；固定方案后才在 Test 上验证，不用 Test 选择参数。

## 2026-10-13 完整 Dev 验证结果

已生成 `output/cslt_decode_search_20261013/anchor.raw_logits.pt`（360,191,566 字节），
缓存提取和复用检查成功。缓存解码精确复现初始化 WER，1077 条 Top-1 预测与
`output/cslt_bn_diagnostics_20261013/anchor.predictions.jsonl` 逐句一致。
以下结果均来自同一缓存、1077 句、8173 个参考词；所有对照只改表中所列参数。

| 配置 | Top-1 WER % | S / D / I | N-best 上限 | Oracle WER %（仅诊断） |
| --- | ---: | --- | ---: | ---: |
| 基线 | **38.627187** | 1891 / 1056 / 210 | 10 | 29.854399 |
| blank_bias=-0.24 | 38.871895 | 1969 / 954 / 254 | 10 | 29.572984 |
| blank_bias=0 | 38.957543 | 1837 / 1174 / 173 | 10 | 29.854399 |
| word_bonus=0.1 | 38.871895 | 1950 / 977 / 250 | 10 | 29.756515 |
| word_bonus=0.2 | 39.006485 | 2002 / 891 / 295 | 10 | 29.744280 |
| beam_width=25 | 38.847424 | 1924 / 1030 / 221 | 25 | 26.636486 |
| beam_width=50 | 38.761777 | 1921 / 1020 / 227 | 50 | 24.531996 |
| token_top_k=24 | 38.651658 | 1893 / 1056 / 210 | 10 | 29.927811 |
| token_top_k=50 | 38.639422 | 1894 / 1054 / 210 | 10 | 29.891105 |

本次预设小范围搜索没有降低实际 WER，保留原解码配置。减少 blank 或奖励输出更长
序列虽然减少了删除，却因替换、插入增加而退步，不能将漏词数下降单独视为收益。

基线 Top-10 中，1056 个 Top-1 删除位置有 285 个能在至少一个候选中正确匹配；
192 句的候选集包含完整正确参考序列，Top-1 完全正确句数为 89。
beam=50 时，对应恢复位置为 486/1020，候选集包含完整正确参考序列的句数为 271。
这些诊断支持进一步验证候选重排序或训练集 gloss 语言模型，尚不证明这些方案能
实现 oracle 下界。特别是长句仍存在大量候选未覆盖的删除位置。

全部 9 组搜索正常退出，缓存前后 SHA256 一致。测试结果为 **404 passed，
3 subtests passed，32 条警告**。复现结果见
`output/cslt_decode_search_20261013/search/summary.json`，开发验证与源码哈希见
`output/cslt_decode_search_20261013/development_verification.json`。

后续已完成 [小型 gloss LM 与候选重排序验证](csl-daily-lm-reranking.md)，包含训练集
拟合、固定候选对照、有限细搜索和内部交叉选参，结果尚未超过原基线。
