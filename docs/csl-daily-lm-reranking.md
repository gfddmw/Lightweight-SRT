# CSL-Daily：训练集 gloss 小语言模型与候选重排序

2026-10-13 已完成。结论：**本次方案尚未超过原始 beam=10 的 38.627187% 基线，
保留原解码配置。** 模型权重、logits 缓存和原候选文件均未更改。

## 受控设置

- 固定 hand42 最佳模型、FP32 logits、temperature=1.9、blank_bias=-0.12。
- 固定上一轮 `config_06` 生成的 Top-50 候选：beam_width=50、token_top_k=12，
  候选生成时不使用 LM 或长度奖励。原候选分数是经过 beam 剪枝的 CTC prefix 分数，
  不是重新计算的无剪枝精确序列概率。
- 仅使用 global_index 中 **18,401 条 train、133,720 个 gloss token** 拟合二元和
  三元模型；Dev/Test gloss 不进入计数。词表沿用已有解码词表，含所有非 blank 类别。
- LM 使用层次插值：已见上下文的概率为
  `(count(h,w) + T(h) * P(w|suffix(h))) / (N(h) + T(h))`，其中 `T(h)` 为后继类型数，
  `N(h)` 为后继总次数；未见上下文直接回退，unigram 用固定 alpha=0.1 平滑。
  句首加入 BOS 上下文，句末 EOS 纳入评分。
- 候选重排序公式为 `CTC分数 + LM权重 × log P(候选gloss含EOS) + 长度奖励 × 候选词数`。
  不读取候选编辑错误、参考词或 oracle rank 作为排序特征；平局保持原顺序。
- 仅 LM 计数拟合使用 train；超参数选择使用 Dev，Test 未评估。

## 搜索范围与结果

首轮 27 组：无 LM / 仅长度奖励对照，以及 order=2/3、LM weight=0.05/0.1/0.2/0.4、
word bonus=0/0.5/1.0。最佳非零 LM 权重落在最小值 0.05，因此补做一次有限细搜索：
加入权重 0.01/0.02/0.03/0.05、奖励 0/0.1/0.2/0.3 和相应长度对照。
第二轮保留首轮配置，去重后共 **60 组**；没有继续扩大搜索。

全部指标使用相同 1077 条 Dev、8173 个参考词，以语料总编辑距离计算 WER。

| 方法 | Dev WER % | 相对原基线（百分点） | S / D / I |
| --- | ---: | ---: | --- |
| 原始 beam=10，无 LM | **38.627187** | 0 | 1891 / 1056 / 210 |
| 固定 Top-50 原第一候选，无 LM | 38.761777 | +0.134590 | 1921 / 1020 / 227 |
| 首轮最佳非零 LM：三元、0.05、bonus=0.5 | 38.822954 | +0.195767 | 1984 / 909 / 280 |
| 细搜索最佳：三元、0.02、bonus=0.2 | 38.651658 | +0.024471 | 1942 / 975 / 242 |

细搜索最佳比同一 Top-50 候选集的无 LM 第一候选少 9 个错误（改善 0.110119 个百分点），
但仍比原始 beam=10 多 **2 个错误**。相对原基线，62 句改善、63 句退步、952 句编辑数
不变。漏词减少 81 个，同时替换增加 51 个、插入增加 32 个，净变化仍为退步。

## 内部稳定性检查

按 `SHA256('42:' + sample_id)` 排序后交替分成两个固定半集。每个验证半集只能使用
另一半集选出的配置，每个样本只统计一次。首轮交叉选参 WER=38.994249%；
细搜索交叉选参 WER=**38.920837%**，仍高于原基线 0.293650 个百分点。
两半选出的配置分别为三元 LM `(weight=0.03, bonus=0.3)` 和
`(weight=0.01, bonus=0.2)`，不支持稳定改善。

这只是已有 Dev 上的内部稳定性检查。细搜索范围还受到首轮完整 Dev 结果影响，
因此不能将它当作独立、完全未见的验证集，更不能替代冻结方案后的 Test 结果。
Top-50 oracle=24.531996% 仍只是 GT 辅助诊断；当前小型 LM 远未实现该下界。
本次负结果仅适用于上述候选集、LM 和搜索范围，不能推出所有 LM 或重排序无效。

## 复现与产物

```powershell
E:/python/python.exe scripts/evaluation/rerank_cslt_lm.py `
  --output-dir output/cslt_lm_rerank_new

E:/python/python.exe scripts/evaluation/rerank_cslt_lm.py --refine `
  --output-dir output/cslt_lm_rerank_refined_new
```

默认读取上一轮已验证的候选、索引和词表；验证来源哈希、完整 Dev ID、参考词和
候选唯一性后开始。输出目录必须不存在。输入或源码在运行期间变化会将任务标记失败。

已完成目录：

- `output/cslt_lm_rerank_20261013`：首轮 27 组。
- `output/cslt_lm_rerank_refined_20261013`：包含首轮的 60 组细搜索。

各目录保存 `lm_order_2.json`、`lm_order_3.json`（含完整计数，可独立加载）、
`lm_training.json`（train ID/序列哈希）、`summary.json`、
`selected_reranker.json`、`selected_predictions.jsonl`、`crossfit_predictions.jsonl`。
`selected_reranker.json` 是候选集内的 Dev 最优配置，**不是生产部署推荐**。
细搜索目录中的 `recommendation.json` 明确记录 `adopt_reranker=false`。

保存的三元 LM 已重新加载并重放全部 **1077 句**，预测及重排序分数均与实验输出一致。
输入和源码哈希核验通过，零 LM/零奖励控制逐句保留原候选第一项。
最终测试：**414 passed、3 subtests passed、32 条警告**；日志为
`output/lm_reranking_final_tests_20261013.log`。验证记录为细搜索目录的
`development_verification.json`。
