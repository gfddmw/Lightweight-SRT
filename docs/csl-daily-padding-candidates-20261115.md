# 当前学生模型的补齐帧与候选排序诊断

2026-11-15。使用 local_gloss_20261113/local 第6轮最佳模型，SHA256
`8ab0bf7574c2475679d3f312b269616f2d64efcb226b3b3fea0c0cf6c11d5bbe`。
只读取 Dev 1077条及其参考标签；没有使用 Test，也没有更新模型权重。

## 结果

| 条件 | 参考词数 | 编辑错误 | WER |
|---|---:|---:|---:|
| 原配置，batch8，beam10/top12 | 8173 | 3115 | 38.113300% |
| 同权重，batch1，beam10/top12 | 8173 | 3127 | 38.260125% |
| batch8，beam50/top12 | 8173 | 3119 | 38.162242% |

温度1.9、blank bias -0.12，FP32。原配置的全部逐句预测与训练时保存的第6轮预测完全一致。
batch1相比batch8有66条输出变化；15句编辑距离降低、27句升高，1035句距离不变。
没有证据支持通过直接取消padding获得精度收益。batch1结果也不是安卓Lite或手机实测。

从Dev输入长度分位点选择32条，与最长Dev视频配对，独立比较：
原始单条输入 → 末尾补零的单条输入 → 相同补零长度并加入真实伙伴的两条输入。
只比较ceil(原始帧数/4)个有效输出时间步，保持eval模式、关闭autocast，不反传。
补零改变2/32条解码；加入伙伴没有进一步改变解码。
编码器有效特征的最大绝对差为4.47657，CTC logits为6.93188；
仅伙伴变化对应最大差分别为0.000497和0.002783，可能包含GPU数值实现差异。
32条的WER为单条39.2%、补零38.4%，仅用于成对诊断，不能作为全Dev成绩。
补零的影响已在编码器输出出现，不能仅靠裁剪末端CTC长度来消除。
这不证明padding是剩余识别错误的主要原因。

## 候选空间

| 搜索条件 | 返回候选数 | 真值选最优的诊断WER | top1漏词可在候选中找回的比例 | CPU解码均值 |
|---|---:|---:|---:|---:|
| beam10/top12 | 8 | 29.719809% | 24.61% | 11.31ms |
| beam50/top12 | 8 | 29.352747% | 27.56% | 51.04ms |

候选生成没有使用参考标签；参考标签仅在生成后计算编辑距离和oracle。
oracle用真值选答案，不能部署，也不是预计可达到的准确率。
漏词找回比例是不同候选中匹配位置的并集，不能理解为一条候选能同时找回这些词。
时间只包含本机CPU候选解码，不含骨架提取、模型推理、中文生成或手机运行。
扩大beam增加4个错误，解码约慢4.5倍，因此本轮不改变部署beam预算。

## 新增工具与验证

- `src/student_model/tools/cslt_padding_probe.py`：分离补零与伙伴影响，检查有效输出有限值，并恢复原模型模式。
- `scripts/evaluation/diagnose_cslt_padding_candidates.py`：带checkpoint、数据和源码哈希的Dev缓存、原预测复现、候选分析和32条补零探针。
- `scripts/evaluation/compare_cslt_single_inference.py`：验证相同输入身份后，完整Dev逐条推理并做逐句比较。
- `tests/test_cslt_padding_probe.py`：补零敏感模型、跨样本依赖模型、5维输入、非法伙伴及失败恢复测试。
- 本轮定向验证32项通过，包含新探针、既有候选分析和错误分析测试；两个脚本均完成真实CUDA运行。

首次单条评估在结果汇总时使用了错误的输出文件名，原失败目录保留并标记failed。
修复为读取现有工具产生的JSONL后，在新目录重新执行完整推理和解码；确认目录status为completed。

## 复现

在项目根目录运行，输出目录必须不存在：

```powershell
& E:\python\python.exe -u -X utf8 scripts/evaluation/diagnose_cslt_padding_candidates.py --checkpoint work_dir/CSL/local_gloss_20261113/local/best_model_by_dev_wer.pt --expected-predictions work_dir/CSL/local_gloss_20261113/local/dev_predictions_epoch_6.json --output output/padding-candidates-NEW --probe-count 32
& E:\python\python.exe -u -X utf8 scripts/evaluation/compare_cslt_single_inference.py --checkpoint work_dir/CSL/local_gloss_20261113/local/best_model_by_dev_wer.pt --batch8-cache output/padding-candidates-NEW/dev_batch8_raw.pt --batch8-predictions work_dir/CSL/local_gloss_20261113/local/dev_predictions_epoch_6.json --output output/single-inference-NEW
```

## 下一轮决策

优先做Train-only学生N-best风险探针：按固定种子抽取训练样本，用当前学生生成候选，检查候选编辑风险差异、重算的CTC概率与梯度。
Dev oracle不能用作训练监督，现有教师候选缓存也不能直接冒充当前学生候选。
探针有信号后再单独对比GT CTC与GT CTC+MWER；共同初始化、相同预算、冻结其余配方，记录完整Dev预测。
保留当前局部分类模型作为候选基线，暂不将多个新损失或padding架构改动同时叠加。
精度收益确认后再压缩时序头和编码器，并测量真实手机时延。

产物：`output/padding-candidates-20261115/`、`output/single-inference-confirmed-20261115/`。
