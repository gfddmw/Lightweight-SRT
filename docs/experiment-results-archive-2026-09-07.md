# 实验结果与模型归档（2026-09-07）

## 2026-09-09 补充：CoSign path-KD PCGrad 失败实验

`holistic77_cosign_path_kd_pcgrad_v1_seed42` 已在 epoch 10 因早停条件自行结束。最佳 greedy Dev WER 为 **40.5971%**（epoch 2）；该 checkpoint 已用 `beam=10`、`top-k=12`、`T=1.9`、blank bias `-0.16` 完成 calibrated beam 评估，WER 为 **38.6761%**。它落后于历史最佳 `38.6272%` 和普通 CoSign path-KD v1 的 `38.6517%`，其余 epoch 的 greedy WER 也均不优于 epoch 2，因此不再为任何 checkpoint 扩大 beam 搜索。

PCGrad 在启用 KD 的 epoch 中有 `96.3%–98.7%` batch 检测到 CTC/KD 梯度冲突；投影消除了反向分量，但没有带来最终指标收益。该实验按失败处理，配置、完整日志和逐 epoch 指标归档于 `weights/failed_experiments/holistic77_cosign_path_kd_pcgrad_v1_seed42/`，不保留 checkpoint，GPU 可释放。

本记录由旧 `work_dir` 清理前的原始指标文件整理。CSL-Daily 指标均为 Dev WER（越低越好）；除非另有说明，表内为训练脚本保存的 greedy CTC WER。归档路径为 `weights/experiment_archive_20260907/`。

## 最重要的保留结果

| 类别 | 方法 | Dev WER | 保留模型 |
|---|---|---:|---|
| 主骨骼教师 | CoSign holistic-77，序列 CTC + convolutional CTC | **31.0902%**（epoch 32） | `checkpoints/cosign_holistic77_teacher_seed42/best_model_by_dev_wer.pt` |
| 历史最佳单学生 | native KD L3，beam 解码 `T=1.9`、blank bias `-0.12`、beam 10、top-k 12 | **38.6272%** | `checkpoints/KD_accuracy_recovery_20260730/distilled_native_kd_l3/best_model_by_calibrated_dev_wer.pt` |
| 当前 holistic-77 / Android 基线 | D3 residual，多流骨骼模型；greedy 为 40.9642%，后续 decoder search | **38.7128%**（调参解码记录） | `checkpoints/holistic77_d3_residual_phase1_seed42_20260802/best_model_by_dev_wer.pt` |
| WLASL2000 预训练 | 从 37.37% Top-1 继续微调 | Top-1 **38.6245%**（epoch 25） | `checkpoints/recognition/wlasl2000/refine_from_top1_37_37_seed42_20260728/best_model_by_top1.pt` |

其中 38.6272% 已由 `independent_online_fp32_recheck` 在完整 1077 条 Dev 上复核；相应原始 JSON 保存在 evidence 目录。38.7128% 来自既有 decoder-search 运行记录，旧目录中只保存了 logits cache manifest，未保存最终搜索 JSON，因此明确标为“调参解码记录”。

## 已尝试的 CSL-Daily 方法

| 方法/实验 | 最佳 Dev WER | epoch | 结论 |
|---|---:|---:|---|
| CoSign holistic-77 teacher | **31.0902%** | 32 | 当前最佳教师 |
| native KD L3 + calibrated beam | **38.6272%** | 3 checkpoint | 当前最佳单学生解码结果 |
| CoSign native CTC-path KD v1 + calibrated beam | **38.6517%**（在线 FP32；缓存网格 38.6394%） | 2 | 较 holistic-77 基线同网格口径少 5 个错误，距历史最佳在线结果 2 个错误 |
| D3 residual + decoder search | **38.7128%** | 1 checkpoint | 当前 holistic-77 / Android 基线 |
| three-source checkpoint soup | 39.8385% | — | 优于大多数 greedy 学生 |
| native KD L3（greedy） | 40.5237% | 2 | beam 校准后显著改善 |
| HyperSign UACD | 40.6093% | 3 | 未超过已调参基线 |
| logits KD 0.03 stage-3 tiny LR | 40.7072% | 3 | 未超过基线 |
| MPHF-lite96 | 40.7194% | 3 | 未超过基线 |
| residual + auxiliary CTC | 40.7561% | 8 | 未超过基线 |
| logits KD 0.03 stage-2 low LR | 40.7684% | 2 | 未超过基线 |
| CorrNet confidence + N-best KD v2 | 40.7806% | 6 | 未超过基线 |
| auxiliary CTC stage-2 low LR | 40.8540% | 3 | 未超过基线 |
| CorrNet Plus FP16 KD from 38.627 | 40.8663% | 2 | 未超过起点 |
| N-best sequence KD v1 | 40.8663% | 5 | 未超过基线 |
| holistic-77 auxiliary CTC | 40.9030% | 10 | 未超过基线 |
| D3 residual（greedy） | 40.9642% | 1 | decoder search 后 38.7128% |
| path self-KD v1 | 40.9886% | 6 | 未超过基线 |
| CorrNet multilevel KD v1 | 41.0376% | 6 | 未超过基线 |
| hint KD stage-3 tiny LR | 41.0743% | 3 | 未超过基线 |
| CoSign native-frame KD，`T=5`、weight `0.03` | 41.0865% | 2 | Epoch 3～4 回退至 41.3190%/41.6249%，Epoch 5 batch 250 手动中止；逐帧时间对齐无效 |
| hybrid D3 phase-1 | 41.0865% | 1 | 未超过基线 |
| hint KD stage-2 low LR | 41.1722% | 2 | 未超过基线 |
| holistic-77 CTC only | 41.2211% | 10 | 未超过基线 |
| MPHF-lite96 from WLASL | 41.3312% | 11 | 未超过基线 |
| CorrNet blank-aware `T=2`, weight 0.03 | 41.3679% | 1 | 未超过起点 |
| CTC-only from 38.627 | 41.3802% | 1 | 未超过起点 |
| D3 transfer phase-1 | 41.4169% | 1 | 未超过基线 |
| CorrNet CTC-path `T=1`, weight 0.03 | 41.5759% | 1 | 未超过起点 |
| D3 transfer phase-2 | 41.8206% | 1 | 未超过基线 |
| WLASL hint + logits KD | 42.0531% | 9 | 未超过基线 |
| logits KD 0.03 from WLASL best | 42.0898% | 8 | 未超过基线 |
| auxiliary CTC from WLASL best | 42.1755% | 9 | 未超过基线 |
| lite TCN-384 | 42.7872% | 8 | 未超过基线 |
| logits KD 0.03 from WLASL-40 | 42.8484% | 10 | 未超过基线 |
| full C2ST path KD fast v2 | 100.0000% | 2 | 失败实验 |
| CoSign smoke | 100.0000% | 1 | 仅管线冒烟，不代表模型质量 |

`KD_three_sources_*`、`KD_logits003_epoch80_*` 等只有编排日志或未完成 checkpoint，没有可靠完整 Dev WER，因此不虚构数值；日志仍归档到 evidence 目录。

## 归档规则

- 每个有可靠 Dev WER 的成功实验只保留一个主 checkpoint；优先级为 calibrated Dev-WER、Dev-WER、WER、普通 best。
- 不保留 `epoch_*`、`batch_latest.pt`、`last.pt`、重复的 `best_model.pt`、logits cache，以及仅用于训练的 projector/auxiliary head。
- 所有保留 checkpoint 均列入 `SHA256SUMS.txt`；清理前后各校验一次。
- Git 仅做对象打包和不可达对象回收，不重写分支/提交历史，不改变当前工作区文件。
