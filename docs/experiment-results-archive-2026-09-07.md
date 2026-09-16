# CSL-Daily 保留结果

本文件只记录清理后仍受支持的 CSL-Daily 学生模型与部署基线。

| 用途 | 模型 | 指标 | checkpoint |
|---|---|---:|---|
| 最优单学生 | native-frame KD L3，校准 CTC beam | Dev WER **38.6272%** | `weights/experiment_archive_20260907/checkpoints/KD_accuracy_recovery_20260730/distilled_native_kd_l3/best_model_by_calibrated_dev_wer.pt` |
| Holistic77 / Android 基线 | D3 residual，校准 CTC beam | Dev WER **38.7128%** | `weights/experiment_archive_20260907/checkpoints/holistic77_d3_residual_phase1_seed42_20260802/best_model_by_dev_wer.pt` |
| Holistic77 CTC 基线 | four-part ST-GCN + CTC | 归档基线 | `weights/experiment_archive_20260907/checkpoints/holistic77_ctc_seed42_20260801/best_model_by_dev_wer.pt` |
| WLASL2000 预训练 | multi-stream ST-GCN | Top-1 **38.6245%** | `weights/experiment_archive_20260907/checkpoints/recognition/wlasl2000/refine_from_top1_37_37_seed42_20260728/best_model_by_top1.pt` |

最优单学生的 38.6272% 来自完整 1077 条 Dev 样本的独立在线 FP32 复核。保留的解码参数为 `temperature=1.9`、`blank_bias=-0.12`、`beam_width=10`、`token_top_k=12`。

失败实验及其代码、配置、checkpoint、日志、缓存与历史记录已删除，不再作为受支持路径。
