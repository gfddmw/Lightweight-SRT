# CorrNet 缓存与 KD 验证流程

这条流程采用 fail-closed 策略：缓存目录、质量报告和实验目录只要已经存在就立即终止；checkpoint 缺失、权重键不完整、缓存缺样本、哈希不匹配或 dev 质量不达标时都不会启动 KD。

## 1. 30 样本在线/缓存硬门禁

每次都换一个从未创建过的目录名：

```powershell
python -u scripts/feature_extraction/extract_smkd_teacher_features.py `
  --output-root processed/csl_daily/corrnet_cache_v2_pilot30_<RUN_ID> `
  --subset dev `
  --limit 30 `
  --device cuda

python -u scripts/evaluation/validate_teacher_cache.py `
  --cache-root processed/csl_daily/corrnet_cache_v2_pilot30_<RUN_ID> `
  --mode pilot `
  --pilot-count 30 `
  --atol 1e-4 `
  --rtol 1e-4 `
  --device cuda
```

`quality_gate.json` 必须显示 `passed: true`。它记录逐样本 shape、dtype、有限值、最大绝对/相对误差，以及对应的 manifest 和 checkpoint SHA256。

## 2. 完整 dev greedy/beam 验证

```powershell
python -u scripts/feature_extraction/extract_smkd_teacher_features.py `
  --output-root processed/csl_daily/corrnet_cache_v2_dev_<RUN_ID> `
  --subset dev `
  --device cuda

python -u scripts/evaluation/validate_teacher_cache.py `
  --cache-root processed/csl_daily/corrnet_cache_v2_dev_<RUN_ID> `
  --mode full-dev `
  --beam-width 10 `
  --beam-token-top-k 50 `
  --max-greedy-wer 45 `
  --max-beam-wer 45
```

Beam 是无语言模型的 CTC prefix beam search；`beam-token-top-k=50` 是每帧剪枝宽度。默认门限用于阻止旧缓存所表现出的约 86.66% dev WER，具体研究报告可另行收紧门限。

## 3. 生成可训练的完整缓存并验收 dev

KD 训练需要 `--subset all`，不能把只包含 dev 的缓存传给训练脚本：

```powershell
python -u scripts/feature_extraction/extract_smkd_teacher_features.py `
  --output-root processed/csl_daily/corrnet_cache_v2_all_<RUN_ID> `
  --subset all `
  --device cuda

python -u scripts/evaluation/validate_teacher_cache.py `
  --cache-root processed/csl_daily/corrnet_cache_v2_all_<RUN_ID> `
  --mode full-dev `
  --beam-width 10 `
  --beam-token-top-k 50 `
  --max-greedy-wer 45 `
  --max-beam-wer 45
```

`manifest.json` 固定记录：checkpoint 路径和 SHA256、代码 commit/branch/dirty 状态、完整预处理参数、`sequence_logits` 输出分支、样本列表和执行命令。

## 4. 启动 3 随机种子 KD 对照

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_kd_multiseed_validation.ps1 `
  -CacheRoot processed/csl_daily/corrnet_cache_v2_all_<RUN_ID> `
  -OutputRoot work_dir/KD_multiseed_corrnet_v2_<RUN_ID>
```

如果进程在已完成训练后的评估阶段失败，可在修复问题后显式恢复。脚本会先核对缓存 manifest 哈希、初始化权重、run metadata、最佳模型和最终 epoch，不会覆盖不完整训练：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_kd_multiseed_validation.ps1 `
  -CacheRoot processed/csl_daily/corrnet_cache_v2_all_<RUN_ID> `
  -OutputRoot work_dir/KD_multiseed_corrnet_v2_<RUN_ID> `
  -Resume
```

矩阵包含 seed `42/43/44` × KD weight `0/0.03/0.05/0.1`，温度固定为 5。`0` 是每个随机种子的无蒸馏基线；三个 KD 配置默认排除 CorrNet blank 类。脚本逐一训练并评估 dev/test，避免单卡并行训练造成显存竞争。

单独启动一个已通过门禁的 KD 训练示例：

```powershell
python -u src/student_model/train_cslt.py `
  --teacher_cache_root processed/csl_daily/corrnet_cache_v2_all_<RUN_ID> `
  --work_dir work_dir/KD_seed42_w003_<RUN_ID> `
  --load_weights work_dir/recognition/wlasl2000/refine_v4_from_37/epoch50_model.pt `
  --kd_weight 0.03 `
  --kd_temperature 5 `
  --seed 42 `
  --batch_size 4 `
  --accumulation_steps 8 `
  --epochs 10 `
  --lr 1e-4 `
  --num_workers 2 `
  --fp16
```

不要添加 `--kd_include_blank`；该参数仅用于兼容性消融，默认行为才是本轮要求的排除 blank。
