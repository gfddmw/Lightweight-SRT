# CSL-Daily 统一基线与成本账本

本工作对应 2026-10-15 端侧 WER 路线图 Task 1。只建立可复核基线、成本记录和门槛判定，不启动新训练。目标仍为先 Dev WER <35%，再向 ≤30% 推进；实时体验为可修订中间结果、停手后约一秒定稿。

## 统一口径

完整 Dev 固定为 **1077 句、8173 个参考 gloss token**。WER 按语料级 `(S+D+I)/N` 计算；它是 gloss 识别指标，不代表自然中文翻译质量。主比较使用 FP32，保存全部逐句预测，并独立重算 S/D/I、检查样本 ID 无重复无遗漏及参考标签一致。

hand42 与 holistic77 分别冻结原有解码温度 1.9、blank bias -0.12/-0.16、beam 10、top-k 12、blank 2004、合法 token 4–2003；无 LM、无 word bonus、无随机增强。**输入覆盖和 batch/padding 也是评估协议的一部分。不同 protocol_id 的 WER 不能直接归因于模型变化。**

## 已核查结果

| 控制 | 输入与 batch | 完整 Dev WER | S / D / I | 用途 |
|---|---|---:|---|---|
| hand42 | 原 hand42，batch=8 | 38.627187% | 1891 / 1056 / 210 | 后续训练 anchor；精确复现 |
| holistic77 | 原 77 点，无 overlay，batch=8 | 38.982014% | 1931 / 1031 / 224 | 当前原始规范特征控制；不可沿用 manifest 的 38.700600% |
| holistic77 overlay control | 77 点，节点 9:51 的三流替换为原 hand42，batch=4 | 38.700600% | 1906 / 1039 / 218 | 历史训练输入控制；精确复现 manifest 数值 |

这三行只有两个检查点。overlay control 不是一个新模型，也不是手机原始输入的成绩。实际导出 PTL 的完整 Dev、Android Lite 同特征一致性及全视频/连续流 WER 仍缺少本轮测量，账本相应字段为 `null`。

独立协议诊断还得到：原 77 点、batch=4 为 **38.957543%**，S/D/I=1928/1032/224。固定 batch=4，仅恢复 hand42 overlay，减少 21 个编辑错误（0.256944 个百分点）；原始输入 batch=8→4 减少 2 个错误（0.024471 个百分点）。这些受控结果解释了此次原始输入结果与历史数值间的 23 个错误差异，没有修改 blank bias。历史训练 metadata 和解码缓存 manifest 均记录了 hand42 overlay/batch=4。

报告没有声称找回了历史运行的所有软件和输入版本。这里确认的是：当前检查点在已记录的历史输入设置下，能够精确恢复该 WER；只检查模型文件哈希仍不足以定义完整基线。

## 成本与当前判定

| 项目 | hand42 | holistic77（两种输入共用） |
|---|---:|---:|
| 参数量 | 15,231,674 | 19,684,769 |
| FP32 纯参数字节 | 60,926,696 | 78,739,076 |
| 实际部署文件 | 尚无本候选已验证导出，`null` | 79,094,184 bytes，75.43 MiB |
| main/threeTasks 全部模型资产 | `null`，不能借用 77 点包体 | 96,449,631 bytes，91.98 MiB |
| 当前手机分长度时延/热状态 | `null` | `null` |
| 阶段 A/B 总判定 | incomplete | incomplete |

MiB=2^20 bytes。96,449,631 bytes 包含一份 PTL 和 hand/pose/face 三个 `.task`，其中检测资产合计 17,355,447 bytes；不含 APK、native 库、首次复制后的安装空间。这三项另外记为 `null`。资产扫描覆盖声明源目录下的子目录，并在评估结束重新比较完整清单。这里声明的源集是 `android/app/src/main/assets`、前端 threeTasks；holisticCanary 的专属资产需另立清单，不能引用这个数作为其总包体。

阶段 A 已确定的超标项：三个控制的 WER 均 ≥35%；holistic77 还超出参数 15.3M、部署文件 60 MiB、模型资产 85 MiB 预算。因缺少必要实测，最终状态仍为 **incomplete**，同时保留 `failed_gates`，不会将缺数据当作零成本或通过。

本轮 `adb devices -l` 无连接设备。历史 GPU/12 FPS 摄像头 canary 只进入 `historical_references`：12 个配对计时样本、frame age P95=360.3 ms、load 均值=1.174，不能填入当前候选的设备字段。桌面整套 Dev 的运行时间也不能替代手机时延。

## 文件与复现

- 最终运行：`output/edge_wer_roadmap/20261015_baselines_v2/ledger.json`。每个控制子目录含 `candidate.json`、`inputs.json`、`predictions.json`。
- 初次 raw77 发现差异的记录：`output/edge_wer_roadmap/20261015_baselines_v1/`，保留原状。
- 受控协议诊断：`output/edge_wer_roadmap/20261015_holistic_protocol_audit/report.json`，包含 raw77/overlay 的两套输入清单和逐句预测；复现脚本为 `output/edge_wer_roadmap/diagnose_holistic_protocol.py`。
- 采集 CLI：`scripts/evaluation/profile_cslt_edge_candidate.py`。
- 数值门槛：`src/student_model/evaluation/edge_candidate.py` 的 `assess_candidate(record, stage)`。

每次使用一个**不存在的新目录**：

```powershell
E:/python/python.exe scripts/evaluation/profile_cslt_edge_candidate.py --output-dir output/edge_wer_roadmap/<new_run_id> --baseline all --device cuda --historical-camera-trace output/p0-task4-camera-capacity-one-smoke/gpu-12fps.jsonl
```

可用 `--baseline hand42`、`holistic77`、`holistic77_overlay_control` 单独运行。CLI 只支持这些冻结的基线，新增模型结构需要显式扩展模型构造和输入协议，不能按文件名猜测。CPU 可用 `--device cpu`；执行设备、PyTorch/CUDA 版本、线程数和源码哈希都会记录。

`state=completed` 只表示采集完成，不表示候选达标。若任一测得 WER 不等于其历史声明，CLI 非零退出，并保留完整结果及 `baseline_reproduction.status=mismatch`。本次 all 中 raw77 的 mismatch 是已定位的协议差异，不能通过覆盖 expected WER 消除。可分别运行 hand42 和 overlay control 验证历史控制。

源码、检查点、索引、词表、每条输入特征及 overlay、部署资产均有 SHA-256；评估前后检查关键来源没有变化。PTL 还校验 manifest 中的源检查点、输入点数、解码参数、residual scale、实际文件哈希与字节数。单元测试覆盖伪造或缺失预测、overlay 输入变化、资产新增、输出目录重用及中断状态。普通异常写 `error`，Ctrl+C 写 `interrupted`；强制结束进程可能留下 `running`，此类记录不能作完成证据。

## 门槛与后续设备证据

`assess_candidate` 返回 `status`（pass/fail/incomplete）、`failed_gates`、`missing_fields`。缺少必需证据优先判 incomplete；已知超标仍列出。函数只验证传入记录的结构、数值和完整 Dev 计数，不自行读取硬件或证明声明的哈希与实物相符。

阶段 A 严格使用 WER <35，阶段 B 使用 ≤30；部署损失 ≤0.3 个百分点，视频增量 ≤2，流式增量 ≤1。尺寸、T=32/96/160 推理和解码、首结果/刷新/定稿/帧龄、负载、队列、30 分钟耐久、长句与并发检查均按路线图执行。35.0/34.999/30.0 的精确阈值单独测试；完整 Dev 测试使用整数编辑数可实际达到的边界，避免伪造 S/D/I。

设备连接后应记录型号/SoC/Android、APK/PTL 哈希、线程数、前端配置/采样率、热状态和 measurement ID，再填写设备时延。先复用 `android_run_contract.py` 生成或校验运行身份，再用 `summarize_camera_live_ab.py` 汇总原始 trace；不能把旧 canary 改名作为当前证据。主判定中的 `device` 在此之前保持 null。

验证命令：

```powershell
E:/python/python.exe -m pytest tests/evaluation/test_cslt_edge_candidate.py tests/evaluation/test_profile_cslt_edge_candidate.py tests/evaluation/test_android_run_contract.py tests/evaluation/test_summarize_camera_live_ab.py tests/test_evaluate_cslt.py tests/test_cslt_error_analysis.py -q
```

本项完成后，后续精度实验应沿用 hand42 anchor 的完整协议；压缩与实际 PTL 一致性、手机速度以及自然中文翻译仍按后续工作包独立推进。
