# CSL-Daily：保留旧学生能力的选择性蒸馏

本实现用于验证一个假设：只吸收新教师相对旧学生有增量价值的词级知识，并约束旧学生已经识别正确的部分，能否减少继续训练的退化。实现通过测试不代表 WER 已下降。

## 筛选规则

`--kd_type ctc_selective` 从 `--load_model_checkpoint` 完整加载学生，再复制出独立、冻结的 FP32 参考模型。参考模型始终 eval/no-grad，不加入优化器。新学生保持原训练模式，**不额外固定学生 BN**。

每个训练样本分别贪心解码 MSKA 和冻结参考模型，先合并相邻重复类别，再删除 blank。与训练 GT 做词级编辑距离对齐，按 GT 中的出现位置产生正确标记；等价路径优先对角线、删除、插入。连续重复词不会仅按词 ID 合并。此规则是便于训练的正确性代理；它与正式校准 beam 解码不同，也可能受编辑对齐歧义影响。

| 训练 GT 词位置 | 监督 |
| --- | --- |
| 教师匹配正确，参考模型未匹配正确 | 新教师词级 KL；仍需达到原始 GT 词置信度阈值 |
| 参考模型匹配正确，不论教师是否正确 | 冻结参考模型词级 KL |
| 两者都未匹配正确 | 仅真实标签 CTC |

插入的词没有正确 GT 位置，不进入保留约束。所有位置始终受到真实标签 CTC 监督。

正确标记与强制对齐分开：沿用已有 GT-occurrence CTC Viterbi 路径，只确定学生、教师、参考模型各自的词汇聚区间。不能把强制对齐成功当作识别正确。没有合法路径的分支跳过并计数，其他有效分支继续。

## 损失

`L = L_CTC + kd_weight × L_gain + kd_preserve_weight × L_preserve`

- `L_gain`：教师正确且参考错误的词，汇聚非 blank 后验，计算 KL(teacher || student)，乘教师原始 GT 词概率均值；默认阈值 0.1。
- `L_preserve`：参考正确的词，计算 KL(reference || student)，不额外乘参考置信度。
- 两项都乘温度平方，分别除以 batch 内**全部 GT 词数**；不按已接受词数放大。默认温度 2。
- 对齐、筛选、教师和参考目标均不反传；零覆盖保留有效的零梯度。
- 这两项是非 blank 条件分布约束，blank/长度仍由 CTC 监督；不能保证所有原正确预测都不退化。

`kd_weight` 使用现有 warmup/decay 调度；`kd_preserve_weight` 是固定独立权重。短对照不启用 warmup/decay。

当前范围：hand42、一个 fused 教师缓存、完整词表置换、无空间增强、从明确初始化重新训练。选择性模式暂不支持 resume，避免无原始参考来源的续训；拒绝这些不兼容配置，而非静默改变目标。普通 CTC / 原生逐帧 / 窗口 / 词序模式仍保留。

## 同初始化短对照

准备命令（仅写配置，不会启动训练）：

```powershell
E:/python/python.exe scripts/train/prepare_cslt_selective_comparison.py --output-root work_dir/CSL/hand42_selective_kd_prepared_20261013
```

输出目录必须不存在。`experiment_manifest.json` 记录绝对命令、初始化/教师清单/质量门/数据索引/词表/源码 SHA256。

| 配置 | 新教师权重 | 保留权重 | 用途 |
| --- | ---: | ---: | --- |
| gloss | 0.1 | 0 | 普通词序蒸馏对照 |
| selective_preserve | 0.1 | 0.1 | 主方案 |
| selective | 0.1 | 0 | 可选：分离筛选与保留的贡献 |
| ctc | 0 | 0 | 可选：继续训练基线 |

优先比较 gloss 与 selective_preserve；其余两组可按结果决定是否运行，未自动启动队列。四组均从旧最佳模型 38.627187079407804% 初始化，seed42、AdamW lr1e-5、encoder比例0.5、weight decay1e-4、batch4/累积8、FP16学生训练、最多2轮。两轮只是快速筛查，不能代替充分训练和独立测试。

启动准备好的一个配置时，在项目根目录执行下列命令；将 `selective_preserve` 改为 `gloss` 可运行主对照。它会先核对输入哈希，再同步运行单组训练，不自动启动其他组。不要同时启动两组。

```powershell
@'
import hashlib, json, subprocess
from pathlib import Path
manifest = Path('work_dir/CSL/hand42_selective_kd_prepared_20261013/experiment_manifest.json')
spec = json.loads(manifest.read_text(encoding='utf-8'))
for name, expected in spec['input_sha256'].items():
    with open(name, 'rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    if actual != expected:
        raise RuntimeError(f'Input changed: {name}; prepare a new experiment')
subprocess.run(spec['commands']['selective_preserve'], cwd=spec['working_directory'], check=True)
'@ | E:/python/python.exe -X utf8 -
```

正式 Dev：完整1077条、FP32校准prefix beam10、topk12、temperature1.9、blank_bias=-0.12，LM及词奖励均为0。epoch0必须复现38.627187079407804%；初始最佳模型始终纳入模型选择，不能把最低训练 loss 当作成功。正式效果应报告训练后最佳与含epoch0最佳，并检查替换/漏词/插入和退化句子。

## 诊断与验证

`run_metadata.json` 记录参考 checkpoint 路径及文件哈希、参考参数/缓冲区哈希、FP32参考模式、筛选规则和损失权重。每轮核验参考参数及 BN 缓冲区未变且所有模块保持 eval、参数无梯度；失败即终止。训练损失及更新时梯度必须有限。

日志、每轮 Dev JSON、checkpoint 记录 `teacher_correct_tokens`、`reference_correct_tokens`、`teacher_gain_candidates`、`teacher_gain_tokens`、`preserved_tokens`、`uncovered_tokens`、低置信过滤和三方无法对齐样本数。候选数表示筛选前，实际接受数还受置信度及合法路径影响；`uncovered_tokens` 仅表示两者都错，不包括其他跳过项。保留损失单独报告。

测试覆盖编辑对齐、重复词、梯度方向、目标 detach、按全部 GT 归一化、零覆盖、不同时间长度/词表映射、padding、冻结参数/BN、真实训练器单步集成、epoch0保留及四组配置一致性。

2026-10-13 验证结果：

- 相关回归测试 **226 passed，3 subtests passed，37 warnings**。警告为既有 AMP API 弃用及 CPU 测试无 pin-memory 加速器提示；日志 `output/selective_kd_tests_20261013.log`。
- CUDA 实际 batch4 × 累积8，共32个训练样本，完成1次优化器更新；损失/梯度有限，学生确实更新，参考模型全部参数及缓冲区哈希不变。PyTorch 峰值已分配显存约1650 MiB，8个batch计算约4.77秒（不含缓存全量校验、初始化和评估，不是训练耗时估计）。无checkpoint保存。记录 `output/cslt_selective_cuda_smoke_20261013.json`。
- 首批32样本没有新教师增量词，因此进一步用 seed42 随机抽取512条训练样本：共3671个GT词，新教师匹配正确3347个，旧学生匹配正确3433个，教师正确而旧学生错误的候选94个（**2.56%**）。这是置信度/强制对齐过滤前的候选覆盖率，不能解释为潜在 WER 改善幅度。
- 在实际出现增量词的一个batch中，5个候选全部进入KD，单独对新教师损失反传：loss约0.570960、裁剪前梯度范数约3.792518，均有限且非零。参考仍完全不变；记录 `output/cslt_selective_coverage_512_20261013.json`。

这批训练数据上旧学生的贪心编辑错误数256，新教师397；只能说明该子集上旧学生更熟悉训练数据，同时新教师仍有局部增量，不能据此否定教师的 Dev 泛化优势。当前尚未开展完整短对照，也没有新的 Dev WER 结果。

## 完整训练启动（2026-10-13）

用户授权后已启动单组 `ctc_selective + preservation`，目录 `work_dir/CSL/hand42_selective_preserve_seed42_20261013`。沿用已验证主方案，预算由2轮改为最多10轮，早停patience3/start_epoch3；不启动其他组。训练PID47752，监督进程PID19124；真实身份以launch.json和命令行为准。67项输入哈希均一致，epoch0完整1077条Dev精确复现38.627187079407804%，参考文件和状态哈希核验通过，已进入第1轮。已有45分钟定时任务45-csl已切换到本实验并恢复ACTIVE。启动记录、初始化核验、退出码及监控状态均保存于实验目录。该记录只确认启动正常，尚无训练后Dev收益结论。
