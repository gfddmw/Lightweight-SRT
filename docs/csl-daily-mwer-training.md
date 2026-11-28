# 当前学生的Train候选风险与MWER验证

2026-11-15。本轮在现有学生上验证MWER；没有改动安卓推理图或读取Test样本。

## 已完成的Train探针

固定种子20261115，从18401条Train中随机抽取128条，当前模型eval模式开启梯度，不执行优化器更新。
初始化为`work_dir/CSL/local_gloss_20261113/local/best_model_by_dev_wer.pt`，SHA256
`8ab0bf7574c2475679d3f312b269616f2d64efcb226b3b3fea0c0cf6c11d5bbe`。
原有全Dev最佳为38.11329988988132%，不是本轮新模型的成绩。

128/128条样本包含不同编辑风险的候选，128/128条MWER logit梯度、编码器梯度有限且非零。
按有信号样本的GT CTC/MWER logit梯度范数比中位数，取其0.1倍并裁剪到[0.001,1]，
得到冻结系数**0.23225529401911382**。该系数只依据Train确定，不按Dev调参。
候选有风险差异与非零梯度只证明有训练信号，不能证明泛化准确率会提高。

最终探针产物：`output/mwer-probe-verified-20261115/result.json`。
包含每条样本ID、候选、GT、风险诊断、输入文件哈希和梯度范数。
入口重新计算编辑风险差异，核对候选唯一性/可行性、有限值、至少8条非零编码器梯度、
随机样本选择、全部common/student源码、词表和索引身份。较早调试探针目录保留，正式入口使用verified版本。

## 目标函数与公平对照

`L = 原GT CTC + 0.1×序列KD + 0.05×局部分类 + λ×MWER`。
控制组λ=0，实验组λ为上述Train探针系数；其他设置相同。

MWER候选在每个训练batch中从同一次当前student logits分离后生成，
beam8、top12、最多8个唯一候选，无温度/blank偏置/LM/词奖励，不注入GT。
只取ceil(真实帧数/4)的有效时间步。候选列表不参与梯度计算。
用原始完整词表log-softmax及CTC前向算法重算各候选的当前概率，包含所有合法CTC路径，
对候选内概率归一化，后验保留梯度。
风险为候选对Train GT的Levenshtein编辑数；风险及候选风险均值基线均不反传。
损失按batch总GT词数归一化，过滤含重复词时不可行的候选并重归一化，全部不可行则报错。
减去风险基线后MWER损失可以为负，这不是数值失败。

两组权重初始化相同，seed42、AdamW1e-5、encoder LR×0.5、weight decay1e-4，
batch2/accumulation16、AMP、时间增强0.8–1.2，序列KD缓存不变。
局部分类辅助头是训练期组件；权重初始化仅加载学生，两组以同seed新建相同辅助头，
不宣称恢复前一轮完整优化器或随机状态。MWER模块无学习参数。

## 验证与运行

新增MWER损失、候选生成、训练器可选参数/恢复约束/诊断记录及公平对照入口。
定向回归170项通过（包括MWER、已有训练器、序列KD、局部分类）；保留现有AMP弃用警告。
独立规格和代码审查通过，补齐预检入口及源码身份绑定。

先运行两组CUDA预检，每组32个microbatch、2次实际优化器更新，并执行完整Dev初始及末轮评估。
预检校验student/辅助头/optimizer有限且发生更新，没有AMP跳步；MWER组必须存在风险差异。
两组初始Dev都必须复现38.11329988988132%，并保存逐句预测供重算。
短训末轮WER不用于推断精度收益。

正式训练要求已完成、同源码/输入/初始化/系数的预检，最多5轮/组，按原统一早停规则运行。
自动先control后mwer，保存每轮完整Dev预测，重算编辑错误，报告包含epoch0的最佳和训练后最佳。
长任务以manifest与日志为准；启动正式训练不代表其已完成，也不代表已降低错误率。

```powershell
Set-Location E:\A-NJU\Lightweight-SRT
& E:\python\python.exe -u -X utf8 scripts/evaluation/probe_cslt_mwer.py --output output/mwer-probe-NEW --samples 128
& E:\python\python.exe -u -X utf8 scripts/train/run_cslt_mwer_experiment.py --output-root output/mwer-smoke-NEW --probe output/mwer-probe-NEW/result.json --smoke
& E:\python\python.exe -u -X utf8 scripts/train/run_cslt_mwer_experiment.py --output-root work_dir/CSL/mwer-NEW --probe output/mwer-probe-NEW/result.json --preflight output/mwer-smoke-NEW --epochs 5
```

目录必须不存在，避免覆盖旧结果。当前预检目录为`output/mwer-smoke-verified-20261115`。
正式目录计划为`work_dir/CSL/mwer_20261115`，是否已启动请查其中manifest；本说明不代替运行状态。
若只查看进度，在对应arm的`train.log`上使用`Get-Content -Tail 20 -Wait`。
在日志查看窗口按Ctrl+C只结束查看，不会停止训练。停止训练应先核验manifest中的runner_pid及命令身份，
再终止该runner的进程树，避免控制组结束后自动启动下一组。

## 本轮已核验记录

两组CUDA预检均完成，各32 microbatch、2次真实优化器更新，无AMP跳步。student及辅助头实际改变且所有参数/优化器状态有限，初始辅助头哈希一致。
预检原配置完整Dev初始结果均为38.1133%。32批次后的控制/MWER Dev分别38.2479%/38.1989%，仅用于短训运行检查，不能作为精度收益。
正式runner PID30628已在后台启动，最多5轮/组，目标目录work_dir/CSL/mwer_20261115。启动日志output/mwer-full-launch-20261115；完整训练结果尚待产生。
