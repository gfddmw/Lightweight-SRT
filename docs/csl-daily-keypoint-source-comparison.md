# 同结构的关键点来源对照

2026-11-16。目的是区分当前学生受关键点来源影响的程度，实验只使用Train/Dev。
本轮不替换安卓模型，不重新部署HRNet，也不改动原始骨架缓存。

## 数据与共同输入契约

全部18401条Train、1077条Dev都存在MediaPipe及HRNet缓存，实际帧数逐条相同，总计3175315帧。
原索引中的旧length字段不总等于骨架帧数；新索引使用实际数组T。
HRNet从COCO-WholeBody133点中取左手91–111、右手112–132，官方本地元数据已核对，
顺序为wrist、thumb、index、middle、ring、pinky，与现有hand42顺序对应。

共同契约：

- MediaPipe取原始joint流的xy；HRNet的xy除以512，映射到相同图像归一化坐标。
- 两者xy统一裁剪到[0,1]，第三通道为0。HRNet置信度和MediaPipe深度均不进入模型。
- 使用同一hand42父节点表重建bone及motion；输出float32 `[T,42,9]`，三个流的第三坐标均严格为0。
- 不新增置信度阈值、不新增来源特异的补点或时间插值；保留历史缓存已有的预处理。
- 只转换Train/Dev，生成共同的`train_dev_index.json`；运行时仅通过骨架目录区分两组。

64条Train的输入几何抽查：选取双手可见且HRNet两手平均置信度>0.5的5928帧，
同侧手对应的关节平均距离中位数0.01788，交换左右手后0.26958，99.34%的帧同侧对应更近。
此抽查未使用GT词标签，只用于排查系统性左右互换，不能当作关键点检测准确率。

## 必须保留的比较边界

本轮比较现有提取管线，不是纯检测器的因果对照：MediaPipe已有整手长间隔插值及首尾延伸，
HRNet已有越界坐标处理。历史缓存缺少完整逐帧PTS及图像哈希；相同T和几何抽查不能证明逐帧字节级来源一致。

转换前MediaPipe缓存有82694个左手全零帧、右手全零帧0；HRNet均为0。
这些是在历史补点之后观测到的全零状态，不能将HRNet的0全零帧解释为100%检测召回。
MediaPipe共有20390402个xy坐标分量触发共同裁剪，HRNet为0（其原处理已经裁剪）；
这也说明缓存管线已有差异，后续结果应结合这些因素解释。

这是新的**二维xy+0基线**。原三维MediaPipe学生38.1133%的结果不能直接作为本轮控制成绩，
也不能把HRNet教师使用body/face及不同结构得到的WER套给当前仅42手点学生。
若HRNet手点组明显更好，只能优先支持“改善关键点管线值得投入”的方向，尚不代表手机可直接获得同样收益。

## 共同学生和训练方案

两个学生结构均为原hand42/legacy CSLT模型，15231674参数。
CPU seed42创建共同随机权重，张量状态SHA256：
`56926645d0a35c48db4a24102d65c422fbdfb4faa2e3a60d5102ed1cf186c845`。
启动器每次重建并核验这一随机状态，拒绝用旧MediaPipe预训练权重替代。
初始化文件：`output/keypoint-source-initialization-20261116/student_seed42.pt`。

共同配方：

| 项目 | 设置 |
|---|---|
| 训练目标 | 按GT词数归一化的GT CTC；KD/local/MWER/辅助CTC/CE全部关闭 |
| 优化器 | AdamW，lr0.001，weight decay1e-4，encoder LR倍率1 |
| batch与更新 | batch2，accumulation16，AMP，初始scale1024 |
| 增强 | 时间0.8–1.2，统一重建三流；空间增强关闭 |
| 调度 | plateau factor0.5/patience3，min lr1e-5 |
| 预算 | 每组最多60轮；统一早停patience10/start20，实际轮数与更新数单独报告 |
| 选模 | 完整Dev1077句，FP32 batch8，beam10/top12，temperature1，blank bias0，无LM/词奖励 |

两组权重起点完全相同，但输入不同，随机模型的初始WER不要求相同。
原模型调过的temperature1.9/blank bias-0.12不进入本轮配方。
从头学习需要比先前5轮微调更长的预算；未收敛时不能据少数轮次判断关键点来源上限。

## 开发与验证

数据转换输出根目录：`processed/csl_daily/keypoint_source_xy_20261116`。
完成manifest包含每条来源/输出文件哈希、原生数组哈希、实际T、GT、当前可用提取脚本、HRNet提取记录及官方映射元数据哈希（这些记录不证明历史MediaPipe缓存使用了当前脚本版本）。
源文件和输出在生成结束前重新校验，未完成或失败的manifest不能进入训练。

启动器冻结实际参与训练的两套转换文件、原索引、共同索引、词表、随机初始化与源码，
每组启动前/结束后核验；完整训练要求来源/输入/源码/初始化/配方一致的已完成CUDA预检。
独立审查已核对输入打包、保存检查点schema和原索引GT绑定。163项相关回归通过。

预检包含：

- 两条最长Train视频（898/727帧）各延长1.2倍，按实际accumulation16执行AMP反向传播，
  检查显存、有限梯度以及没有参数更新。使用独立模型，不污染正式随机初始化。
- 两组各64 microbatch，至少4次真实优化器更新，无AMP跳步，模型/优化器状态有限且模型改变。
- 两组均保存完整Dev初始/末轮逐句预测，重算全部编辑错误并核对最佳检查点。
- 训练后最佳单独保存并报告，即使包含epoch0的最佳仍是初始模型。

训练器新增`--amp_init_scale`，默认65536保持原行为；本轮显式1024用于从头训练。
合法resume仍以保存的scaler状态为准；元数据分别记录请求初始化值和实际启动scale。

## 运行

新输出目录必须不存在，旧产物保留。

```powershell
Set-Location E:\A-NJU\Lightweight-SRT
& E:\python\python.exe -u -X utf8 scripts/feature_extraction/prepare_keypoint_source_comparison.py --output_root processed/csl_daily/keypoint_source_xy-NEW
& E:\python\python.exe -u -X utf8 scripts/train/run_keypoint_source_comparison.py --output-root output/keypoint-source-smoke-NEW --cache-root processed/csl_daily/keypoint_source_xy-NEW --smoke
& E:\python\python.exe -u -X utf8 scripts/train/run_keypoint_source_comparison.py --output-root work_dir/CSL/keypoint-source-NEW --cache-root processed/csl_daily/keypoint_source_xy-NEW --preflight output/keypoint-source-smoke-NEW --epochs 60
```

首次smoke创建共享随机初始化；该文件及其metadata也纳入冻结身份。正式训练依次mediapipe、hrnet。
当前预检目录计划为`output/keypoint-source-smoke-20261116`，正式目录计划为`work_dir/CSL/keypoint_source_20261116`。
是否已经启动、完成以及最佳WER，以各自manifest和逐轮Dev产物为准；本说明不表示已有新准确率结果。

## 已核验运行记录

数据准备及两组CUDA预检均已完成。每组64 microbatch、4次真实更新，无AMP跳步，模型及优化器状态有限且模型实际改变。
共同随机初始化文件SHA256为c2a616fcf7ef5463f62ccca4f5c0bfbbf2122391013129509d8cb1d46e651cf3。
最长样本增强后1078/872帧，MediaPipe/HRNet峰值分配显存分别3087591424/3088756224字节。
正式runner PID4456已启动，目标work_dir/CSL/keypoint_source_20261116，控制台日志output/keypoint-source-launch-20261116。当前未产生完整训练的来源对照结论；从头训练短训WER不与原3D模型38.1133%比较。
