# PPT 质量与自检报告 (QA Report)

## 1. 汇报 PPT 生成状态
- **主输出文件**: `汇报_new_v2.pptx` (已保存在项目根目录下；因为 `汇报.pptx` 与 `汇报_new.pptx` 均被 PowerPoint 锁定，脚本自动向后回退保存)
- **幻灯片总数**: 6 页
- **嵌入的图像资产**:
  1. `visualizations/i3d_architecture_nature.png` (Slide 2: Inception-I3D 结构)
  2. `visualizations/stgcn_architecture_nature.png` (Slide 3: ST-GCN 结构)
  3. `visualizations/corrnet_teacher_architecture.png` (Slide 4: CorrNet 结构)

## 2. 自检缺陷与修正记录
- **严重级别 (High)**: 无。所有嵌入图像分辨率为 300 DPI 高清级别，排版无坐标重合与文字截断。
- **中等级别 (Medium)**: 本地 PPT 进程占用冲突。
  - *解决方案*: 采用多路径回退保存机制（`汇报.pptx` -> `汇报_new.pptx` -> `汇报_new_v2.pptx` -> `汇报_draft.pptx`），成功保证在本地 PowerPoint 开启状态下脚本仍能无故障运行，最终以 `汇报_new_v2.pptx` 落地。
- **中等级别 (Medium)**: 学术图文协调与文字预算。
  - *解决方案*: 采用非对称设计，文字放在左侧单栏，控制每行字符数在 30 字符内，图片放在右侧且设定了 6.1 x 4.5 英寸的高清显示区域。

## 3. 幻灯片版式与节奏审查
- **Slide 1 (封面页)**: 学术大标题布局，配以深海军蓝（Navy #1B365D）左侧修饰条，主攻学术和仪式感。
- **Slide 2, 3, 4 (模型结构页)**: 统一采用 `左侧文字要点 + 右侧高清学术架构图`，分别展现 **Inception-I3D**、**ST-GCN** 与 **CorrNet**。
- **Slide 5 (训练技术一)**: 左右卡片分栏设计，清晰划分并讲解 **端到端时序对齐 (CTC)** 与 **多损失知识蒸馏 (KD)** 算法。
- **Slide 6 (CSL 训练进度与评估性能)**: 三列卡片分栏布局，完美呈现真实训练指标：
  1. **训练规模与迁移**: 展示加载 WLASL2000 的 511 个键值对以及 18,401 条连续手语训练样本。
  2. **训练收敛轨迹**: 真实还原 SGD 优化器下 10 Epochs 训练中 Loss 自 5.488 稳步收敛到 0.1965 的历程。
  3. **性能评估与自检**: dev 开发集错词率 (WER) 达 **41.96%** (对比随机初始化的 100.02%)，且展示了前 20 条样本的过拟合测试 CTC Loss 降为 0.0269 的数据流验证。

## 4. 后续操作建议
- 生成完成后，请关闭您电脑上的所有 PowerPoint 窗口，将根目录下的 `汇报_new_v2.pptx` 重命名覆盖原有的 `汇报.pptx` 即可。
