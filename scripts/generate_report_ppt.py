#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

def set_background(slide):
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor(248, 249, 250)  # Light warm grey #FAFAFA

def add_slide_title(slide, text):
    title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.5), Inches(11.733), Inches(0.8))
    tf = title_box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = RGBColor(26, 54, 93)  # Navy #1B365D
    p.font.name = "Microsoft YaHei"

def add_slide_footer(slide, slide_num, total_slides=6):
    footer_box = slide.shapes.add_textbox(Inches(0.8), Inches(6.8), Inches(11.733), Inches(0.4))
    tf = footer_box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = f"基于大小模型协同的轻量级手语识别模型汇报  |  第 {slide_num} / {total_slides} 页"
    p.font.size = Pt(9)
    p.font.color.rgb = RGBColor(160, 174, 192)  # Muted Slate
    p.font.name = "Microsoft YaHei"

def add_card(slide, left, top, width, height, title, content_list, title_color=RGBColor(26, 54, 93)):
    # Draw rounded rectangle card base
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(255, 255, 255)
    shape.line.color.rgb = RGBColor(226, 232, 240)  # Light gray-blue border
    shape.line.width = Pt(1.5)
    
    # Text box container
    text_box = slide.shapes.add_textbox(left + Inches(0.3), top + Inches(0.3), width - Inches(0.6), height - Inches(0.6))
    tf = text_box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    
    # Card Title
    p_title = tf.paragraphs[0]
    p_title.text = title
    p_title.font.size = Pt(15)
    p_title.font.bold = True
    p_title.font.color.rgb = title_color
    p_title.font.name = "Microsoft YaHei"
    p_title.space_after = Pt(10)
    
    # Bullet content list
    for text in content_list:
        p = tf.add_paragraph()
        p.text = text
        p.font.size = Pt(11)
        p.font.color.rgb = RGBColor(73, 80, 87)  # Slate
        p.font.name = "Microsoft YaHei"
        p.space_after = Pt(6)

def main():
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_path = os.path.join(PROJECT_ROOT, "汇报.pptx")
    vis_dir = os.path.join(PROJECT_ROOT, "visualizations")
    
    print(f"Project root detected: {PROJECT_ROOT}")
    print(f"Output PPT path: {output_path}")
    print(f"Visualizations directory: {vis_dir}")

    # Check images presence
    i3d_img = os.path.join(vis_dir, "i3d_architecture_nature.png")
    stgcn_img = os.path.join(vis_dir, "stgcn_architecture_nature.png")
    corrnet_img = os.path.join(vis_dir, "corrnet_teacher_architecture.png")
    
    for img_path in [i3d_img, stgcn_img, corrnet_img]:
        if not os.path.exists(img_path):
            print(f"Error: Visual asset {img_path} not found.")
            sys.exit(1)
            
    # Initialize Presentation
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    
    blank_layout = prs.slide_layouts[6]
    
    # ==========================================
    # SLIDE 1: COVER PAGE
    # ==========================================
    slide1 = prs.slides.add_slide(blank_layout)
    set_background(slide1)
    
    # Navy left vertical accent block
    accent_bar = slide1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.4), Inches(7.5))
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = RGBColor(26, 54, 93)
    accent_bar.line.fill.background()
    
    # Title box
    title_box = slide1.shapes.add_textbox(Inches(1.5), Inches(2.2), Inches(10.5), Inches(2.5))
    tf1 = title_box.text_frame
    tf1.word_wrap = True
    tf1.margin_left = tf1.margin_top = tf1.margin_right = tf1.margin_bottom = 0
    
    # Small top tag
    p_tag = tf1.paragraphs[0]
    p_tag.text = "LIGHTWEIGHT SIGN LANGUAGE RECOGNITION & TRANSLATION"
    p_tag.font.size = Pt(11)
    p_tag.font.bold = True
    p_tag.font.color.rgb = RGBColor(43, 108, 176)
    p_tag.font.name = "Arial"
    p_tag.space_after = Pt(10)
    
    # Main Chinese Title
    p_title = tf1.add_paragraph()
    p_title.text = "基于大小模型协同的手语识别汇报"
    p_title.font.size = Pt(36)
    p_title.font.bold = True
    p_title.font.color.rgb = RGBColor(26, 54, 93)
    p_title.font.name = "Microsoft YaHei"
    p_title.space_after = Pt(8)
    
    # Subtitle
    p_sub = tf1.add_paragraph()
    p_sub.text = "三维时空模型架构剖析与 CSL 连续蒸馏训练技术"
    p_sub.font.size = Pt(18)
    p_sub.font.color.rgb = RGBColor(73, 80, 87)
    p_sub.font.name = "Microsoft YaHei"
    
    # Authors info box
    info_box = slide1.shapes.add_textbox(Inches(1.5), Inches(5.1), Inches(10.5), Inches(1.5))
    tf_info = info_box.text_frame
    tf_info.word_wrap = True
    tf_info.margin_left = tf_info.margin_top = tf_info.margin_right = tf_info.margin_bottom = 0
    
    p_info1 = tf_info.paragraphs[0]
    p_info1.text = "汇报人：Lightweight-SRT 项目团队  |  时间：2026年6月"
    p_info1.font.size = Pt(12)
    p_info1.font.color.rgb = RGBColor(113, 128, 150)
    p_info1.font.name = "Microsoft YaHei"
    p_info1.space_after = Pt(4)
    
    p_info2 = tf_info.add_paragraph()
    p_info2.text = "南京大学软件学院 · 大小模型协同实验室"
    p_info2.font.size = Pt(11)
    p_info2.font.color.rgb = RGBColor(113, 128, 150)
    p_info2.font.name = "Microsoft YaHei"

    slide1.notes_slide.notes_text_frame.text = "各位老师、同学好，今天由我代表团队汇报基于大小模型协同的轻量级手语识别模型的工作。本次汇报将聚焦于三个核心模型的架构设计，以及针对连续手语数据集的蒸馏训练技术。"

    # ==========================================
    # SLIDE 2: TEACHER MODEL I3D
    # ==========================================
    slide2 = prs.slides.add_slide(blank_layout)
    set_background(slide2)
    add_slide_title(slide2, "教师模型一：时空三维卷积网络 (Inception-I3D)")
    add_slide_footer(slide2, 2)
    
    # Left column explanation
    text_box2 = slide2.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(5.2), Inches(4.8))
    tf2 = text_box2.text_frame
    tf2.word_wrap = True
    tf2.margin_left = tf2.margin_top = tf2.margin_right = tf2.margin_bottom = 0
    
    p_intro2 = tf2.paragraphs[0]
    p_intro2.text = "■  高性能视频表示与时空特征提取器"
    p_intro2.font.size = Pt(14)
    p_intro2.font.bold = True
    p_intro2.font.color.rgb = RGBColor(26, 54, 93)
    p_intro2.font.name = "Microsoft YaHei"
    p_intro2.space_after = Pt(12)
    
    bullets2 = [
        "从经典的 2D Inception-V1 膨胀而来，在时间轴上加入第三维度，将 2D 卷积核扩展为 3D 卷积核，实现时空联合表征；",
        "接受原始视频序列 [B, C, T, H, W] 作为输入，能在一次前向计算中同时捕捉手势的空间静态姿态和时序动态运动轨迹；",
        "Inception-3D 模块内部采用多路并行分支设计，融合不同感受野尺寸的 3D 特征，并在通道维度拼接；",
        "在手语数据集上预训练，获取强大的视觉感知边界，为轻量化的骨骼点学生模型提供高确定性的暗知识指导。"
    ]
    for bullet in bullets2:
        p = tf2.add_paragraph()
        p.text = bullet
        p.font.size = Pt(11.5)
        p.font.color.rgb = RGBColor(73, 80, 87)
        p.font.name = "Microsoft YaHei"
        p.space_after = Pt(8)
        p.level = 0
        
    # Right column image
    slide2.shapes.add_picture(i3d_img, Inches(6.4), Inches(1.6), width=Inches(6.1), height=Inches(4.5))
    
    # Figure caption
    cap_box2 = slide2.shapes.add_textbox(Inches(6.4), Inches(6.2), Inches(6.1), Inches(0.4))
    tf_cap2 = cap_box2.text_frame
    tf_cap2.margin_left = tf_cap2.margin_top = tf_cap2.margin_right = tf_cap2.margin_bottom = 0
    p_cap2 = tf_cap2.paragraphs[0]
    p_cap2.text = "图 1：I3D 教师模型整体骨干网络（Panel a）与多感受野 3D Inception 结构（Panel b/c）"
    p_cap2.font.size = Pt(8.5)
    p_cap2.font.color.rgb = RGBColor(160, 174, 192)
    p_cap2.font.name = "Microsoft YaHei"
    p_cap2.font.italic = True

    slide2.notes_slide.notes_text_frame.text = "首先介绍我们的主要教师模型 Inception-I3D。该模型通过对经典Inception-V1结构在时间维度上进行膨胀，获得了处理三维视频张量的能力。它利用多尺度三维感受野，可以在极复杂的场景中提取高保真的手势特征，作为后续知识蒸馏强有力的暗知识源泉。"

    # ==========================================
    # SLIDE 3: STUDENT MODEL ST-GCN
    # ==========================================
    slide3 = prs.slides.add_slide(blank_layout)
    set_background(slide3)
    add_slide_title(slide3, "学生模型：时空图卷积网络 (ST-GCN)")
    add_slide_footer(slide3, 3)
    
    # Left column explanation
    text_box3 = slide3.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(5.2), Inches(4.8))
    tf3 = text_box3.text_frame
    tf3.word_wrap = True
    tf3.margin_left = tf3.margin_top = tf3.margin_right = tf3.margin_bottom = 0
    
    p_intro3 = tf3.paragraphs[0]
    p_intro3.text = "■  轻量端侧手部骨骼点拓扑动作网络"
    p_intro3.font.size = Pt(14)
    p_intro3.font.bold = True
    p_intro3.font.color.rgb = RGBColor(26, 54, 93)
    p_intro3.font.name = "Microsoft YaHei"
    p_intro3.space_after = Pt(12)
    
    bullets3 = [
        "输入为 MediaPipe 提取的手部 21 个骨骼关键点序列，维度为 [N, C, T, V, M]，空间与时序复杂度相比全视频帧极大降低；",
        "空间图卷积 (GCN) 分支根据物理手部骨架生成空间拓扑矩阵 A，并配备可学习的边重要度，自适应对节点间进行信息汇聚；",
        "时间卷积 (TCN) 分支通过 2D 时序核（核大小为 9）级联，提取关节动作在时间线上的联合变化；",
        "共包含 10 层 st_gcn 块（通道配置 64-128-256），最后利用 Global Average Pooling 降维，以全连接层进行最终分类。"
    ]
    for bullet in bullets3:
        p = tf3.add_paragraph()
        p.text = bullet
        p.font.size = Pt(11.5)
        p.font.color.rgb = RGBColor(73, 80, 87)
        p.font.name = "Microsoft YaHei"
        p.space_after = Pt(8)
        p.level = 0
        
    # Right column image
    slide3.shapes.add_picture(stgcn_img, Inches(6.4), Inches(1.6), width=Inches(6.1), height=Inches(4.5))
    
    # Figure caption
    cap_box3 = slide3.shapes.add_textbox(Inches(6.4), Inches(6.2), Inches(6.1), Inches(0.4))
    tf_cap3 = cap_box3.text_frame
    tf_cap3.margin_left = tf_cap3.margin_top = tf_cap3.margin_right = tf_cap3.margin_bottom = 0
    p_cap3 = tf_cap3.paragraphs[0]
    p_cap3.text = "图 2：ST-GCN 骨骼点学生模型级联结构（Panel a）、模块残差分支（Panel b）与时空拓扑图（Panel c）"
    p_cap3.font.size = Pt(8.5)
    p_cap3.font.color.rgb = RGBColor(160, 174, 192)
    p_cap3.font.name = "Microsoft YaHei"
    p_cap3.font.italic = True

    slide3.notes_slide.notes_text_frame.text = "第二页是作为我们部署主力的学生模型 ST-GCN。相比教师模型，它抛弃了冗余的视频背景，仅对人手 21 个骨骼点构建拓扑图网络。我们空间上做邻接矩阵的 GCN 聚合，时间上用 9 长度的一维卷积建模时间动态。10层级联的轻量级网络使得在移动端实时推理成为了可能。"

    # ==========================================
    # SLIDE 4: TEACHER MODEL CORRNET
    # ==========================================
    slide4 = prs.slides.add_slide(blank_layout)
    set_background(slide4)
    add_slide_title(slide4, "教师模型二：自监督互蒸馏相关网络 (CorrNet)")
    add_slide_footer(slide4, 4)
    
    # Left column explanation
    text_box4 = slide4.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(5.2), Inches(4.8))
    tf4 = text_box4.text_frame
    tf4.word_wrap = True
    tf4.margin_left = tf4.margin_top = tf4.margin_right = tf4.margin_bottom = 0
    
    p_intro4 = tf4.paragraphs[0]
    p_intro4.text = "■  融合多尺度时空相关性特征的增强型网络"
    p_intro4.font.size = Pt(14)
    p_intro4.font.bold = True
    p_intro4.font.color.rgb = RGBColor(26, 54, 93)
    p_intro4.font.name = "Microsoft YaHei"
    p_intro4.space_after = Pt(12)
    
    bullets4 = [
        "基于 3D ResNet-18 骨干，在深层嵌入专门的 Get_Correlation (Corr) 模块，无需引入超大计算量即可大幅提高长时序动作感知力；",
        "Corr 模块包含 Affinity 分支（计算前后帧特征图的时间相关性相似度）与 Spatial Aggregation 分支（聚合多尺度空间背景）；",
        "提取时序特征后，划分为 Main Path 与 Auxiliary Path，分别输出 sequence_logits 与 conv_logits；",
        "通过自监督互蒸馏（SMKD）计算双重 CTC 损失与 KL 散度，辅助 Backbone 提取高度一致和鲁棒的手语特征。"
    ]
    for bullet in bullets4:
        p = tf4.add_paragraph()
        p.text = bullet
        p.font.size = Pt(11.5)
        p.font.color.rgb = RGBColor(73, 80, 87)
        p.font.name = "Microsoft YaHei"
        p.space_after = Pt(8)
        p.level = 0
        
    # Right column image
    slide4.shapes.add_picture(corrnet_img, Inches(6.4), Inches(1.6), width=Inches(6.1), height=Inches(4.5))
    
    # Figure caption
    cap_box4 = slide4.shapes.add_textbox(Inches(6.4), Inches(6.2), Inches(6.1), Inches(0.4))
    tf_cap4 = cap_box4.text_frame
    tf_cap4.margin_left = tf_cap4.margin_top = tf_cap4.margin_right = tf_cap4.margin_bottom = 0
    p_cap4 = tf_cap4.paragraphs[0]
    p_cap4.text = "图 3：CorrNet 模型学术架构（Panel a）、Get_Correlation 结构（Panel b）与自蒸馏机制（Panel c）"
    p_cap4.font.size = Pt(8.5)
    p_cap4.font.color.rgb = RGBColor(160, 174, 192)
    p_cap4.font.name = "Microsoft YaHei"
    p_cap4.font.italic = True

    slide4.notes_slide.notes_text_frame.text = "第三页展示的是在连续手语识别任务中极其重要的 CorrNet。它在 ResNet18 的深层加入了时空相关性 Get_Correlation 模块，利用张量点积计算时序帧的相似度图，并划分了双流网络。这种设计通过自蒸馏显著拉高了教师的分类性能天花板。"

    # ==========================================
    # SLIDE 5: CSL TRAINING TECH 1 (KD & CTC)
    # ==========================================
    slide5 = prs.slides.add_slide(blank_layout)
    set_background(slide5)
    add_slide_title(slide5, "CSL 训练技术一：端到端时序对齐与多损失知识蒸馏")
    add_slide_footer(slide5, 5)
    
    # Left Card: CTC Loss
    ctc_bullets = [
        "■ 连续时序无对齐训练问题",
        "手语大视频对应的标签是句子级的 Gloss（词）序列，序列与帧数间无显式对齐约束，属于弱对齐建模。",
        "■ 引入联结主义时序分类 (CTC Loss)",
        "在分类头计算 CTC Loss，通过引入 Blank 占位符、打通动态规划对齐，在无需帧级手工标注的情况下实现端到端的长序列学习。"
    ]
    add_card(
        slide5, 
        left=Inches(0.8), 
        top=Inches(1.6), 
        width=Inches(5.6), 
        height=Inches(4.8), 
        title="端到端时序对齐 (CTC)", 
        content_list=ctc_bullets,
        title_color=RGBColor(26, 54, 93)
    )
    
    # Right Card: Multi-Loss Distillation
    kd_bullets = [
        "■ 软目标分布蒸馏 (Logits KD)",
        "使用 KL 散度与温度系数 T=4.0 约束学生的多流 Logits 输出，迫使学生学到教师对易混淆词的暗知识概率结构。",
        "■ 隐层特征对齐蒸馏 (Hint Loss)",
        "构建 Projection 投影层 (NewFeatureAdapter)，将学生拼接特征 (768D) 映射并与教师特征 (1024D) 进行对齐，强迫学生提取丰富的中间表征。",
        "■ 动态 α 衰减调度",
        "随 Epoch 线性衰减蒸馏系数，后期使学生更聚焦自身分类 CE 损失。"
    ]
    add_card(
        slide5, 
        left=Inches(6.9), 
        top=Inches(1.6), 
        width=Inches(5.6), 
        height=Inches(4.8), 
        title="联合多损失知识蒸馏 (KD)", 
        content_list=kd_bullets,
        title_color=RGBColor(43, 108, 176)
    )

    slide5.notes_slide.notes_text_frame.text = "第五页切入我们的训练技术。第一是端到端时序对齐，由于连续手语没有帧级别的精细标注，我们引入了 CTC Loss 对齐变长特征。第二是联合知识蒸馏，我们同时在最后的分类 Logits 层次计算 KD KL-Div 损失，以及在中间隐层引入 Adapter 降维网络进行特征层面的 Hint 损失蒸馏。这极大加速了轻量级学生模型的收敛速度并提升了上限。"

    # ==========================================
    # SLIDE 6: CSL TRAINING PROGRESS & PERFORMANCE
    # ==========================================
    slide6 = prs.slides.add_slide(blank_layout)
    set_background(slide6)
    add_slide_title(slide6, "CSL 连续手语训练进度与性能评估")
    add_slide_footer(slide6, 6)
    
    # 3 Cards Side-by-Side: Dataset & Transfer, Loss Convergence, Performance & Debug
    # Gaps: (11.733 - 3*3.6)/2 = 0.46
    
    dataset_bullets = [
        "■ 训练集样本总数",
        "使用 CSL-Daily 连续手语数据集，共有 18,401 条变长手语序列，数据规模庞大且包含丰富的时序语义。",
        "■ 跨域迁移学习预训练加载",
        "成功加载映射来自 WLASL2000 的 511 个时空特征预训练权重键值对，仅过滤 6 个 FCN 分类头。",
        "■ 缺失参数安全初始化",
        "共有 14 个参数缺失（属于时序投影层 Adapter 与 CTCHead），已按设计规律随机初始化，符合预期表现。"
    ]
    add_card(
        slide6, 
        left=Inches(0.8), 
        top=Inches(1.6), 
        width=Inches(3.6), 
        height=Inches(4.8), 
        title="1. 训练规模与迁移", 
        content_list=dataset_bullets,
        title_color=RGBColor(26, 54, 93)
    )
    
    convergence_bullets = [
        "■ 训练超参配置",
        "优化器使用 SGD（Momentum=0.9，weight_decay=0.0001），初始学习率 base_lr=0.2。",
        "■ 端到端时序微调周期",
        "在 cuda 设备上运行 10 Epochs 完整收敛历程。",
        "■ 训练损失收敛轨迹",
        "• Epoch [01/10] Average Loss: 5.4882\n• Epoch [05/10] Average Loss: 0.9106\n• Epoch [10/10] Average Loss: 0.1965\n(最佳模型权重已保存至 `best_model.pt`)"
    ]
    add_card(
        slide6, 
        left=Inches(4.86), 
        top=Inches(1.6), 
        width=Inches(3.6), 
        height=Inches(4.8), 
        title="2. 训练收敛轨迹", 
        content_list=convergence_bullets,
        title_color=RGBColor(43, 108, 176)
    )
    
    performance_bullets = [
        "■ 连续手语开发集性能评估",
        "使用训练完的最优权重在 dev 开发集上进行自动测试，总参考词数 N=8173。",
        "• 错词率 (WER): 41.9552%\n(对比随机初始化未训练时的 100.0245%)",
        "■ 模型过拟合自检测试",
        "开启 debug_overfit 限制训练集为前 20 条，验证网络端到端序列拟合与梯度计算正确性：\n• 过拟合 CTC Loss (50 Epochs): 0.0269"
    ]
    add_card(
        slide6, 
        left=Inches(8.92), 
        top=Inches(1.6), 
        width=Inches(3.6), 
        height=Inches(4.8), 
        title="3. 性能评估与自检", 
        content_list=performance_bullets,
        title_color=RGBColor(197, 48, 48)  # Deep red
    )

    slide6.notes_slide.notes_text_frame.text = "最后一页展示了我们模型目前的训练进度与性能评估结果。我们在 CSL-Daily 连续手语数据集的 18401 条样本上进行了 10 个 Epoch 的端到端时序微调，加载了 WLASL2000 预训练权重。训练中 Loss 从 5.488 稳步下降到 0.196，最终在开发集上取得了 41.96% 的 WER 错词率，远好于未训练时的 100.02%。同时，单批次过拟合自检 Loss 顺利降至 0.0269，验证了数据流与对齐梯度计算的正确性。汇报完毕，谢谢老师！"

    # Save
    saved = False
    paths_to_try = [
        output_path,
        os.path.join(PROJECT_ROOT, "汇报_new.pptx"),
        os.path.join(PROJECT_ROOT, "汇报_new_v2.pptx"),
        os.path.join(PROJECT_ROOT, "汇报_draft.pptx")
    ]
    for path in paths_to_try:
        try:
            prs.save(path)
            print(f"Presentation successfully saved to {path}")
            saved = True
            break
        except PermissionError:
            print(f"Warning: Permission denied on {path} (file may be open in PowerPoint). Trying next...")
            
    if not saved:
        print("Error: Could not save presentation because all candidate paths are locked by PowerPoint.")
        print("Please close all PowerPoint windows and run this script again.")
        sys.exit(1)

if __name__ == "__main__":
    main()
