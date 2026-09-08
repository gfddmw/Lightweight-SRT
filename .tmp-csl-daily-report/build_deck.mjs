import fs from "node:fs/promises";
import {
  Presentation,
  PresentationFile,
} from "@oai/artifact-tool";

const OUT = "E:/A-NJU/Lightweight-SRT/CSL-Daily开发阶段组会汇报_2026-08-31.pptx";
const TMP = "E:/A-NJU/Lightweight-SRT/.tmp-csl-daily-report";
const HERO = `${TMP}/csl-daily-hero.png`;

const W = 1280;
const H = 720;
const FONT = "Microsoft YaHei";
const C = {
  white: "#FFFFFF",
  ink: "#0B0D10",
  muted: "#5D6673",
  panel: "#F2F3F5",
  panel2: "#E9EDF2",
  rule: "#B8BCC4",
  blue: "#3D8DFF",
  cyan: "#6DCBF4",
  pale: "#D0EDFA",
  darkBlue: "#1459B8",
  red: "#D84A4A",
  amber: "#E5A227",
  green: "#2A9D72",
};

const deck = Presentation.create({ slideSize: { width: W, height: H } });

function addText(slide, text, x, y, w, h, opts = {}) {
  const s = slide.shapes.add({
    geometry: "textbox",
    name: opts.name || `text-${Math.random().toString(36).slice(2, 8)}`,
    position: { left: x, top: y, width: w, height: h },
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  s.text = text;
  s.text.style = {
    typeface: FONT,
    fontSize: opts.fontSize ?? 22,
    bold: opts.bold ?? false,
    color: opts.color || C.ink,
    alignment: opts.align || "left",
    verticalAlignment: opts.valign || "top",
    autoFit: opts.autoFit || "shrinkText",
  };
  return s;
}

function addRect(slide, x, y, w, h, opts = {}) {
  return slide.shapes.add({
    geometry: opts.geometry || "rect",
    name: opts.name || `rect-${Math.random().toString(36).slice(2, 8)}`,
    position: { left: x, top: y, width: w, height: h },
    fill: opts.fill || C.panel,
    line: {
      style: "solid",
      fill: opts.line || "none",
      width: opts.lineWidth ?? 0,
    },
    ...(opts.borderRadius ? { borderRadius: opts.borderRadius } : {}),
  });
}

function addRule(slide, x, y, w, color = C.rule, height = 1) {
  addRect(slide, x, y, w, height, { fill: color });
}

function addHeader(slide, title, index, eyebrow = "CSL-DAILY · DEVELOPMENT REVIEW") {
  slide.background.fill = C.white;
  addText(slide, eyebrow, 44, 25, 500, 24, {
    fontSize: 14,
    bold: true,
    color: C.darkBlue,
  });
  addText(slide, title, 44, 55, 1160, 64, {
    fontSize: 43,
    bold: true,
    name: `slide-${index}-title`,
  });
  addRule(slide, 44, 126, 1192, C.rule, 1);
  addText(slide, String(index).padStart(2, "0"), 1183, 677, 52, 18, {
    fontSize: 12,
    color: C.muted,
    align: "right",
    valign: "bottom",
  });
}

function addLabel(slide, text, x, y, w, opts = {}) {
  addRect(slide, x, y, w, 30, {
    fill: opts.fill || C.pale,
    geometry: "roundRect",
    borderRadius: "rounded-md",
  });
  addText(slide, text, x + 10, y + 4, w - 20, 22, {
    fontSize: 14,
    bold: true,
    color: opts.color || C.darkBlue,
    align: "center",
    valign: "middle",
  });
}

function addMetric(slide, x, y, w, h, value, label, detail, color = C.blue) {
  addRect(slide, x, y, w, h, {
    fill: C.panel,
    geometry: "roundRect",
    borderRadius: "rounded-lg",
  });
  addRect(slide, x, y, 8, h, { fill: color });
  addText(slide, value, x + 28, y + 24, w - 48, 66, {
    fontSize: 47,
    bold: true,
    color,
    valign: "bottom",
  });
  addText(slide, label, x + 28, y + 101, w - 48, 34, {
    fontSize: 22,
    bold: true,
  });
  addText(slide, detail, x + 28, y + 140, w - 48, h - 154, {
    fontSize: 18,
    color: C.muted,
  });
}

function addNotes(slide, presenter, sources) {
  const lines = [];
  if (presenter) lines.push(presenter);
  lines.push("", "[Sources]");
  for (const src of sources) lines.push(`- ${src}`);
  slide.speakerNotes.textFrame.setText(lines.join("\n"));
  slide.speakerNotes.setVisible(false);
}

function styleTable(table, headerFill = C.ink) {
  table.borders.assign({ style: "solid", fill: C.rule, width: 1 });
  table.cells.block({ row: 0, column: 0, rowCount: 1, columnCount: table.columns.count }).assign({
    fill: headerFill,
    textStyle: { typeface: FONT, fontSize: 17, bold: true, color: C.white },
    anchor: "middle",
  });
  if (table.rows.count > 1) {
    table.cells.block({ row: 1, column: 0, rowCount: table.rows.count - 1, columnCount: table.columns.count }).assign({
      textStyle: { typeface: FONT, fontSize: 17, color: C.ink },
      anchor: "middle",
    });
  }
  table.styleOptions = { headerRow: true, bandedRows: true };
}

// 1 — Cover
{
  const slide = deck.slides.add();
  slide.background.fill = C.white;
  const bytes = await fs.readFile(HERO);
  slide.images.add({
    blob: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    contentType: "image/png",
    alt: "连续手语骨架识别与移动端推理概念图",
    fit: "cover",
    position: { left: 654, top: 0, width: 626, height: 720 },
  });
  addRect(slide, 0, 0, 730, 720, { fill: C.white });
  addText(slide, "课题组阶段汇报 · 2026.08.31", 52, 48, 520, 30, {
    fontSize: 17,
    bold: true,
    color: C.darkBlue,
  });
  addText(slide, "CSL-Daily\n端侧连续手语识别", 52, 145, 570, 180, {
    fontSize: 68,
    bold: true,
    autoFit: "none",
    name: "cover-title",
  });
  addText(slide, "从 77 点骨架模型到 Android 全链路：\n结构、复杂度、精度与当前瓶颈", 55, 365, 545, 96, {
    fontSize: 28,
    color: C.muted,
    autoFit: "none",
  });
  addRule(slide, 55, 515, 470, C.blue, 5);
  addText(slide, "核心判断：模型已可部署，但主要矛盾已转向前端特征质量与实时性。", 55, 548, 535, 72, {
    fontSize: 22,
    bold: true,
    color: C.darkBlue,
  });
  addNotes(slide,
    "开场先给结论：当前不是‘模型还不能跑’，而是‘模型能跑，但端侧前端把精度与速度都拉低了’。",
    ["AI-generated deck illustration: csl-daily-hero.png"]);
}

// 2 — Executive summary
{
  const slide = deck.slides.add();
  addHeader(slide, "当前阶段：能部署、未达实时、全量评测尚未闭环", 2);
  addMetric(slide, 44, 174, 366, 300, "19.68M", "已部署模型参数量", "PTL 文件 79.09 MB；77 点 Holistic + 三流四部位 ST-GCN。", C.blue);
  addMetric(slide, 457, 174, 366, 300, "38.70%", "最佳已验证 Dev WER", "Holistic77 残差迁移模型 + CTC prefix beam；尚无正式 Test WER。", C.green);
  addMetric(slide, 870, 174, 366, 300, "2.86×", "端侧实时因子 RTF", "280 条部分测试：平均 17.95 s/视频；RTF≤1 才达到实时。", C.red);
  addText(slide, "阶段性结论", 44, 512, 190, 34, { fontSize: 25, bold: true });
  addText(slide,
    "① 固定骨架特征可以较好识别；② 原视频链路的手部检测、解码与端点切分引入显著误差；③ 下一阶段应先修复前端与评测协议，再继续堆叠模型结构。",
    244, 505, 950, 86, { fontSize: 23, color: C.muted });
  addNotes(slide,
    "三句话带走：已部署；精度差距主要来自端侧前端；最新轻量化结构没有带来精度收益。",
    [
      "android/app/src/main/assets/csl_daily_holistic77_residual020_v1.ptl.manifest.json",
      "output/android_video_endpoint_optimized_full_test.json",
      "work_dir/holistic77_lite_tcn384_seed42_20260830/best_dev_metrics.json",
    ]);
}

// 3 — Dataset and evaluation
{
  const slide = deck.slides.add();
  addHeader(slide, "汇报口径：当前核心任务是视频到 gloss 序列的连续识别", 3);
  addText(slide, "CSL-Daily 数据规模", 44, 160, 360, 36, { fontSize: 27, bold: true });
  addMetric(slide, 44, 212, 248, 190, "18,401", "Train", "平均 118.8 帧", C.blue);
  addMetric(slide, 315, 212, 248, 190, "1,077", "Dev", "平均 122.5 帧", C.cyan);
  addMetric(slide, 586, 212, 248, 190, "1,176", "Test", "平均 127.8 帧", C.darkBlue);
  addRect(slide, 875, 160, 361, 400, { fill: C.panel });
  addText(slide, "指标边界", 906, 190, 300, 40, { fontSize: 28, bold: true });
  addText(slide,
    "WER = (替换 + 删除 + 插入) / 参考词数\n\nBLEU-4、ROUGE-L 用于衡量输出序列重合度，但不能替代 WER。\n\n本阶段报告的是 CSLR（gloss 识别），不是完整中文句子翻译。",
    906, 249, 295, 250, { fontSize: 22, color: C.muted, autoFit: "none" });
  addText(slide, "所有最优结果必须注明：split、解码器、是否端侧、是否完整测试。", 44, 478, 790, 70, {
    fontSize: 24, bold: true, color: C.red,
  });
  addNotes(slide,
    "强调避免指标混用：电脑端 Dev、Android Test 子集、固定特征和原视频不能直接排在同一榜单。",
    [
      "data/csl_daily/vocabularies/global_index.json",
      "https://openaccess.thecvf.com/content/CVPR2021/html/Zhou_Improving_Sign_Language_Translation_With_Monolingual_Data_by_Sign_Back-Translation_CVPR_2021_paper.html",
    ]);
}

// 4 — End-to-end architecture
{
  const slide = deck.slides.add();
  addHeader(slide, "端到端结构：前端感知与识别模型是两条不同的误差链", 4);
  const xs = [44, 223, 402, 581, 760, 939, 1118];
  const widths = [142, 142, 142, 142, 142, 142, 118];
  for (let i = 0; i < xs.length - 1; i++) {
    addRect(slide, xs[i] + widths[i] + 10, 282, 27, 32, { geometry: "rightArrow", fill: C.rule });
  }
  const blocks = [
    ["原始视频", "15 FPS\n硬件解码抽帧"],
    ["MediaPipe\nHolistic", "Hands / Pose /\nFace 分频"],
    ["77 点骨架", "body 9\nhands 42\nface 26"],
    ["三种输入", "joints\nbones\nmotion"],
    ["ST-GCN", "3 流 × 4 部位\n时序下采样 ×4"],
    ["时序 + CTC", "768→1024→2005\nprefix beam"],
    ["gloss 序列", "连续手语\n识别结果"],
  ];
  blocks.forEach((b, i) => {
    addRect(slide, xs[i], 214, widths[i], 176, {
      fill: i < 3 ? C.pale : (i < 6 ? C.panel : "#E1F4EC"),
      line: i === 2 || i === 5 ? C.blue : C.rule,
      lineWidth: i === 2 || i === 5 ? 2 : 1,
      geometry: "roundRect",
      borderRadius: "rounded-md",
    });
    addText(slide, b[0], xs[i] + 10, 234, widths[i] - 20, 38, {
      fontSize: 21, bold: true, align: "center",
    });
    addText(slide, b[1], xs[i] + 10, 285, widths[i] - 20, 90, {
      fontSize: 18, color: C.muted, align: "center", valign: "middle",
    });
  });
  addLabel(slide, "前端误差：检测、左右手、重采样、端点", 96, 432, 420, { fill: "#FDE9E8", color: C.red });
  addLabel(slide, "模型误差：表示能力、时序对齐、解码器", 690, 432, 420, { fill: "#E7F2FF", color: C.darkBlue });
  addText(slide, "关键诊断原则：固定骨架输入接近电脑端、原视频显著变差 ⇒ 优先修前端，而不是继续加模型。", 93, 505, 1040, 70, {
    fontSize: 25, bold: true, color: C.darkBlue, align: "center",
  });
  addNotes(slide,
    "按从左到右讲数据流，并在中间明确切分前端与识别模型两个责任域。",
    [
      "docs/android-csl-daily-evaluation.md",
      "src/student_model/architecture/four_part_stgcn.py",
      "src/student_model/architecture/cslt_model.py",
      "https://research.google/blog/mediapipe-holistic-simultaneous-face-hand-and-pose-prediction-on-device/",
    ]);
}

// 5 — Model internals
{
  const slide = deck.slides.add();
  addHeader(slide, "模型结构：三流四部位编码，双手主锚融合身体与面部", 5);
  addRect(slide, 44, 158, 366, 455, { fill: C.panel });
  addText(slide, "输入布局 · Holistic77", 72, 184, 310, 38, { fontSize: 27, bold: true });
  addText(slide,
    "Body：9 点\nLeft hand：21 点\nRight hand：21 点\nFace：26 点",
    72, 249, 280, 190, { fontSize: 26, autoFit: "none" });
  addText(slide, "每种输入均计算：关节坐标 / 骨向量 / 帧间运动", 72, 474, 290, 85, {
    fontSize: 21, bold: true, color: C.darkBlue,
  });
  const flowX = [466, 655, 844, 1033];
  const flowW = [154, 154, 154, 203];
  for (let i = 0; i < 3; i++) addRect(slide, flowX[i] + flowW[i] + 12, 321, 24, 28, { geometry: "rightArrow", fill: C.rule });
  const flow = [
    ["4 部位 ST-GCN", "手分支较宽\n身/脸轻量"],
    ["部位融合", "手均值作锚点\n身/脸残差门控"],
    ["3 流拼接", "Joint + Bone + Motion\n256×3 = 768"],
    ["时序与输出", "Adapter 768→1024\nLinear 1024→2005\nCTC 解码"],
  ];
  flow.forEach((b, i) => {
    addRect(slide, flowX[i], 232, flowW[i], 206, {
      fill: i === 3 ? C.pale : C.panel2,
      line: i === 3 ? C.blue : C.rule,
      lineWidth: i === 3 ? 2 : 1,
      geometry: "roundRect",
      borderRadius: "rounded-md",
    });
    addText(slide, b[0], flowX[i] + 12, 254, flowW[i] - 24, 52, { fontSize: 21, bold: true, align: "center" });
    addText(slide, b[1], flowX[i] + 12, 324, flowW[i] - 24, 90, { fontSize: 18, color: C.muted, align: "center" });
  });
  addText(slide, "ST-GCN 每个部位 10 层；第 5、8 层 stride=2，因此时间长度约缩短到 1/4。", 477, 493, 730, 54, {
    fontSize: 22, bold: true,
  });
  addText(slide, "优势：背景鲁棒、输入紧凑。代价：3 流 × 4 部位重复编码，计算主要消耗在图卷积骨干。", 477, 558, 730, 58, {
    fontSize: 21, color: C.red,
  });
  addNotes(slide,
    "说明融合公式：左右手平均为 anchor，身体与脸通过 tanh 门控作为残差注入；这是从 hand42 平滑迁移到 holistic77 的关键。",
    [
      "src/student_model/architecture/four_part_stgcn.py",
      "src/student_model/architecture/st_gcn.py",
      "src/common/skeleton_layouts.py",
      "https://ojs.aaai.org/index.php/aaai/article/view/12328",
      "https://openaccess.thecvf.com/content_CVPR_2019/html/Shi_Two-Stream_Adaptive_Graph_Convolutional_Networks_for_Skeleton-Based_Action_Recognition_CVPR_2019_paper.html",
    ]);
}

// 6 — Deployed size and compute
{
  const slide = deck.slides.add();
  addHeader(slide, "已部署模型：19.68M 参数，平均长度下约 20.26 GMAC", 6);
  slide.charts.add("bar", {
    position: { left: 44, top: 172, width: 660, height: 390 },
    categories: ["ST-GCN 编码器", "Legacy 时序适配器", "CTC 输出头"],
    series: [{
      name: "参数量（M）",
      values: [13.694, 3.935, 2.055],
      fill: C.blue,
      points: [
        { idx: 0, fill: C.darkBlue },
        { idx: 1, fill: C.cyan },
        { idx: 2, fill: C.pale },
      ],
    }],
    barOptions: { direction: "bar", grouping: "clustered", gapWidth: 52 },
    hasLegend: false,
    xAxis: { visible: true, min: 0, max: 15, majorUnit: 5, majorGridlines: { style: "solid", fill: C.panel2, width: 1 }, textStyle: { fontSize: 14, fill: C.muted } },
    yAxis: { visible: true, textStyle: { fontSize: 17, fill: C.ink }, line: { style: "solid", fill: C.rule, width: 1 } },
    dataLabels: { showValue: true, position: "outEnd", textStyle: { fontSize: 16, fill: C.ink, bold: true } },
    chartFill: C.white,
    chartLine: { style: "solid", fill: C.white, width: 0 },
    plotAreaFill: { color: C.white },
  });
  addMetric(slide, 756, 172, 220, 185, "79.09", "MB · PTL 文件", "FP32 Android Lite 实际产物", C.blue);
  addMetric(slide, 1000, 172, 236, 185, "75.09", "MiB · 纯权重", "19.68M × 4 bytes", C.cyan);
  addMetric(slide, 756, 385, 220, 185, "20.26", "GMAC · T=128", "B=1，THOP 模块级统计", C.green);
  addMetric(slide, 1000, 385, 236, 185, "40.52", "GFLOPs · 估算", "按 1 MAC≈2 FLOPs", C.amber);
  addText(slide, "测量口径：输入 [1,3,128,77,1]，接近 Test 平均 127.8 帧；自定义 graph einsum 未被 THOP 完整计入。", 44, 603, 1100, 38, {
    fontSize: 17, color: C.muted,
  });
  addNotes(slide,
    "参数量采用 model.parameters 精确计数；复杂度是可复现的近似口径，不与论文中未知序列长度的 FLOPs 做严格等价比较。",
    [
      "android/app/src/main/assets/csl_daily_holistic77_residual020_v1.ptl.manifest.json",
      "src/student_model/architecture/four_part_stgcn.py",
      "src/student_model/architecture/cslt_model.py",
      "Local THOP measurement recorded in .tmp-csl-daily-report/source-notes.txt",
    ]);
}

// 7 — Lite TCN ablation
{
  const slide = deck.slides.add();
  addHeader(slide, "Lite-TCN 减少了 11.9% 参数，却几乎没有降低整网计算量", 7);
  const table = slide.tables.add({
    rows: 4,
    columns: 6,
    left: 44,
    top: 175,
    width: 1192,
    height: 255,
    columnWidths: [220, 170, 170, 180, 180, 272],
    values: [
      ["方案", "参数量", "实际文件", "MACs@T128", "Dev WER", "结论"],
      ["Legacy（已部署）", "19.68M", "79.09 MB PTL", "20.26G", "40.96% greedy", "当前稳定基线"],
      ["Lite-TCN 384", "17.34M", "70.29 MB ckpt", "20.19G", "42.79% greedy", "小了，但精度退化"],
      ["变化", "−11.9%", "−11.1%", "−0.37%", "+1.82 点", "计算瓶颈不在 adapter"],
    ],
  });
  styleTable(table);
  table.cells.block({ row: 3, column: 0, rowCount: 1, columnCount: 6 }).assign({ fill: "#FFF1E0", textStyle: { typeface: FONT, fontSize: 17, bold: true, color: C.red } });
  addRect(slide, 44, 466, 1192, 150, { fill: C.panel });
  addText(slide, "结构变化", 70, 491, 160, 35, { fontSize: 25, bold: true });
  addText(slide, "768 → 384 投影 → 6 个深度可分离 TCN 块（dilation 1/2/4/8/16/1）→ 1024", 244, 488, 930, 42, {
    fontSize: 23, bold: true, color: C.darkBlue,
  });
  addText(slide, "感受野 65 个输出步 ≈ 260 个输入帧；但 ST-GCN 编码器仍占 Lite 模型 79% 参数，并主导计算。", 244, 548, 930, 42, {
    fontSize: 21, color: C.muted,
  });
  addNotes(slide,
    "公平比较使用 greedy WER：已部署源 checkpoint 40.96%，Lite-TCN 42.79%。38.70% 是校准 beam 的结果，不能直接拿来计算结构回退。",
    [
      "work_dir/holistic77_d3_residual_phase1_seed42_20260802/best_dev_metrics.json",
      "work_dir/holistic77_lite_tcn384_seed42_20260830/best_dev_metrics.json",
      "work_dir/holistic77_lite_tcn384_seed42_20260830/run_metadata.json",
      "src/student_model/architecture/cslt_model.py",
    ]);
}

// 8 — WER development results
{
  const slide = deck.slides.add();
  addHeader(slide, "模型探索已进入平台期：多数方法停留在 40.6%–41.0% Dev WER", 8);
  slide.charts.add("bar", {
    position: { left: 44, top: 159, width: 795, height: 455 },
    categories: ["CTC 基线", "Aux CTC", "Residual+Aux", "HyperSign-UACD", "MPHF-Lite", "N-best KD", "Lite-TCN"],
    series: [{
      name: "Dev WER (%)",
      values: [41.22, 40.90, 40.76, 40.61, 40.72, 40.87, 42.79],
      fill: C.blue,
      points: [
        { idx: 3, fill: C.green },
        { idx: 6, fill: C.red },
      ],
    }],
    barOptions: { direction: "bar", grouping: "clustered", gapWidth: 35 },
    hasLegend: false,
    xAxis: { visible: true, min: 38, max: 44, majorUnit: 1, majorGridlines: { style: "solid", fill: C.panel2, width: 1 }, textStyle: { fontSize: 14, fill: C.muted } },
    yAxis: { visible: true, textStyle: { fontSize: 16, fill: C.ink }, line: { style: "solid", fill: C.rule, width: 1 } },
    dataLabels: { showValue: true, position: "outEnd", textStyle: { fontSize: 14, fill: C.ink, bold: true } },
    chartFill: C.white,
    chartLine: { style: "solid", fill: C.white, width: 0 },
  });
  addRect(slide, 875, 171, 361, 212, { fill: "#E9F7F1" });
  addText(slide, "38.70%", 903, 196, 300, 70, { fontSize: 52, bold: true, color: C.green });
  addText(slide, "当前已部署校准 Dev WER", 903, 274, 300, 36, { fontSize: 22, bold: true });
  addText(slide, "Residual scale 0.2 + CTC prefix beam\n不能与左侧 greedy 直接做结构归因", 903, 326, 300, 50, { fontSize: 17, color: C.muted });
  addRect(slide, 875, 413, 361, 199, { fill: C.panel });
  addText(slide, "实验判断", 903, 438, 300, 34, { fontSize: 25, bold: true });
  addText(slide, "• UACD / MPHF 有小幅收益，但未突破平台\n• N-best KD 未优于简单基线\n• Lite-TCN 长上下文反而退化\n• 解码校准贡献大于最近结构改动", 903, 486, 300, 110, {
    fontSize: 19, color: C.muted, autoFit: "none",
  });
  addNotes(slide,
    "左侧全部取 best_dev_metrics 的 greedy CTC；右侧单独展示校准 beam，防止把解码器收益误判成骨干收益。",
    [
      "work_dir/holistic77_ctc_seed42_20260801/best_dev_metrics.json",
      "work_dir/holistic77_auxctc_seed42_20260801/best_dev_metrics.json",
      "work_dir/holistic77_residual_auxctc_seed42_20260801/best_dev_metrics.json",
      "work_dir/holistic77_hypersign_uacd_seed42_20260802/best_dev_metrics.json",
      "work_dir/holistic77_mphf_lite96_seed42_20260802/best_dev_metrics.json",
      "work_dir/holistic77_nbest_sequence_kd_v1_seed42_20260829/best_dev_metrics.json",
      "work_dir/holistic77_lite_tcn384_seed42_20260830/best_dev_metrics.json",
      "android/app/src/main/assets/csl_daily_holistic77_residual020_v1.ptl.manifest.json",
    ]);
}

// 9 — Core method references
{
  const slide = deck.slides.add();
  addHeader(slide, "方法来源（一）：骨架建模与弱对齐学习", 9);
  const table = slide.tables.add({
    rows: 6,
    columns: 4,
    left: 44,
    top: 165,
    width: 1192,
    height: 445,
    columnWidths: [245, 350, 220, 377],
    values: [
      ["项目方法", "在当前模型中的作用", "参考论文", "本项目改动"],
      ["ST-GCN", "在骨架图上联合建模空间连接与时间运动", "Yan et al., AAAI 2018", "针对手、身体、脸分别建图"],
      ["Joint / Bone / Motion 多流", "组合一阶坐标、二阶骨向量和帧间运动", "Shi et al., CVPR 2019", "从两流扩展为三流并拼接"],
      ["CTC", "无需逐帧标注，自动枚举视频与 gloss 的对齐路径", "Graves et al., ICML 2006", "2005 类输出 + blank"],
      ["Auxiliary CTC / 对齐约束", "加强中间视觉特征的可分性，缓解弱监督过拟合", "VAC, ICCV 2021", "训练期辅助头，部署时移除"],
      ["C2ST 路径", "用跨模态上下文和条件序列转导增强时序对齐", "Zhang et al., ICCV 2023", "实现训练 sidecar；默认部署仍用 CTC"],
    ],
  });
  styleTable(table);
  addText(slide, "原则：借鉴论文的训练约束与关系建模，不照搬其大骨干，保持端侧可部署。", 44, 628, 1100, 34, {
    fontSize: 20, bold: true, color: C.darkBlue,
  });
  addNotes(slide,
    "这一页讲‘架构从哪里来’，强调当前实现是轻量化适配，不等同于完整复现论文。",
    [
      "https://ojs.aaai.org/index.php/aaai/article/view/12328",
      "https://openaccess.thecvf.com/content_CVPR_2019/html/Shi_Two-Stream_Adaptive_Graph_Convolutional_Networks_for_Skeleton-Based_Action_Recognition_CVPR_2019_paper.html",
      "https://mlanthology.org/icml/2006/graves2006icml-connectionist/",
      "https://openaccess.thecvf.com/content/ICCV2021/html/Min_Visual_Alignment_Constraint_for_Continuous_Sign_Language_Recognition_ICCV_2021_paper.html",
      "https://openaccess.thecvf.com/content/ICCV2023/papers/Zhang_C2ST_Cross-Modal_Contextualized_Sequence_Transduction_for_Continuous_Sign_Language_Recognition_ICCV_2023_paper.pdf",
    ]);
}

// 10 — Training/deployment references
{
  const slide = deck.slides.add();
  addHeader(slide, "方法来源（二）：蒸馏、融合与端侧部署", 10);
  const table = slide.tables.add({
    rows: 7,
    columns: 4,
    left: 44,
    top: 155,
    width: 1192,
    height: 476,
    columnWidths: [245, 350, 230, 367],
    values: [
      ["项目方法", "目的", "参考论文", "当前结果"],
      ["CorrNet / CorrNet+ 教师", "用 RGB 教师的时序相关性监督骨架学生", "Hu et al., CVPR 2023；2024", "多种 frame/path KD 未稳定突破基线"],
      ["Logit / Feature KD", "把大模型软分布与表示压缩到学生", "Hinton et al., 2015", "弱权重可用，过强容易拉高 WER"],
      ["N-best Sequence KD", "离线缓存教师候选序列并做置信过滤", "Kim & Rush, EMNLP 2016", "40.87% Dev，未优于 UACD"],
      ["MPHF + UACD", "高阶部位融合与不确定性加权互蒸馏", "HyperSign, AAAI 2026", "40.61% / 40.72%，小幅收益"],
      ["Checkpoint soup", "权重平均，不增加单模型推理成本", "Wortsman et al., ICML 2022", "39.84% greedy，但未超过校准单模型"],
      ["MediaPipe Holistic", "端侧手、姿态、面部关键点提取", "Google Research, 2020", "当前 93% 延迟来自前处理"],
    ],
  });
  styleTable(table);
  addNotes(slide,
    "指出蒸馏方法没有自动带来收益：教师与学生的模态、时间长度和 blank 分布不同，是当前蒸馏不稳定的重要原因。",
    [
      "https://openaccess.thecvf.com/content/CVPR2023/html/Hu_Continuous_Sign_Language_Recognition_With_Correlation_Network_CVPR_2023_paper.html",
      "https://arxiv.org/abs/2404.11111",
      "https://doi.org/10.48550/arXiv.1503.02531",
      "https://aclanthology.org/D16-1139/",
      "https://ojs.aaai.org/index.php/AAAI/article/view/42440",
      "https://mlanthology.org/icml/2022/wortsman2022icml-model/",
      "https://research.google/blog/mediapipe-holistic-simultaneous-face-hand-and-pose-prediction-on-device/",
    ]);
}

// 11 — Literature benchmark gap
{
  const slide = deck.slides.add();
  addHeader(slide, "与论文结果相比：模型更小，但准确率仍有 10–13 个 WER 点差距", 11);
  const table = slide.tables.add({
    rows: 6,
    columns: 6,
    left: 44,
    top: 165,
    width: 1192,
    height: 350,
    columnWidths: [240, 175, 170, 170, 180, 257],
    values: [
      ["模型", "模态", "参数量", "计算量", "Dev / Test WER", "说明"],
      ["本项目部署模型", "Skeleton77", "19.68M", "20.26 GMAC*", "38.70 / —", "Dev beam；Test 未完成"],
      ["CorrNet", "RGB", "—", "—", "30.6 / 30.1", "官方 CSL-Daily checkpoint"],
      ["CorrNet+", "RGB", "—", "—", "28.6 / 28.2", "时空相关 RGB 模型"],
      ["HyperSign", "Skeleton", "28.4M", "27.3G FLOPs†", "26.1 / 25.7", "AAAI 2026 skeleton SOTA"],
      ["差距（vs HyperSign）", "同为骨架", "−8.72M", "口径不同", "+12.6 / —", "小模型优势尚未转化为精度"],
    ],
  });
  styleTable(table);
  table.cells.block({ row: 1, column: 0, rowCount: 1, columnCount: 6 }).assign({ fill: "#E7F2FF", textStyle: { typeface: FONT, fontSize: 17, bold: true, color: C.darkBlue } });
  table.cells.block({ row: 5, column: 0, rowCount: 1, columnCount: 6 }).assign({ fill: "#FDE9E8", textStyle: { typeface: FONT, fontSize: 17, bold: true, color: C.red } });
  addRect(slide, 44, 548, 1192, 83, { fill: C.panel });
  addText(slide, "* 本项目按 B=1、T=128 本地 THOP 统计；† HyperSign 为论文报告值，输入长度与 FLOPs 口径可能不同。\n因此只比较数量级，不做严格效率排名。", 66, 564, 1138, 52, {
    fontSize: 17, color: C.muted,
  });
  addNotes(slide,
    "这页要诚实：我们的优势是模型规模更小；但没有 Test WER，且与公开骨架 SOTA 的准确率差距很大。",
    [
      "android/app/src/main/assets/csl_daily_holistic77_residual020_v1.ptl.manifest.json",
      "src/teacher_model/CorrNet/README.md",
      "src/teacher_model/CorrNet_Plus/README.md",
      "https://openaccess.thecvf.com/content/CVPR2023/html/Hu_Continuous_Sign_Language_Recognition_With_Correlation_Network_CVPR_2023_paper.html",
      "https://arxiv.org/abs/2404.11111",
      "https://ojs.aaai.org/index.php/AAAI/article/view/42440",
    ]);
}

// 12 — Android full-pipeline evidence
{
  const slide = deck.slides.add();
  addHeader(slide, "Android 瓶颈：92.9% 时间在模型前，视频输入显著拉高 WER", 12);
  slide.charts.add("bar", {
    position: { left: 44, top: 160, width: 650, height: 390 },
    categories: ["Hand Landmarker", "视频解码", "Pose", "模型+解码器", "Face"],
    series: [{
      name: "平均耗时（秒/视频）",
      values: [8.08, 6.19, 1.28, 1.27, 0.62],
      fill: C.blue,
      points: [
        { idx: 0, fill: C.red },
        { idx: 1, fill: C.amber },
        { idx: 3, fill: C.green },
      ],
    }],
    barOptions: { direction: "bar", grouping: "clustered", gapWidth: 45 },
    hasLegend: false,
    xAxis: { visible: true, min: 0, max: 9, majorUnit: 1, majorGridlines: { style: "solid", fill: C.panel2, width: 1 }, textStyle: { fontSize: 14, fill: C.muted } },
    yAxis: { visible: true, textStyle: { fontSize: 16, fill: C.ink }, line: { style: "solid", fill: C.rule, width: 1 } },
    dataLabels: { showValue: false },
    chartFill: C.white,
    chartLine: { style: "solid", fill: C.white, width: 0 },
  });
  // artifact-tool abbreviates sub-second chart labels as “m”; use explicit second labels.
  for (const [label, x, y] of [
    ["0.62", 218, 198], ["1.27", 254, 264], ["1.28", 254, 331],
    ["6.19", 527, 397], ["8.08", 633, 464],
  ]) addText(slide, label, x, y, 58, 24, { fontSize: 15, bold: true });
  addMetric(slide, 748, 160, 226, 178, "280/1176", "全量 Test 进度", "23.8%，当前 complete=false", C.blue);
  addMetric(slide, 1001, 160, 235, 178, "50.59%", "部分测试 WER", "0% 执行失败；仅代表已完成前缀", C.red);
  addMetric(slide, 748, 365, 226, 178, "17.95s", "平均总延迟", "模型推理平均 1.27 s", C.amber);
  addMetric(slide, 1001, 365, 235, 178, "2.86×", "实时因子", "目标 ≤1.0", C.red);
  addText(slide, "同 10 条诊断：固定特征 18.87% → 整段视频 32.08% → endpoint 37.74% WER", 76, 584, 1090, 47, {
    fontSize: 25, bold: true, color: C.darkBlue, align: "center",
  });
  addNotes(slide,
    "延迟拆解：preprocessing 16.68s，占 92.92%；inference 1.27s，占 7.08%。因此先优化模型 adapter 并不能解决端侧实时性。",
    [
      "output/android_video_endpoint_optimized_full_test.json",
      "output/diagnosis_features_test10.json",
      "output/diagnosis_video_sparse_test10.json",
      "output/diagnosis_video_endpoint_test10.json",
    ]);
}

// 13 — Major issues
{
  const slide = deck.slides.add();
  addHeader(slide, "重大问题：当前四个风险会阻止我们得出可靠结论", 13);
  const issues = [
    ["P0", "前端特征域偏移", "手机 MediaPipe 的手部缺失、左右手冲突、采样与修复轨迹和离线 skeletons77 不一致。", "18.87% → 32.08%+"],
    ["P0", "无法实时", "视频解码与 Hand Landmarker 占主要时间；仅缩小识别模型不能把 RTF 从 2.86 拉到 1。", "前处理占 92.9%"],
    ["P1", "评测尚未闭环", "全量 Test 只完成 280/1176；最新 Lite-TCN 没有 Test WER，也没有 Android 导出验证。", "不能宣称泛化"],
    ["P1", "精度优化进入平台期", "蒸馏、MPHF、UACD、N-best KD 的收益很小；Lite-TCN 甚至回退。", "40.6%–41.0% 平台"],
  ];
  issues.forEach((it, i) => {
    const y = 158 + i * 121;
    addRect(slide, 44, y, 1192, 98, { fill: i < 2 ? "#FDE9E8" : C.panel });
    addText(slide, it[0], 66, y + 22, 74, 42, { fontSize: 27, bold: true, color: i < 2 ? C.red : C.amber, align: "center" });
    addText(slide, it[1], 166, y + 16, 265, 34, { fontSize: 24, bold: true });
    addText(slide, it[2], 449, y + 13, 575, 64, { fontSize: 20, color: C.muted });
    addLabel(slide, it[3], 1047, y + 30, 165, { fill: i < 2 ? "#FFFFFF" : C.white, color: i < 2 ? C.red : C.darkBlue });
  });
  addNotes(slide,
    "按优先级讲：两个 P0 是必须先解决的问题；否则后续模型实验会被前端噪声和不完整评测掩盖。",
    [
      "output/android_video_endpoint_optimized_full_test.json",
      "output/diagnosis_features_test10.json",
      "work_dir/holistic77_lite_tcn384_seed42_20260830/train.log",
      "work_dir/*/best_dev_metrics.json",
    ]);
}

// 14 — Next-stage plan and decisions
{
  const slide = deck.slides.add();
  addHeader(slide, "下一阶段建议：冻结骨干，先完成前端—评测闭环", 14);
  const steps = [
    ["01", "前端 A/B", "固定同一批 10→100 条视频，比较 Hand 置信度 0.5/0.4/0.3、左右手冲突与特征对齐。", "准入：WER 不升且双手观测率提升"],
    ["02", "实时性优化", "优先减少视频解码与 Hand Landmarker 成本；再做 INT8 / 动态量化与线程调优。", "目标：RTF≤1，P95 可控"],
    ["03", "公平模型复核", "对 Legacy 与 Lite-TCN 使用相同 beam/temperature/blank bias；只在 Dev 选参一次。", "目标：结构收益与解码收益分离"],
    ["04", "正式 Test", "前端配置冻结后从 280 条断点重跑完整 1176 条；同时报告失败率和总体句准率。", "目标：形成可复现实验表"],
  ];
  steps.forEach((it, i) => {
    const y = 155 + i * 112;
    addText(slide, it[0], 48, y + 8, 80, 54, { fontSize: 38, bold: true, color: C.blue, align: "center" });
    addRule(slide, 145, y + 29, 83, i === 3 ? C.green : C.rule, 3);
    addText(slide, it[1], 252, y + 2, 205, 38, { fontSize: 26, bold: true });
    addText(slide, it[2], 474, y, 515, 68, { fontSize: 20, color: C.muted });
    addLabel(slide, it[3], 1010, y + 14, 220, { fill: i === 3 ? "#E1F4EC" : C.pale, color: i === 3 ? C.green : C.darkBlue });
  });
  addRect(slide, 44, 619, 1192, 49, { fill: C.ink });
  addText(slide, "建议组会决策：以 38.70% Dev 的部署模型为冻结基线；下一轮资源优先投入前端对齐和完整 Test。", 64, 629, 1150, 29, {
    fontSize: 21, bold: true, color: C.white, align: "center",
  });
  addNotes(slide,
    "结尾请求明确决策：是否同意冻结当前识别骨干，把下一阶段主线切换为前端对齐、实时性和完整 Test。",
    [
      "docs/android-csl-daily-evaluation.md",
      "docs/superpowers/plans/2026-08-30-hand-landmarker-detection-optimization.md",
      "android/app/src/main/assets/csl_daily_holistic77_residual020_v1.ptl.manifest.json",
    ]);
}

await fs.mkdir(`${TMP}/rendered`, { recursive: true });
for (const [i, slide] of deck.slides.items.entries()) {
  const num = String(i + 1).padStart(2, "0");
  const png = await deck.export({ slide, format: "png", scale: 1 });
  await fs.writeFile(`${TMP}/rendered/slide-${num}.png`, new Uint8Array(await png.arrayBuffer()));
  const layout = await slide.export({ format: "layout" });
  await fs.writeFile(`${TMP}/rendered/slide-${num}.layout.json`, await layout.text());
}
const montage = await deck.export({ format: "webp", montage: true, scale: 1 });
await fs.writeFile(`${TMP}/rendered/montage.webp`, new Uint8Array(await montage.arrayBuffer()));
const pptx = await PresentationFile.exportPptx(deck);
await pptx.save(OUT);
console.log(JSON.stringify({ out: OUT, slides: deck.slides.items.length }));
