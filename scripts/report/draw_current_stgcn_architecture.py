"""Draw the currently deployed CSL-Daily ST-GCN architecture.

All visual generation and exports are performed with Python/matplotlib.
The figure mirrors the pinned Android residual020 deployment contract.
"""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


# Editable SVG text and a CJK-capable fallback stack.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "Noto Sans SC",
    "Arial",
    "DejaVu Sans",
    "Liberation Sans",
]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 10


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT_DIR = ROOT / "output" / "figures"
OUT_STEM = OUT_DIR / "current_stgcn_architecture"

BG = "#FBFAF7"
PANEL = "#FFFFFF"
INK = "#17212B"
MUTED = "#65717E"
GRID = "#D9DEE5"
BLUE = "#3F78B5"
BLUE_DARK = "#24598E"
BLUE_LIGHT = "#DCEAF7"
TEAL = "#54A4A3"
TEAL_LIGHT = "#DDF0EF"
GREEN = "#5B9B74"
GREEN_LIGHT = "#E1F0E6"
GOLD = "#B98A3D"
GOLD_LIGHT = "#F7EEDC"
RED = "#C95C5C"
RED_LIGHT = "#F7E3E3"
LILAC = "#7B78A8"
LILAC_LIGHT = "#E8E7F2"
NEUTRAL = "#EEF1F4"


def panel(ax, label, title, subtitle=None):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0.002, 0.002),
            0.996,
            0.996,
            boxstyle="round,pad=0.006,rounding_size=0.018",
            fc=PANEL,
            ec=GRID,
            lw=1.0,
            zorder=0,
        )
    )
    ax.text(
        0.022,
        0.94,
        label,
        color=INK,
        fontsize=13,
        fontweight="bold",
        va="center",
    )
    ax.text(
        0.058,
        0.94,
        title,
        color=INK,
        fontsize=12.5,
        fontweight="bold",
        va="center",
    )
    if subtitle:
        ax.text(0.98, 0.94, subtitle, color=MUTED, fontsize=8.5, ha="right", va="center")


def box(
    ax,
    x,
    y,
    w,
    h,
    title,
    detail="",
    fc=NEUTRAL,
    ec=GRID,
    title_color=INK,
    detail_color=MUTED,
    lw=1.0,
    title_size=9.2,
    detail_size=7.3,
    zorder=3,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        fc=fc,
        ec=ec,
        lw=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h * (0.62 if detail else 0.5),
        title,
        ha="center",
        va="center",
        color=title_color,
        fontsize=title_size,
        fontweight="bold",
        zorder=zorder + 1,
        linespacing=1.08,
    )
    if detail:
        ax.text(
            x + w / 2,
            y + h * 0.25,
            detail,
            ha="center",
            va="center",
            color=detail_color,
            fontsize=detail_size,
            zorder=zorder + 1,
            linespacing=1.05,
        )
    return patch


def arrow(ax, start, end, color=MUTED, lw=1.5, style="-|>", rad=0.0, zorder=2):
    p = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=10,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=1,
        shrinkB=1,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def draw_graph(ax, center, scale, positions, edges, node_color, edge_color="#9AA5B1"):
    cx, cy = center
    pts = {i: (cx + scale * x, cy + scale * y) for i, (x, y) in positions.items()}
    for i, j in edges:
        x1, y1 = pts[i]
        x2, y2 = pts[j]
        ax.plot([x1, x2], [y1, y2], color=edge_color, lw=0.8, zorder=2)
    for x, y in pts.values():
        ax.add_patch(Circle((x, y), scale * 0.065, fc=node_color, ec="white", lw=0.45, zorder=3))


BODY_POS = {
    0: (0.0, 1.0),
    1: (-0.55, 0.55),
    2: (0.55, 0.55),
    3: (-0.95, 0.05),
    4: (0.95, 0.05),
    5: (-1.20, -0.55),
    6: (1.20, -0.55),
    7: (-0.45, -0.55),
    8: (0.45, -0.55),
}
BODY_EDGES = [(0, 1), (0, 2), (1, 2), (1, 3), (3, 5), (2, 4), (4, 6), (1, 7), (2, 8), (7, 8)]

HAND_POS = {0: (0.0, -0.9)}
for finger, base_x in enumerate([-0.78, -0.38, 0.0, 0.38, 0.72]):
    start = 1 + finger * 4
    tilt = (base_x * 0.30)
    for level in range(4):
        HAND_POS[start + level] = (
            base_x + tilt * level,
            -0.45 + 0.47 * level - 0.05 * abs(finger - 2),
        )
HAND_EDGES = []
for start in (1, 5, 9, 13, 17):
    HAND_EDGES.append((0, start))
    HAND_EDGES.extend((start + i, start + i + 1) for i in range(3))


def face_positions():
    pos = {}
    for i in range(13):
        import math

        a = 2.0 * math.pi * i / 13.0
        pos[i] = (0.82 * math.cos(a), 1.0 * math.sin(a))
    inner = [(-0.35, 0.25), (0.0, 0.05), (0.35, 0.25), (-0.45, -0.25), (-0.15, -0.42), (0.15, -0.42), (0.45, -0.25), (-0.22, 0.52), (0.22, 0.52), (0.0, -0.72), (-0.62, 0.0), (0.62, 0.0), (0.0, 0.72)]
    for i, xy in enumerate(inner, start=13):
        pos[i] = xy
    return pos


FACE_POS = face_positions()
FACE_EDGES = [
    (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6),
    (7, 8), (8, 9), (9, 7), (10, 11), (11, 12), (12, 10),
    (0, 13), (13, 14), (14, 15), (14, 16), (13, 9), (13, 10),
    (17, 18), (18, 19), (19, 20), (20, 17), (17, 21), (21, 22),
    (22, 19), (14, 18), (0, 23), (0, 24), (23, 25), (24, 25),
]


def draw_panel_a(ax):
    panel(ax, "a", "当前 Android 部署流程 / Deployed mobile pipeline", "19.68M parameters · FP32 PTL 79.09 MB")
    y, h = 0.30, 0.38
    specs = [
        (0.025, 0.105, "Holistic77", "Joints\n[B,3,T,77,1]", GOLD_LIGHT, GOLD),
        (0.16, 0.13, "端内派生", "Bone = child - parent\nMotion = x(t) - x(t-1)", TEAL_LIGHT, TEAL),
        (0.33, 0.19, "3 × 四部位 ST-GCN", "Joint · Bone · Motion\n每流 4.56M params", BLUE_LIGHT, BLUE),
        (0.56, 0.105, "Concat", "[B,ceil(T/4),768]", NEUTRAL, MUTED),
        (0.705, 0.13, "Temporal Adapter", "Conv1D k=5, s=1\n768 → 1024 · 3.94M", LILAC_LIGHT, LILAC),
        (0.875, 0.10, "CTC Head", "Linear 1024 → 2005\n2.06M params", RED_LIGHT, RED),
    ]
    boxes = []
    for x, w, title, detail, fc, ec in specs:
        boxes.append(box(ax, x, y, w, h, title, detail, fc=fc, ec=ec, lw=1.2, title_size=8.7, detail_size=6.8))
    for left, right in zip(specs[:-1], specs[1:]):
        arrow(ax, (left[0] + left[1] + 0.006, y + h / 2), (right[0] - 0.008, y + h / 2), color=BLUE_DARK, lw=1.35)
    ax.text(0.515, 0.18, "ST-GCN blocks 5 & 8 perform temporal stride-2 downsampling", color=BLUE_DARK, fontsize=7.1, ha="center")
    ax.text(0.94, 0.18, "CTC prefix beam → gloss sequence", color=RED, fontsize=7.1, ha="center", fontweight="bold")
    ax.text(0.50, 0.08, "Shape audit: T=96 → T′=24; output logits [1,24,2005]", color=MUTED, fontsize=7.8, ha="center")


def draw_panel_b(ax):
    panel(ax, "b", "单流内部：四部位残差融合 / One-stream four-part fusion")

    # Topology sketches.
    graph_y = 0.66
    draw_graph(ax, (0.105, graph_y), 0.052, BODY_POS, BODY_EDGES, GOLD)
    draw_graph(ax, (0.30, graph_y), 0.048, HAND_POS, HAND_EDGES, BLUE)
    draw_graph(ax, (0.46, graph_y), 0.048, HAND_POS, HAND_EDGES, BLUE)
    draw_graph(ax, (0.655, graph_y), 0.050, FACE_POS, FACE_EDGES, TEAL)

    labels = [
        (0.105, "Body · 9"),
        (0.30, "Left hand · 21"),
        (0.46, "Right hand · 21"),
        (0.655, "Face · 26"),
    ]
    for x, label in labels:
        ax.text(x, 0.49, label, ha="center", va="center", fontsize=7.8, color=INK, fontweight="bold")

    # Encoder boxes and shared-hand treatment.
    box(ax, 0.035, 0.245, 0.14, 0.16, "Body ST-GCN-Lite", "8×4 · 16×3 · 32→64→256", fc=GOLD_LIGHT, ec=GOLD, title_size=7.4, detail_size=6.1)
    box(ax, 0.225, 0.245, 0.31, 0.16, "Shared Hand ST-GCN", "L/R batch concat → shared weights → split\n64×4 · 128×3 · 256×3", fc=BLUE_LIGHT, ec=BLUE, title_size=7.7, detail_size=6.0)
    box(ax, 0.585, 0.245, 0.14, 0.16, "Face ST-GCN-Lite", "8×4 · 16×3 · 32→64→256", fc=TEAL_LIGHT, ec=TEAL, title_size=7.4, detail_size=6.1)

    for x0, x1 in [(0.105, 0.105), (0.30, 0.30), (0.46, 0.46), (0.655, 0.655)]:
        arrow(ax, (x0, 0.47), (x1, 0.415), color=MUTED, lw=1.0)

    # Fusion block.
    box(
        ax,
        0.765,
        0.22,
        0.205,
        0.36,
        "Residual fusion",
        "0.5(L + R)\n+ 0.2[tanh(gb)B + tanh(gf)F]\n\nOutput [B,ceil(T/4),256]",
        fc=GREEN_LIGHT,
        ec=GREEN,
        title_size=8.4,
        detail_size=7.0,
        lw=1.3,
    )
    for start in [(0.175, 0.325), (0.535, 0.325), (0.725, 0.325)]:
        arrow(ax, start, (0.755, 0.40), color=GREEN, lw=1.15)

    ax.text(0.055, 0.12, "× 3 modalities", color=BLUE_DARK, fontsize=8.0, fontweight="bold")
    ax.text(0.21, 0.12, "Joint stream", color=BLUE_DARK, fontsize=7.5)
    ax.text(0.36, 0.12, "Bone stream", color=BLUE_DARK, fontsize=7.5)
    ax.text(0.51, 0.12, "Motion stream", color=BLUE_DARK, fontsize=7.5)
    ax.text(0.73, 0.10, "α = 0.2 is fixed by the deployment contract", color=MUTED, fontsize=6.9, ha="center")


def small_stage(ax, x, y, w, h, label, fc, ec, text_color=INK):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.004,rounding_size=0.008",
            fc=fc, ec=ec, lw=0.75,
        )
    )
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=5.8, color=text_color, fontweight="bold")


def draw_panel_c(ax):
    panel(ax, "c", "ST-GCN 分支与单元 / Branch schedule and unit")

    # Channel schedules.
    start_x, w, gap = 0.16, 0.068, 0.010
    ax.text(0.035, 0.785, "Data BN →", color=MUTED, fontsize=6.3, fontweight="bold", va="center")
    for i in range(10):
        x = start_x + i * (w + gap)
        ax.text(x + w / 2, 0.785, str(i + 1), ha="center", va="center", fontsize=6.5, color=MUTED)

    hand = [64, 64, 64, 64, 128, 128, 128, 256, 256, 256]
    aux = [8, 8, 8, 8, 16, 16, 16, 32, 64, 256]
    ax.text(0.035, 0.695, "Hand", color=BLUE_DARK, fontsize=7.4, fontweight="bold", va="center")
    ax.text(0.035, 0.605, "Body/Face", color=TEAL, fontsize=7.4, fontweight="bold", va="center")
    for i, (hc, ac) in enumerate(zip(hand, aux)):
        x = start_x + i * (w + gap)
        small_stage(ax, x, 0.655, w, 0.075, str(hc), BLUE_LIGHT, BLUE)
        small_stage(ax, x, 0.565, w, 0.075, str(ac), TEAL_LIGHT, TEAL)
        if i in (4, 7):
            ax.text(x + w / 2, 0.535, "s=2", ha="center", va="top", fontsize=5.6, color=RED, fontweight="bold")
    ax.text(0.50, 0.485, "Temporal resolution: T → ceil(T/2) → ceil(T/4)", color=MUTED, fontsize=7.0, ha="center")

    # One-unit microarchitecture.
    ax.text(0.035, 0.42, "One ST-GCN unit", color=INK, fontsize=8.1, fontweight="bold")
    unit_y, unit_h = 0.19, 0.145
    unit_specs = [
        (0.035, 0.11, "Input", "[N,C,T,V]", NEUTRAL, MUTED),
        (0.195, 0.17, "Spatial GCN", "A * importance", BLUE_LIGHT, BLUE),
        (0.415, 0.17, "Temporal Conv", "kernel 9×1 · stride s", TEAL_LIGHT, TEAL),
        (0.645, 0.10, "+", "residual", GOLD_LIGHT, GOLD),
        (0.795, 0.13, "ReLU", "output", GREEN_LIGHT, GREEN),
    ]
    for x, bw, title, detail, fc, ec in unit_specs:
        box(ax, x, unit_y, bw, unit_h, title, detail, fc=fc, ec=ec, title_size=7.2, detail_size=5.8, lw=1.0)
    for left, right in zip(unit_specs[:-1], unit_specs[1:]):
        arrow(ax, (left[0] + left[1] + 0.006, unit_y + unit_h / 2), (right[0] - 0.008, unit_y + unit_h / 2), color=MUTED, lw=1.0)
    # Residual route above the main path.
    arrow(ax, (0.09, unit_y + unit_h + 0.015), (0.695, unit_y + unit_h + 0.015), color=GOLD, lw=1.1, rad=-0.20)
    ax.text(0.40, 0.37, "identity or 1×1 projection", color=GOLD, fontsize=6.2, ha="center")
    ax.text(0.50, 0.085, "Node average pooling after Block 10 → sequence feature [B,T′,256]", color=MUTED, fontsize=7.0, ha="center")


def audit_deployed_model():
    """Fail early if the diagram no longer matches the current deployment graph."""
    import torch

    from scripts.deploy.export_for_android import (
        _build_model,
        derive_holistic_bones,
        derive_motion,
    )
    from src.student_model.architecture.four_part_stgcn import FourPartStreamSTGCN

    model = _build_model().eval()
    count = lambda module: sum(parameter.numel() for parameter in module.parameters())
    assert count(model) == 19_684_769
    assert count(model.encoder) == 13_694_412
    assert count(model.temporal_adapter) == 3_935_232
    assert count(model.ctc_head) == 2_055_125
    streams = [module for module in model.modules() if isinstance(module, FourPartStreamSTGCN)]
    assert len(streams) == 3
    assert all(stream.residual_scale == 0.2 for stream in streams)
    example = torch.zeros(1, 3, 96, 77, 1)
    with torch.inference_mode():
        result = model(example, derive_holistic_bones(example), derive_motion(example))
    assert tuple(result["encoder_feat"].shape) == (1, 24, 768)
    assert tuple(result["adapted_feat"].shape) == (1, 24, 1024)
    assert tuple(result["ctc_logits"].shape) == (1, 24, 2005)


def main():
    audit_deployed_model()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(16, 9), facecolor=BG)

    # Header.
    fig.text(0.035, 0.962, "LIGHTWEIGHT-SRT · CSL-DAILY", color=GOLD, fontsize=10.5, fontweight="bold", va="top")
    fig.text(0.035, 0.918, "当前部署 ST-GCN 模型架构", color=INK, fontsize=24, fontweight="bold", va="top")
    fig.text(
        0.035,
        0.865,
        "Holistic77 input · joint/bone/motion streams · four-part residual fusion · CTC decoding",
        color=MUTED,
        fontsize=10.5,
        va="top",
    )
    fig.lines.append(plt.Line2D([0.035, 0.965], [0.84, 0.84], transform=fig.transFigure, color=GRID, lw=1.0))

    ax_a = fig.add_axes([0.035, 0.555, 0.93, 0.255])
    ax_b = fig.add_axes([0.035, 0.095, 0.57, 0.425])
    ax_c = fig.add_axes([0.625, 0.095, 0.34, 0.425])
    draw_panel_a(ax_a)
    draw_panel_b(ax_b)
    draw_panel_c(ax_c)

    fig.text(
        0.035,
        0.048,
        "Current deployed graph: legacy stride-1 temporal adapter; MPHF-Lite, residual multiscale adapter and translation decoder are not included.",
        color=MUTED,
        fontsize=7.8,
        va="center",
    )
    fig.text(0.965, 0.048, "Architecture audited with T=96 runtime probe", color=GOLD, fontsize=7.8, ha="right", va="center")

    fig.savefig(OUT_STEM.with_suffix(".svg"), facecolor=BG)
    fig.savefig(OUT_STEM.with_suffix(".pdf"), facecolor=BG)
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=240, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    main()
