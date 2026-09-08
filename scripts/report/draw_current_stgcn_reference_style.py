"""Draw the deployed ST-GCN in the same academic three-panel style as the reference."""

from pathlib import Path
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Microsoft YaHei", "Noto Sans SC", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 8


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT_DIR = ROOT / "output" / "figures"
OUT_STEM = OUT_DIR / "current_stgcn_architecture_reference_style"

WHITE = "#FFFFFF"
PANEL_BG = "#F4F5F8"
PANEL_EDGE = "#C8CED8"
INK = "#20242A"
LINE = "#59616A"
MUTED = "#69727D"
BLUE = "#4A86C5"
BLUE_DARK = "#2E6CA9"
TEAL = "#55A4A3"
GREY = "#D4D4D4"
LAVENDER = "#7B82B5"
INPUT = "#ECEAF2"
BODY = "#D5A24B"
FACE = "#56A6A4"
RED = "#C95353"


def audit_deployed_model():
    import torch

    from scripts.deploy.export_for_android import _build_model, derive_holistic_bones, derive_motion
    from src.student_model.architecture.four_part_stgcn import FourPartStreamSTGCN

    model = _build_model().eval()
    count = lambda module: sum(parameter.numel() for parameter in module.parameters())
    assert count(model) == 19_684_769
    assert count(model.encoder) == 13_694_412
    assert count(model.temporal_adapter) == 3_935_232
    assert count(model.ctc_head) == 2_055_125
    streams = [module for module in model.modules() if isinstance(module, FourPartStreamSTGCN)]
    assert len(streams) == 3 and all(stream.residual_scale == 0.2 for stream in streams)
    sample = torch.zeros(1, 3, 96, 77, 1)
    with torch.inference_mode():
        result = model(sample, derive_holistic_bones(sample), derive_motion(sample))
    assert tuple(result["encoder_feat"].shape) == (1, 24, 768)
    assert tuple(result["adapted_feat"].shape) == (1, 24, 1024)
    assert tuple(result["ctc_logits"].shape) == (1, 24, 2005)


def setup_panel(fig, rect, label, title):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(
        Rectangle(
            (0.003, 0.003), 0.994, 0.994,
            facecolor=PANEL_BG,
            edgecolor=PANEL_EDGE,
            linewidth=0.9,
            linestyle=(0, (4, 3)),
            zorder=0,
        )
    )
    ax.text(0.008, 0.985, label, fontsize=10, fontweight="bold", color=INK, va="top")
    ax.text(0.050, 0.985, title, fontsize=9.2, fontweight="bold", color=INK, va="top")
    return ax


def node(ax, x, y, w, h, title, detail="", fill=WHITE, edge=INK, text=INK, fontsize=7.2):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.005,rounding_size=0.010",
            facecolor=fill,
            edgecolor=edge,
            linewidth=1.15,
            zorder=4,
        )
    )
    ax.text(x + w / 2, y + h * (0.60 if detail else 0.5), title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=text, zorder=5, linespacing=1.0)
    if detail:
        ax.text(x + w / 2, y + h * 0.25, detail, ha="center", va="center", fontsize=fontsize - 1.25, color=text, zorder=5, linespacing=1.0)


def arrow(ax, start, end, color=LINE, lw=1.0, rad=0.0, zorder=2):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=8,
        color=color,
        linewidth=lw,
        shrinkA=1,
        shrinkB=1,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def polyline(ax, points, color=LINE, lw=1.0, zorder=1):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, lw=lw, zorder=zorder)


def draw_panel_a(ax):
    y, h = 0.49, 0.20
    specs = [
        (0.03, 0.10, "Holistic77", "[B,3,T,77,1]", INPUT, INK, INK),
        (0.155, 0.11, "On-device", "Joint / Bone / Motion", GREY, INK, WHITE),
        (0.295, 0.17, "3 × Four-part\nST-GCN", "Body 9 · Hands 21×2 · Face 26", BLUE, INK, WHITE),
        (0.495, 0.10, "Concat", "[B,T',768]", TEAL, INK, WHITE),
        (0.625, 0.14, "Temporal Adapter", "Conv1D k=5, s=1\n768 → 1024", BLUE, INK, WHITE),
        (0.795, 0.12, "CTC Head", "Linear → 2005", LAVENDER, INK, WHITE),
    ]
    for x, w, title, detail, fill, edge, text in specs:
        node(ax, x, y, w, h, title, detail, fill=fill, edge=edge, text=text, fontsize=6.8)
    for left, right in zip(specs[:-1], specs[1:]):
        arrow(ax, (left[0] + left[1] + 0.004, y + h / 2), (right[0] - 0.006, y + h / 2))

    # Return path, matching the reference figure's lower output row.
    node(ax, 0.64, 0.17, 0.13, 0.14, "CTC Prefix Beam", "beam=10 · top-k=12", GREY, INK, WHITE, fontsize=6.5)
    node(ax, 0.45, 0.17, 0.14, 0.14, "Gloss Sequence", "variable length", WHITE, INK, INK, fontsize=6.5)
    polyline(ax, [(0.915, y + h / 2), (0.95, y + h / 2), (0.95, 0.24), (0.78, 0.24)])
    arrow(ax, (0.78, 0.24), (0.775, 0.24))
    arrow(ax, (0.635, 0.24), (0.595, 0.24))

    ax.text(0.38, 0.75, "ST-GCN blocks 5 and 8 use temporal stride 2", color=TEAL, fontsize=6.4, ha="center", fontweight="bold")
    ax.text(0.38, 0.11, "T' = ceil(T/4); runtime probe: T=96 → T'=24", color=MUTED, fontsize=6.3, ha="center")
    ax.text(0.95, 0.82, "19.68M parameters · PTL 79.09 MB", color=MUTED, fontsize=6.6, ha="right")


def draw_panel_b(ax):
    # Residual connectors first so they remain behind the nodes.
    polyline(ax, [(0.175, 0.43), (0.205, 0.43), (0.205, 0.72), (0.31, 0.72)], lw=0.9)
    polyline(ax, [(0.50, 0.72), (0.78, 0.72), (0.78, 0.43), (0.825, 0.43)], lw=0.9)

    node(ax, 0.035, 0.34, 0.14, 0.18, "Input", "X\n[N,Cin,T,V]", WHITE, INK, INK, fontsize=6.8)
    node(ax, 0.24, 0.34, 0.22, 0.18, "GCN Block", "Spatial graph conv\nA × importance", BLUE, INK, WHITE, fontsize=6.6)
    node(ax, 0.53, 0.34, 0.22, 0.18, "TCN Block", "Temporal conv\n(9,1), stride=s", TEAL, INK, WHITE, fontsize=6.6)
    node(ax, 0.31, 0.64, 0.19, 0.14, "Residual Path", "identity or 1×1 Conv", GREY, INK, WHITE, fontsize=6.2)

    for start, end in [((0.18, 0.43), (0.235, 0.43)), ((0.465, 0.43), (0.525, 0.43)), ((0.755, 0.43), (0.82, 0.43))]:
        arrow(ax, start, end)

    ax.add_patch(Circle((0.845, 0.43), 0.022, facecolor=WHITE, edgecolor=INK, linewidth=1.1, zorder=4))
    ax.text(0.845, 0.43, "+", ha="center", va="center", fontsize=7.5, color=INK, zorder=5)
    node(ax, 0.89, 0.34, 0.075, 0.18, "ReLU", "", WHITE, INK, INK, fontsize=6.6)
    arrow(ax, (0.867, 0.43), (0.885, 0.43))
    ax.text(0.50, 0.18, "Ten units per branch; temporal downsampling at units 5 and 8", fontsize=6.3, color=MUTED, ha="center")


BODY_POS = {
    0: (0.0, 1.0), 1: (-0.55, 0.55), 2: (0.55, 0.55),
    3: (-0.95, 0.05), 4: (0.95, 0.05), 5: (-1.20, -0.55),
    6: (1.20, -0.55), 7: (-0.45, -0.55), 8: (0.45, -0.55),
}
BODY_EDGES = [(0, 1), (0, 2), (1, 2), (1, 3), (3, 5), (2, 4), (4, 6), (1, 7), (2, 8), (7, 8)]

HAND_POS = {0: (0.0, -0.9)}
for finger, base_x in enumerate([-0.78, -0.38, 0.0, 0.38, 0.72]):
    start = 1 + finger * 4
    tilt = base_x * 0.30
    for level in range(4):
        HAND_POS[start + level] = (base_x + tilt * level, -0.45 + 0.47 * level - 0.05 * abs(finger - 2))
HAND_EDGES = []
for start in (1, 5, 9, 13, 17):
    HAND_EDGES.append((0, start))
    HAND_EDGES.extend((start + i, start + i + 1) for i in range(3))

FACE_POS = {}
for i in range(13):
    angle = 2 * math.pi * i / 13
    FACE_POS[i] = (0.82 * math.cos(angle), math.sin(angle))
for i, xy in enumerate([(-0.35, 0.25), (0.0, 0.05), (0.35, 0.25), (-0.45, -0.25), (-0.15, -0.42), (0.15, -0.42), (0.45, -0.25), (-0.22, 0.52), (0.22, 0.52), (0.0, -0.72), (-0.62, 0.0), (0.62, 0.0), (0.0, 0.72)], start=13):
    FACE_POS[i] = xy
FACE_EDGES = [
    (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6),
    (7, 8), (8, 9), (9, 7), (10, 11), (11, 12), (12, 10),
    (0, 13), (13, 14), (14, 15), (14, 16), (13, 9), (13, 10),
    (17, 18), (18, 19), (19, 20), (20, 17), (17, 21), (21, 22),
    (22, 19), (14, 18), (0, 23), (0, 24), (23, 25), (24, 25),
]


def graph(ax, center, scale, positions, edges, color):
    cx, cy = center
    pts = {i: (cx + scale * x, cy + scale * y) for i, (x, y) in positions.items()}
    for i, j in edges:
        ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], color="#A1A7AF", lw=0.7, zorder=1)
    for x, y in pts.values():
        ax.add_patch(Circle((x, y), 0.006, facecolor=color, edgecolor=WHITE, lw=0.35, zorder=2))


def draw_panel_c(ax):
    # Compact legend similar to the reference figure.
    legend = [(0.09, BODY, "Body (9)"), (0.31, BLUE, "Hands (21 each)"), (0.63, FACE, "Face (26)")]
    for x, color, text in legend:
        ax.add_patch(Circle((x, 0.865), 0.009, facecolor=color, edgecolor="none"))
        ax.text(x + 0.02, 0.865, text, va="center", fontsize=5.8, color=INK)

    graph(ax, (0.12, 0.61), 0.055, BODY_POS, BODY_EDGES, BODY)
    graph(ax, (0.36, 0.61), 0.045, HAND_POS, HAND_EDGES, BLUE)
    graph(ax, (0.58, 0.61), 0.045, HAND_POS, HAND_EDGES, BLUE)
    graph(ax, (0.83, 0.61), 0.050, FACE_POS, FACE_EDGES, FACE)
    for x, text in [(0.12, "Body"), (0.36, "Left hand"), (0.58, "Right hand"), (0.83, "Face")]:
        ax.text(x, 0.43, text, ha="center", fontsize=6.1, color=INK, fontweight="bold")
    ax.text(0.47, 0.375, "shared Hand ST-GCN weights", ha="center", fontsize=5.6, color=BLUE_DARK)

    # Connectors are behind the fusion box.
    for x in (0.12, 0.36, 0.58, 0.83):
        arrow(ax, (x, 0.40), (0.50, 0.30), color=LINE, lw=0.8)
    node(
        ax, 0.18, 0.13, 0.64, 0.17,
        "Four-part residual fusion",
        "H = 0.5(L + R) + 0.2[tanh(gB)B + tanh(gF)F]   →   [B,T',256]",
        fill=WHITE, edge=BLUE_DARK, text=INK, fontsize=6.5,
    )
    ax.text(0.50, 0.065, "The same structure is repeated for Joint, Bone and Motion streams", ha="center", fontsize=6.0, color=MUTED)


def main():
    audit_deployed_model()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(13.64, 10.0), facecolor=WHITE)
    ax_a = setup_panel(fig, [0.015, 0.545, 0.97, 0.435], "a", "Current Holistic77 Multi-stream ST-GCN Overall Architecture Pipeline")
    ax_b = setup_panel(fig, [0.015, 0.035, 0.44, 0.45], "b", "st_gcn Unit Internal Architecture")
    ax_c = setup_panel(fig, [0.545, 0.035, 0.44, 0.45], "c", "Holistic77 Four-part Spatial Graph Layout and Fusion")
    draw_panel_a(ax_a)
    draw_panel_b(ax_b)
    draw_panel_c(ax_c)
    fig.savefig(OUT_STEM.with_suffix(".svg"), facecolor=WHITE)
    fig.savefig(OUT_STEM.with_suffix(".pdf"), facecolor=WHITE)
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=240, facecolor=WHITE)
    plt.close(fig)


if __name__ == "__main__":
    main()
