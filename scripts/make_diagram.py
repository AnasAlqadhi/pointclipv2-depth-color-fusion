"""Architecture / data-flow diagram for the report (T39). Output report/figures/architecture.png
Usage (from practical/): ../project/.venv/Scripts/python.exe scripts/make_diagram.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
C_DEPTH, C_COLOUR, C_GATE, INK, INK2 = "#257de0", "#f47230", "#00b894", "#1f1f1f", "#6b6b6b"
FROZEN, TRAINED = "#f2f2f2", "#e3f7f1"

fig, ax = plt.subplots(figsize=(12.5, 4.8))
ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")


def box(x, y, w, h, text, edge=INK2, fill="white", bold=False, size=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fill, ec=edge, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, weight="bold" if bold else None)


def arrow(x0, y0, x1, y1, col=INK2, style="-|>"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=9, color=col, lw=1.1))


# input
box(0.5, 17, 11, 10, "coloured scan\n2,048 points\nxyz + RGB", bold=True)
# projections
box(15, 29, 15, 9, "depth projection\n(PointCLIP V2,\nunchanged) 10 views", edge=C_DEPTH)
box(15, 6, 15, 9, "colour projection\n(ours: same 10 views,\npixel-aligned)", edge=C_COLOUR)
arrow(11.8, 24, 14.8, 32); arrow(11.8, 20, 14.8, 11)
# CLIP image encoder (frozen)
box(34, 29, 14, 9, "CLIP ViT-B/16\nimage encoder\n(frozen)", fill=FROZEN, edge=C_DEPTH)
box(34, 6, 14, 9, "CLIP ViT-B/16\nimage encoder\n(frozen)", fill=FROZEN, edge=C_COLOUR)
arrow(30.3, 33.5, 33.8, 33.5, C_DEPTH); arrow(30.3, 10.5, 33.8, 10.5, C_COLOUR)
# text
box(34, 18, 14, 7, "CLIP text encoder (frozen)\n\"a depth map of a {}.\"\n\"a photo of a {}.\"", fill=FROZEN, size=6)
# branch scores
box(52, 29, 13, 9, "depth scores\n15 classes\n(cosine, 10 views)", edge=C_DEPTH)
box(52, 6, 13, 9, "colour scores\n15 classes\n(cosine, 10 views)", edge=C_COLOUR)
arrow(48.3, 33.5, 51.8, 33.5, C_DEPTH); arrow(48.3, 10.5, 51.8, 10.5, C_COLOUR)
arrow(48.3, 23, 51.8, 30, INK2); arrow(48.3, 20, 51.8, 13, INK2)
# signals
box(52, 17.5, 13, 8, "reliability signals (21)\nconfidence · view agreement\ncross-branch · colour stats", size=6)
arrow(58.5, 28.8, 58.5, 25.9); arrow(58.5, 15.2, 58.5, 17.3)
# gate
box(69, 17, 11, 9, "gate\nsmall MLP\n(737 weights)\n→ w for depth", fill=TRAINED, edge=C_GATE, size=7)
arrow(65.3, 21.5, 68.8, 21.5, C_GATE)
ax.text(74.5, 14.2, "camera off → w = 1", ha="center", fontsize=6.5, color=INK2, style="italic")
# fusion
box(84, 17, 15, 9, "fused:\nw·log p(depth)\n+ (1−w)·log p(colour)\n→ class name", size=6.8)
arrow(80.3, 21.5, 83.8, 21.5, C_GATE)
arrow(65.3, 34, 91.5, 26.3, C_DEPTH); arrow(65.3, 9, 91.5, 16.7, C_COLOUR)
# legend
ax.text(0.5, 2.5, "grey fill = frozen (not trained)   ·   green fill = the only trained part (trained on training objects with"
        " seen failures only)   ·   blue = geometry   ·   orange = appearance", fontsize=6.5, color=INK2)
out = ROOT / "report/figures"; out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "architecture.png", dpi=220, bbox_inches="tight")
print(out / "architecture.png")
