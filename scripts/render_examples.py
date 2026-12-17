"""Render depth and colour images for a few VALIDATION objects (one per class), to check the branches by eye.

Usage (from practical/): ../project/.venv/Scripts/python.exe scripts/render_examples.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data
from src.render import Renderer, to_numpy_images

obj = data.load("val")
picks = [int(np.flatnonzero(obj.label == c)[0]) for c in range(0, 15, 2)]
r = Renderer()
pts = torch.from_numpy(obj.xyz[picks])
col = torch.from_numpy(obj.rgb[picks])
d = to_numpy_images(r.depth(pts)).reshape(len(picks), r.num_views, 224, 224, 3)
c = to_numpy_images(r.colour(pts, col)).reshape(len(picks), r.num_views, 224, 224, 3)
views = [0, 4, 8]
fig, ax = plt.subplots(len(picks), 2 * len(views), figsize=(12, 2 * len(picks)))
for i in range(len(picks)):
    for j, v in enumerate(views):
        ax[i, 2 * j].imshow(d[i, v]); ax[i, 2 * j + 1].imshow(c[i, v])
        ax[i, 2 * j].set_title(f"depth v{v}", fontsize=7); ax[i, 2 * j + 1].set_title(f"colour v{v}", fontsize=7)
    ax[i, 0].set_ylabel(obj.classes[obj.label[picks[i]]], fontsize=9)
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "results/figures/render_examples_val.png"
fig.savefig(out, dpi=90)
print(out)
