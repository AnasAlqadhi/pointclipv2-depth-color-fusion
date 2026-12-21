"""Pictures for the talk (presentation/assets/): one VALIDATION chair rendered as depth and colour views,
its coloured scan, and a bright validation object under every failure condition. No test data is used.

Usage (from practical/): ../project/.venv/Scripts/python.exe scripts/make_talk_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

if not torch.cuda.is_available():  # pictures only: the renderer calls .cuda(), so keep everything on the CPU
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.cuda = lambda self, *a, **k: self

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import corruptions, data
from src.render import Renderer, to_numpy_images

OUT = ROOT / "presentation/assets"
OUT.mkdir(parents=True, exist_ok=True)

obj = data.load("val")
bg = data.load("val", source="bg")
cls = obj.classes
chair = int(np.flatnonzero(obj.label == cls.index("chair"))[0])
other = int(np.flatnonzero(obj.label == cls.index("toilet"))[0])
r = Renderer()


def render(xyz, rgb):
    p = torch.from_numpy(np.ascontiguousarray(xyz[None]))
    c = torch.from_numpy(np.ascontiguousarray(rgb[None]))
    d = to_numpy_images(r.depth(p)).reshape(r.num_views, 224, 224, 3)
    k = to_numpy_images(r.colour(p, c)).reshape(r.num_views, 224, 224, 3)
    return d, k


def save(img, name):
    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255).astype(np.uint8) if a.max() <= 1.0 else a.astype(np.uint8)
    Image.fromarray(a).save(OUT / f"{name}.png")


# 1. all ten views of the clean chair
d, k = render(obj.xyz[chair], obj.rgb[chair])
for v in range(r.num_views):
    save(d[v], f"chair_depth_v{v}")
    save(k[v], f"chair_colour_v{v}")

# 2. the coloured scan itself (points seen from the front)
xyz, rgb = obj.xyz[chair], obj.rgb[chair]
fig = plt.figure(figsize=(4, 4), dpi=150)
ax = fig.add_axes([0, 0, 1, 1])
order = np.argsort(xyz[:, 2])
ax.scatter(xyz[order, 0], xyz[order, 1], c=rgb[order], s=6, linewidths=0)
ax.set_aspect("equal")
ax.axis("off")
fig.savefig(OUT / "chair_scan.png", transparent=True)
plt.close(fig)

# 3. a bright object (validation toilet) under each failure (level 3), view 0; its conflicting colour comes
#    from the chair. A bright object shows the colour failures clearly.
V, o = 0, other
X, C = obj.xyz[o], obj.rgb[o]
cases = {
    "clean": (X, C),
    "low_light": corruptions.apply("low_light", 3, X, C, o),
    "colour_shift": corruptions.apply("colour_shift", 3, X, C, o),
    "depth_noise": corruptions.apply("depth_noise", 3, X, C, o),
    "dropout": corruptions.apply("dropout", 3, X, C, o),
    "occlusion": corruptions.apply("occlusion", 3, X, C, o),
    "yaw": (corruptions.rotate_yaw(X, 120.0).astype(np.float32), C),
    "clutter": (bg.xyz[o], bg.rgb[o]),
}
for name, (x, c) in cases.items():
    dd, kk = render(x, c)
    save(dd[V], f"fail_{name}_depth")
    save(kk[V], f"fail_{name}_colour")
    if name == "clean":
        clean_d = dd[V]
save(clean_d, "fail_conflict_depth")
save(k[V], "fail_conflict_colour")
save(clean_d, "fail_camera_off_depth")
print("chair file:", obj.file[chair], "| strip object:", obj.file[other], "| saved to", OUT)


# camera off: there is no colour picture at all (the system knows colour is missing and uses depth only),
# so the talk shows a crossed-out camera icon instead of a render.
def camera_off_icon(path):
    from PIL import Image, ImageDraw
    k = 4
    im = Image.new("RGB", (224 * k, 224 * k), "white")
    d = ImageDraw.Draw(im)
    g, r, lw = (122, 108, 93), (217, 115, 43), 9 * k
    d.rounded_rectangle([40 * k, 78 * k, 184 * k, 170 * k], radius=16 * k, outline=g, width=lw)
    d.rounded_rectangle([82 * k, 58 * k, 130 * k, 82 * k], radius=6 * k, outline=g, width=lw)
    d.ellipse([86 * k, 98 * k, 138 * k, 150 * k], outline=g, width=lw)
    d.line([46 * k, 48 * k, 180 * k, 190 * k], fill=r, width=12 * k)
    im.resize((224, 224), Image.LANCZOS).save(path)


camera_off_icon(OUT / "fail_camera_off_colour.png")
