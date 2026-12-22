"""Demo: recognise one coloured scan end to end and show how much the gate trusts each sensor.

scan -> 10 depth views + 10 colour views (same viewpoints) -> frozen CLIP -> scores per branch
     -> reliability signals -> gate weight w for depth (1 - w for colour) -> fused answer

Examples (from practical/, after the data setup in SETUP.md):
  ../project/.venv/Scripts/python.exe demo/demo.py --case typical_then_low_light   # clean, then dark camera
  ../project/.venv/Scripts/python.exe demo/demo.py --case conflict_failure         # a known failure
  ../project/.venv/Scripts/python.exe demo/demo.py --index 12 --condition depth_noise:3
  ../project/.venv/Scripts/python.exe demo/demo.py --npz my_scan.npz               # xyz [P,3], rgb [P,3] in 0..1
Add --cpu to run without an NVIDIA GPU: about 4 s per scan on the author's laptop, same final answers in the three
cases, small differences in the numbers. Writes demo/out/<name>.png (or --out DIR) and prints the result.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT))
from src import corruptions  # noqa: E402
from src import gate as G  # noqa: E402
from src.encoder import COLOUR_TEMPLATE, DEPTH_TEMPLATE, Clip, class_prompts  # noqa: E402
from src.render import Renderer, to_numpy_images  # noqa: E402

C_DEPTH, C_COLOUR, C_GATE, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#1f1f1f", "#6b6b6b", "#e6e6e6"
SHOW_VIEWS = (0, 3, 6)
DEVICE_NOTE = "the first call includes GPU warm-up"


def use_cpu():
    """The project code calls .cuda(); on a machine without a working NVIDIA GPU, keep every tensor on the CPU."""
    global DEVICE_NOTE
    DEVICE_NOTE = "on the CPU, no GPU"
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.cuda = lambda self, *a, **k: self


class Pipeline:
    def __init__(self):
        self.gate, z = G.load_gate(ROOT / "models/gate_seed0.npz")
        self.t_d, self.t_c = float(z["t_d"]), float(z["t_c"])
        self.classes = [str(c) for c in z["classes"]]
        self.clip = Clip()
        if "CPU" in DEVICE_NOTE:
            self.clip.model.float(); self.clip.dtype = torch.float32  # half precision is very slow on a CPU
        self.r = Renderer()
        self.td = self.clip.texts(class_prompts(self.classes, DEPTH_TEMPLATE)).cpu().numpy()
        self.tc = self.clip.texts(class_prompts(self.classes, COLOUR_TEMPLATE)).cpu().numpy()

    def run(self, xyz, rgb, colour_xyz=None, colour_rgb=None, camera_on=True):
        """xyz/rgb: the scan (after any corruption). colour_*: optional different source for the colour views."""
        t0 = time.perf_counter()
        cx = xyz if colour_xyz is None else colour_xyz
        cc = rgb if colour_rgb is None else colour_rgb
        dimg = self.r.depth(torch.from_numpy(xyz[None].astype(np.float32)))
        cimg = self.r.colour(torch.from_numpy(cx[None].astype(np.float32)), torch.from_numpy(cc[None].astype(np.float32)))
        fd = self.clip.images(dimg, normalise=False).cpu().numpy().astype(np.float16)[None]
        fc = self.clip.images(cimg, normalise=True).cpu().numpy().astype(np.float16)[None]
        cos_d, cos_c = G.per_view_cos(fd, self.td), G.per_view_cos(fc, self.tc)
        ld, lc = G.branch_logits_from_views(cos_d), G.branch_logits_from_views(cos_c)
        lpd, lpc = G.log_softmax(ld, self.t_d), G.log_softmax(lc, self.t_c)
        sd, sc = G.signals(fd, cos_d, lpd, ld, self.t_d), G.signals(fc, cos_c, lpc, lc, self.t_c)
        st = G.colour_stats(cc[None])
        x = G.gate_inputs(sd, sc, lpd, lpc, st)
        w = float(self.gate.weight(x, np.array([camera_on]))[0])
        lpf = G.fuse(lpd, lpc, np.array([w]))
        if not camera_on:
            lpc = np.full_like(lpc, -np.log(lpc.shape[1]))
        ms = 1000 * (time.perf_counter() - t0)
        return {"w": w, "camera_on": camera_on, "p_depth": np.exp(lpd[0]), "p_colour": np.exp(lpc[0]), "p_fused": np.exp(lpf[0] - np.logaddexp.reduce(lpf[0])),
                "depth_img": to_numpy_images(dimg), "colour_img": to_numpy_images(cimg), "ms": ms,
                "signals": {"depth_maxp": float(sd["maxp"][0]), "colour_maxp": float(sc["maxp"][0]),
                            "branches_agree": bool(lpd.argmax() == lpc.argmax()), "brightness": float(st["brightness"][0])}}


def panel(ax_img, ax_bar, res, classes, title, true=None):
    for j, v in enumerate(SHOW_VIEWS):
        ax_img[0, j].imshow(res["depth_img"][v])
        ax_img[1, j].imshow(res["colour_img"][v] if res["camera_on"] else np.ones_like(res["colour_img"][v]))
    if not res["camera_on"]:
        ax_img[1, 1].text(112, 112, "camera off", ha="center", va="center", color=INK2, fontsize=8)
    for a in ax_img.ravel():
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    ax_img[0, 0].set_ylabel("depth", color=INK); ax_img[1, 0].set_ylabel("colour", color=INK)
    ax_img[0, 0].set_title(title, loc="left", fontsize=9, color=INK)
    top = np.argsort(-res["p_fused"])[:5]
    yy = np.arange(len(top))[::-1]
    for off, key, col, lab in ((0.27, "p_depth", C_DEPTH, "depth"), (0.0, "p_colour", C_COLOUR, "colour"), (-0.27, "p_fused", C_GATE, "fused")):
        if key == "p_colour" and not res["camera_on"]:
            continue
        ax_bar.barh(yy + off, [res[key][k] for k in top], height=0.25, color=col, label=lab)
    ax_bar.set_yticks(yy, [classes[k] + (" ✓" if true is not None and k == true else "") for k in top])
    ax_bar.set_xlim(0, 1); ax_bar.grid(axis="x", color=GRID, lw=0.6); ax_bar.set_axisbelow(True)
    ax_bar.spines[["top", "right"]].set_visible(False)
    ax_bar.set_xlabel("probability (top 5 fused classes)", color=INK2, fontsize=7)
    ax_bar.set_title(f"gate: depth {res['w']:.2f} · colour {1 - res['w']:.2f}", fontsize=9, color=INK, loc="left")
    ax_bar.legend(frameon=False, fontsize=7, loc="lower right")


def describe(res, classes, true=None):
    f = lambda p: f"{classes[int(np.argmax(p))]} ({np.max(p):.2f})"  # noqa: E731
    col = f(res['p_colour']) if res["camera_on"] else "- (camera off: depth only)"
    s = (f"  depth says  {f(res['p_depth'])}\n  colour says {col}\n"
         f"  gate weight: depth {res['w']:.2f}, colour {1 - res['w']:.2f}\n  fused:      {f(res['p_fused'])}")
    if true is not None:
        s += f"   [true: {classes[true]} -> {'RIGHT' if int(np.argmax(res['p_fused'])) == true else 'WRONG'}]"
    return s + f"\n  time {res['ms']:.0f} ms (render + CLIP + gate, one object; {DEVICE_NOTE})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["typical_then_low_light", "colour_rescues_depth", "conflict_failure"])
    ap.add_argument("--index", type=int, help="row of the test split")
    ap.add_argument("--condition", nargs="*", default=["clean:0"], help="e.g. clean:0 low_light:3 depth_noise:2")
    ap.add_argument("--npz", help="your own scan: xyz [P,3] and rgb [P,3] in 0..1")
    ap.add_argument("--cpu", action="store_true", help="run on the CPU (no NVIDIA GPU needed)")
    ap.add_argument("--out", default=str(ROOT / "demo/out"), help="folder for the picture")
    a = ap.parse_args()
    if a.cpu:
        use_cpu()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline()
    runs = []  # (title, result, true)
    if a.npz:
        z = np.load(a.npz)
        rng = np.random.default_rng(0)
        idx = rng.choice(len(z["xyz"]), 2048, replace=len(z["xyz"]) < 2048)
        runs.append((Path(a.npz).stem, pipe.run(z["xyz"][idx].astype(np.float32), z["rgb"][idx].astype(np.float32)), None))
        name = Path(a.npz).stem
    else:
        from src import data
        obj = data.load("test")
        conds, colour_from = a.condition, None
        if a.case:
            cases = json.loads((ROOT / "demo/cases.json").read_text())["cases"]
            c = cases[a.case]
            if a.case == "typical_then_low_light":
                a.index, conds = c, ["clean:0", "low_light:3"]
            elif a.case == "colour_rescues_depth":
                a.index, conds = c, ["clean:0", "colour_missing:0"]
            else:
                a.index, conds, colour_from = c["index"], ["clean:0", "conflict:0"], c["colour_from"]
        k = a.index
        name = a.case or f"test{k}"
        for spec in conds:
            n, lv = spec.split(":")
            lv = int(lv)
            kw = {}
            if n in ("clean", "colour_missing", "conflict"):
                x, c_ = obj.xyz[k], obj.rgb[k]
                if n == "conflict":
                    kw = {"colour_xyz": obj.xyz[colour_from], "colour_rgb": obj.rgb[colour_from]}
                if n == "colour_missing":
                    kw = {"camera_on": False}
            else:
                x, c_ = corruptions.apply(n, max(lv, 1), obj.xyz[k], obj.rgb[k], int(obj.index[k]), 0)
            label = {"clean": "clean scan", "colour_missing": "camera off", "conflict": "colour from another object"}.get(n, f"{n.replace('_', ' ')} level {lv}")
            runs.append((f"{obj.classes[obj.label[k]]} · {label}", pipe.run(x, c_, **kw), int(obj.label[k])))
    fig = plt.figure(figsize=(8.2, 2.9 * len(runs)))
    gs = fig.add_gridspec(2 * len(runs) + len(runs) - 1, 5, width_ratios=[1, 1, 1, 0.55, 1.9], wspace=0.08,
                          height_ratios=sum(([1, 1, 0.45] for _ in runs), [])[:-1])
    for i, (title, res, true) in enumerate(runs):
        r0 = 3 * i
        ax_img = np.array([[fig.add_subplot(gs[r0 + r, j]) for j in range(3)] for r in range(2)])
        panel(ax_img, fig.add_subplot(gs[r0:r0 + 2, 4]), res, pipe.classes, title, true)
        print(f"\n{title}\n" + describe(res, pipe.classes, true))
    p = out / f"{name}.png"
    fig.savefig(p, dpi=160, bbox_inches="tight"); plt.close(fig)
    print("\nsaved", p)


if __name__ == "__main__":
    main()
