"""Export the FROZEN gate (seed 0, hyperparameters from results/val/selection.json, trained on training objects
under the SEEN conditions, exactly as in run_test.py / analyse_test.py) for the demo, and pick demo cases.

Outputs models/gate_seed0.npz (737 numbers + normalisation + temperatures + class names) and demo/cases.json.
Demo cases are picked from the TEST split after the freeze, for illustration only (no choice depends on them).
Usage (from practical/): ../project/.venv/Scripts/python.exe scripts/export_gate.py
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from run_val import SEEN, Split, partner  # noqa: E402
from src import data  # noqa: E402
from src import gate as G  # noqa: E402
from src.encoder import COLOUR_TEMPLATE, DEPTH_TEMPLATE, Clip, class_prompts  # noqa: E402

sel = json.loads((ROOT / "results/val/selection.json").read_text())
hid, l2 = sel["gate"]["chosen"]["hidden"], sel["gate"]["chosen"]["l2"]
h = h5py.File(ROOT / "data/processed/scanobjectnn_rgb.h5", "r")
classes = [c.decode() for c in h["class_names"][:]]
clip = Clip()
td = clip.texts(class_prompts(classes, DEPTH_TEMPLATE)).cpu().numpy()
tc = clip.texts(class_prompts(classes, COLOUR_TEMPLATE)).cpu().numpy()
del clip
TR = Split("train", td, tc)
x = np.concatenate([TR.x(s) for s in SEEN]); av = np.concatenate([TR.c[s]["avail"] for s in SEEN])
g = G.train_gate(x[av], np.concatenate([TR.c[s]["lpd"] for s in SEEN])[av], np.concatenate([TR.c[s]["lpc"] for s in SEEN])[av],
                 np.concatenate([TR.y] * len(SEEN))[av], hidden=hid, l2=l2, seed=0)
G.save_gate(ROOT / "models/gate_seed0.npz", g, t_d=TR.t_d, t_c=TR.t_c, classes=np.array(classes),
            groups=np.array(G.GROUPS), seed=0, hidden=hid, l2=l2)
del TR
z = G.load_gate(ROOT / "models/gate_seed0.npz")[1]
TE = Split("test", td, tc, float(z["t_d"]), float(z["t_c"]))
y, files = TE.y, data.load("test").file
W = {s: g.weight(TE.x(s), TE.c[s]["avail"]) for s in ("clean:0", "low_light:3", "conflict:0")}
pred = {s: G.fuse(TE.c[s]["lpd"], TE.c[s]["lpc"], W[s]).argmax(1) for s in W}
pd = {s: TE.c[s]["lpd"].argmax(1) for s in W}; pc = {s: TE.c[s]["lpc"].argmax(1) for s in W}
part = partner(y)
cases = {}
# 1 typical: clean, both branches right, gate right; same object under low light 3: colour wrong, gate moves to depth, still right
m = (pd["clean:0"] == y) & (pc["clean:0"] == y) & (pred["clean:0"] == y) & (pc["low_light:3"] != y) & (pred["low_light:3"] == y) & (W["low_light:3"] > 0.8)
cases["typical_then_low_light"] = int(np.flatnonzero(m)[0]) if m.any() else None
# 2 colour rescues depth on a clean scan
m = (pd["clean:0"] != y) & (pc["clean:0"] == y) & (pred["clean:0"] == y) & (W["clean:0"] < 0.2)
cases["colour_rescues_depth"] = int(np.flatnonzero(m)[0]) if m.any() else None
# 3 failure: conflicting colour, depth right, gate follows the wrong colour
m = (pd["conflict:0"] == y) & (pred["conflict:0"] == y[part]) & (W["conflict:0"] < 0.2)
k = int(np.flatnonzero(m)[0]) if m.any() else None
cases["conflict_failure"] = {"index": k, "colour_from": int(part[k])} if k is not None else None
info = {"cases": cases, "files": {n: files[v if isinstance(v, int) else v["index"]] for n, v in cases.items() if v is not None},
        "expected_depth_weight": {"typical_then_low_light": {"clean:0": float(W["clean:0"][cases["typical_then_low_light"]]),
                                                             "low_light:3": float(W["low_light:3"][cases["typical_then_low_light"]])}},
        "note": "indices are rows of the test split (src.data.load('test')); picked after the freeze, illustration only"}
(ROOT / "demo/cases.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print(json.dumps(info, indent=2))
