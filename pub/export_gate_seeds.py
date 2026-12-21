"""Export frozen gates for seeds 1-4, exactly as scripts/export_gate.py exports seed 0 (same training split, SEEN
conditions, hyperparameters from results/val/selection.json, temperatures fitted on the training split).

Uses the TRAINING split only (no validation choice, no test data). Seed 0 is retrained as a check and must match
models/gate_seed0.npz; it is not overwritten. Output: models/gate_seed{1..4}.npz. Needs the CLIP text model (~1 GB).
Usage (from practical/): ../project/.venv/Scripts/python.exe pub/export_gate_seeds.py
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from pub import guard  # noqa: E402

guard.require(1.5, "export gate seeds")
guard.low_priority()
from run_val import SEEN, Split  # noqa: E402
from src import gate as G  # noqa: E402
from src.encoder import COLOUR_TEMPLATE, DEPTH_TEMPLATE, Clip, class_prompts  # noqa: E402

sel = json.loads((ROOT / "results/val/selection.json").read_text())
hid, l2 = sel["gate"]["chosen"]["hidden"], sel["gate"]["chosen"]["l2"]
with h5py.File(ROOT / "data/processed/scanobjectnn_rgb.h5", "r") as h:
    classes = [c.decode() for c in h["class_names"][:]]
clip = Clip()
td = clip.texts(class_prompts(classes, DEPTH_TEMPLATE)).cpu().numpy()
tc = clip.texts(class_prompts(classes, COLOUR_TEMPLATE)).cpu().numpy()
del clip
TR = Split("train", td, tc)
x = np.concatenate([TR.x(s) for s in SEEN]); av = np.concatenate([TR.c[s]["avail"] for s in SEEN])
ld = np.concatenate([TR.c[s]["lpd"] for s in SEEN])[av]
lc = np.concatenate([TR.c[s]["lpc"] for s in SEEN])[av]
y = np.concatenate([TR.y] * len(SEEN))[av]
ref, z0 = G.load_gate(ROOT / "models/gate_seed0.npz")
assert abs(float(z0["t_d"]) - TR.t_d) < 1e-6 and abs(float(z0["t_c"]) - TR.t_c) < 1e-6, "temperatures differ"
for seed in range(5):
    g = G.train_gate(x[av], ld, lc, y, hidden=hid, l2=l2, seed=seed)
    if seed == 0:
        d = max(float(np.abs(a.detach().numpy() - b.detach().numpy()).max())
                for a, b in zip(g.model.state_dict().values(), ref.model.state_dict().values()))
        print(f"seed 0 retrained vs models/gate_seed0.npz: max weight difference {d:.2e}")
        assert d < 1e-4, "seed 0 does not reproduce the frozen gate"
        continue
    G.save_gate(ROOT / f"models/gate_seed{seed}.npz", g, t_d=TR.t_d, t_c=TR.t_c, classes=np.array(classes),
                groups=np.array(G.GROUPS), seed=seed, hidden=hid, l2=l2)
    print(f"saved models/gate_seed{seed}.npz")
