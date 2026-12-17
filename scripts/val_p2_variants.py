"""P2 follow-up on VALIDATION: which gate variant transfers best to unseen classes (train classes 0-7, eval 8-14)?
Variants: MLP (hidden 32, the selected one), logistic (hidden 0), and each with all signals or confidence only.
Outputs results/val/p2_variants.json. Usage: ../project/.venv/Scripts/python.exe scripts/val_p2_variants.py
"""
import json, sys
from pathlib import Path
import h5py, numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from run_val import SEEN, UNSEEN, Split
from src import gate as G
from src.encoder import COLOUR_TEMPLATE, DEPTH_TEMPLATE, Clip, class_prompts

h = h5py.File(ROOT / "data/processed/scanobjectnn_rgb.h5", "r")
classes = [c.decode() for c in h["class_names"][:]]
clip = Clip()
td = clip.texts(class_prompts(classes, DEPTH_TEMPLATE)).cpu().numpy()
tc = clip.texts(class_prompts(classes, COLOUR_TEMPLATE)).cpu().numpy()
del clip
TR = Split("train", td, tc); VA = Split("val", td, tc, TR.t_d, TR.t_c)
trm, vam = np.isin(TR.y, np.arange(8)), np.isin(VA.y, np.arange(8, 15))
out = {}
for hidden in (32, 0):
    for gname, groups in (("all", G.GROUPS), ("conf", ("conf",))):
        x = np.concatenate([TR.x(s, groups)[trm] for s in SEEN]); ld = np.concatenate([TR.c[s]["lpd"][trm] for s in SEEN])
        lc = np.concatenate([TR.c[s]["lpc"][trm] for s in SEEN]); av = np.concatenate([TR.c[s]["avail"][trm] for s in SEEN])
        y = np.concatenate([TR.y[trm] for _ in SEEN])
        res = {"seen": [], "unseen": []}
        for seed in range(5):
            g = G.train_gate(x[av], ld[av], lc[av], y[av], hidden=hidden, l2=1e-4, seed=seed)
            for k, specs in (("seen", SEEN), ("unseen", UNSEEN)):
                res[k].append(float(np.mean([(G.fuse(VA.c[s]["lpd"], VA.c[s]["lpc"], g.weight(VA.x(s, groups), VA.c[s]["avail"])).argmax(1) == VA.y)[vam].mean() for s in specs])))
        out[f"hidden{hidden}_{gname}"] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in res.items()}
        print(f"hidden{hidden}_{gname}", out[f"hidden{hidden}_{gname}"], flush=True)
(ROOT / "results/val/p2_variants.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
