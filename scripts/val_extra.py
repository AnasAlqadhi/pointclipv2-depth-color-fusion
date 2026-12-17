"""Validation extras (publication track P2, P3). Uses training objects for fitting, validation for reporting.

P3  paired comparison of the gate (all signals) vs the learned confidence-only gate (QMF-like) and vs the best
    fixed weight: per-object correctness pooled over SEEN and over UNSEEN conditions, seed 0..4 majority not
    used; each seed is compared separately and the paired bootstrap is on objects x conditions.
P2  held-out classes: the gate is trained only on training objects of classes 0-7 and evaluated on validation
    objects of classes 8-14 (rule fixed before running: first half of the official class order vs second half).
    The zero-shot branches still score all 15 classes. Compared with a gate trained on all classes.

Outputs results/val/extra.json and results/val/extra.md
Usage (from practical/): ../project/.venv/Scripts/python.exe scripts/val_extra.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_val import ALL, SEEN, UNSEEN, Split  # noqa: E402
from src import gate as G  # noqa: E402
from src.encoder import COLOUR_TEMPLATE, DEPTH_TEMPLATE, Clip, class_prompts  # noqa: E402

SEL = json.loads((ROOT / "results/val/selection.json").read_text())
HID, L2 = SEL["gate"]["chosen"]["hidden"], SEL["gate"]["chosen"]["l2"]
W_FIX = SEL["fixed_weight"]["chosen"]
SEEDS = [0, 1, 2, 3, 4]


def correct(S, spec, w):
    c = S.c[spec]
    return G.fuse(c["lpd"], c["lpc"], np.where(c["avail"], w, 1.0)).argmax(1) == S.y


def boot_diff(a, b, n=10000, seed=0):
    """Paired bootstrap over items of mean(a) - mean(b); returns diff and 95% interval."""
    d = a.astype(float) - b.astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    bs = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    h = h5py.File(ROOT / "data/processed/scanobjectnn_rgb.h5", "r")
    classes = [c.decode() for c in h["class_names"][:]]
    clip = Clip()
    td = clip.texts(class_prompts(classes, DEPTH_TEMPLATE)).cpu().numpy()
    tc = clip.texts(class_prompts(classes, COLOUR_TEMPLATE)).cpu().numpy()
    del clip
    TR = Split("train", td, tc)
    VA = Split("val", td, tc, TR.t_d, TR.t_c)

    def stack(S, specs, groups, mask=None):
        m = np.ones(len(S.y), bool) if mask is None else mask
        x = np.concatenate([S.x(s, groups)[m] for s in specs])
        ld = np.concatenate([S.c[s]["lpd"][m] for s in specs])
        lc = np.concatenate([S.c[s]["lpc"][m] for s in specs])
        av = np.concatenate([S.c[s]["avail"][m] for s in specs])
        y = np.concatenate([S.y[m] for _ in specs])
        return x[av], ld[av], lc[av], y[av]

    out = {"selection_used": SEL, "p3": {}, "p2": {}}
    # ---- P3 ----
    corr = {"gate": {}, "conf_only": {}}
    for name, groups in (("gate", G.GROUPS), ("conf_only", ("conf",))):
        data = stack(TR, SEEN, groups)
        for s in SEEDS:
            g = G.train_gate(*data, hidden=HID, l2=L2, seed=s)
            corr[name][s] = {spec: correct(VA, spec, g.weight(VA.x(spec, groups), VA.c[spec]["avail"])) for spec in ALL}
    fixed = {spec: correct(VA, spec, W_FIX) for spec in ALL}
    for setname, specs in (("seen", SEEN), ("unseen", UNSEEN)):
        res = {}
        for s in SEEDS:
            a = np.concatenate([corr["gate"][s][sp] for sp in specs])
            b = np.concatenate([corr["conf_only"][s][sp] for sp in specs])
            f = np.concatenate([fixed[sp] for sp in specs])
            res[s] = {"gate_minus_confonly": boot_diff(a, b), "gate_minus_fixed": boot_diff(a, f)}
        out["p3"][setname] = res

    # ---- P2: held-out classes ----
    a_cls, b_cls = np.arange(0, 8), np.arange(8, 15)
    tr_mask = np.isin(TR.y, a_cls)
    va_mask = np.isin(VA.y, b_cls)
    p2 = {}
    for label, mask in (("gate trained on classes 0-7 only", tr_mask), ("gate trained on all classes", None)):
        data = stack(TR, SEEN, G.GROUPS, mask)
        accs = {"seen": [], "unseen": []}
        for s in SEEDS:
            g = G.train_gate(*data, hidden=HID, l2=L2, seed=s)
            for setname, specs in (("seen", SEEN), ("unseen", UNSEEN)):
                accs[setname].append(np.mean([correct(VA, sp, g.weight(VA.x(sp), VA.c[sp]["avail"]))[va_mask].mean()
                                              for sp in specs]))
        p2[label] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in accs.items()}
    for label, w in (("fixed weight", W_FIX), ("average", 0.5)):
        p2[label] = {setname: [float(np.mean([correct(VA, sp, w)[va_mask].mean() for sp in specs])), 0.0]
                     for setname, specs in (("seen", SEEN), ("unseen", UNSEEN))}
    p2["depth only"] = {setname: [float(np.mean([(VA.c[sp]["lpd"].argmax(1) == VA.y)[va_mask].mean() for sp in specs])), 0.0]
                        for setname, specs in (("seen", SEEN), ("unseen", UNSEEN))}
    out["p2"] = {"train_classes": [classes[i] for i in a_cls], "eval_classes": [classes[i] for i in b_cls],
                 "n_val_objects": int(va_mask.sum()), "results": p2}

    (ROOT / "results/val/extra.json").write_text(json.dumps(out, indent=2))
    lines = ["## P3: paired differences on validation (percentage points, 95% paired bootstrap over objects x conditions)", "",
             "| set | seed | gate − conf-only (QMF-like) | gate − fixed weight |", "|---|---|---|---|"]
    for setname, res in out["p3"].items():
        for s, r in res.items():
            f = lambda t: f"{100 * t[0]:+.1f} [{100 * t[1]:+.1f}, {100 * t[2]:+.1f}]"
            lines.append(f"| {setname} | {s} | {f(r['gate_minus_confonly'])} | {f(r['gate_minus_fixed'])} |")
    lines += ["", f"## P2: held-out classes. Evaluated on {out['p2']['n_val_objects']} validation objects of "
              f"{', '.join(out['p2']['eval_classes'])}", "", "| method | seen mean | unseen mean |", "|---|---|---|"]
    for label, r in p2.items():
        lines.append(f"| {label} | {100 * r['seen'][0]:.1f} ± {100 * r['seen'][1]:.1f} | {100 * r['unseen'][0]:.1f} ± {100 * r['unseen'][1]:.1f} |")
    (ROOT / "results/val/extra.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
