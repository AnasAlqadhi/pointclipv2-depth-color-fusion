"""Closed-set track on VALIDATION: a small trained linear head per branch + the reliability gate on top.

Why: the learned concatenation probe is far more accurate than zero-shot (79.6% clean val) but falls to 33% when
colour comes from another object. Question: does reliability-gated late fusion of per-branch heads keep most of the
accuracy and resist failures it never trained on, better than concatenation (early fusion)?

Leakage control: heads are trained on training objects, so their confidence on those same objects is overconfident.
The gate is therefore trained on OUT-OF-FOLD head outputs: training objects are split into 5 folds BY SCENE; for
each fold, heads are trained on the other 4 folds and applied to it. For validation, heads are trained on all
training objects. Hyperparameters are chosen on validation SEEN conditions only; unseen ones are never used.

Outputs results/val/heads_summary.json, results/val/heads_table.md
Usage (from practical/): ../project/.venv/Scripts/python.exe scripts/run_val_heads.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_val import ALL, SEEN, UNSEEN, colour_stats_for, partner  # noqa: E402
from src import data  # noqa: E402
from src import gate as G  # noqa: E402

CACHE = ROOT / "data/cache"
SEEDS = [0, 1, 2, 3, 4]
K = 15


class Feats:
    """Per-view features (float16, shared between conditions where identical) + colour stats, for one split."""

    def __init__(self, split, specs):
        self.split = split
        o = data.load(split)
        self.y, self.scene = o.label, np.array(o.scene)
        clean = np.load(CACHE / split / "clean_L0.npz")
        part = partner(self.y)
        self.d, self.c, self.st, self.avail = {}, {}, {}, {}
        for spec in specs:
            name, level = spec.split(":")
            if name in ("colour_missing", "conflict"):
                self.d[spec] = clean["depth"]
                st = colour_stats_for(split, "clean:0", None)
                self.c[spec] = clean["colour"][part] if name == "conflict" else clean["colour"]
                self.st[spec] = {k: v[part] for k, v in st.items()} if name == "conflict" else st
            else:
                z = np.load(CACHE / split / f"{name}_L{level}.npz")
                self.d[spec] = z["depth"] if "depth" in z else clean["depth"]
                self.c[spec] = z["colour"]
                self.st[spec] = colour_stats_for(split, spec, None)
            self.avail[spec] = np.full(len(self.y), name != "colour_missing")


def head_outputs(head, view_feat):
    """Linear head on view features. Returns per-view logits [N,V,K] and branch logits [N,K] (= head on the mean)."""
    w = head.lin.weight.detach().numpy()
    b = head.lin.bias.detach().numpy()
    f = view_feat.astype(np.float32)
    per_view = np.einsum("nvc,kc->nvk", f, w) + b
    return per_view, per_view.mean(1)


def head_signals(per_view, logits, feat, t):
    logp = G.log_softmax(logits, t)
    p = np.exp(logp)
    s = np.sort(p, 1)
    pred = p.argmax(1)
    vlogp = G.log_softmax(per_view, t)
    m = feat.astype(np.float32).mean(1)
    v = feat.shape[1]
    return logp, {
        "maxp": s[:, -1], "margin": s[:, -1] - s[:, -2], "entropy": -(p * logp).sum(1) / np.log(K),
        "energy": -t * np.log(np.exp(logits / t - (logits / t).max(1, keepdims=True)).sum(1)) - logits.max(1),
        "view_agree": (per_view.argmax(2) == pred[:, None]).mean(1),
        "view_entropy": (-(np.exp(vlogp) * vlogp).sum(2) / np.log(K)).mean(1),
        "view_cos": (v * v * (m * m).sum(1) - v) / (v * (v - 1)),
    }


def train_heads(F: Feats, rows: np.ndarray, l2: float, seed: int):
    """Depth head and colour head on mean view features of the given training rows, SEEN conditions."""
    xd = np.concatenate([F.d[s][rows].astype(np.float32).mean(1) for s in SEEN])
    yd = np.concatenate([F.y[rows] for _ in SEEN])
    cs = [s for s in SEEN if s != "colour_missing:0"]
    xc = np.concatenate([F.c[s][rows].astype(np.float32).mean(1) for s in cs])
    yc = np.concatenate([F.y[rows] for _ in cs])
    return G.train_probe(xd, yd, K, l2=l2, seed=seed), G.train_probe(xc, yc, K, l2=l2, seed=seed)


def outputs_for(F: Feats, rows, hd, hc, spec, t_d, t_c, groups=G.GROUPS):
    pvd, ld = head_outputs(hd, F.d[spec][rows])
    pvc, lc = head_outputs(hc, F.c[spec][rows])
    lpd, sd = head_signals(pvd, ld, F.d[spec][rows], t_d)
    lpc, sc = head_signals(pvc, lc, F.c[spec][rows], t_c)
    st = {k: v[rows] for k, v in F.st[spec].items()}
    x = G.gate_inputs(sd, sc, lpd, lpc, st, groups)
    return lpd, lpc, x, F.avail[spec][rows]


def main():
    t0 = time.time()
    TR, VA = Feats("train", SEEN), Feats("val", ALL)
    all_tr, all_va = np.arange(len(TR.y)), np.arange(len(VA.y))

    # 5 scene-grouped folds of the training objects (fixed seed 0)
    scenes = np.unique(TR.scene)
    rng = np.random.default_rng(0)
    fold_of_scene = dict(zip(rng.permutation(scenes), np.arange(len(scenes)) % 5))
    fold = np.array([fold_of_scene[s] for s in TR.scene])

    # ---- head L2 chosen on validation SEEN (mean of the two heads' own accuracy) ----
    head_grid = {}
    for l2 in (1e-5, 1e-4, 1e-3):
        hd, hc = train_heads(TR, all_tr, l2, 0)
        a = [np.mean([(head_outputs(hd, VA.d[s])[1].argmax(1) == VA.y).mean() for s in SEEN]),
             np.mean([(head_outputs(hc, VA.c[s])[1].argmax(1) == VA.y).mean() for s in SEEN if s != "colour_missing:0"])]
        head_grid[str(l2)] = float(np.mean(a))
    hl2 = float(max(head_grid, key=head_grid.get))

    def build(seed, groups=G.GROUPS):
        """Out-of-fold gate training data + validation outputs, for one seed."""
        xs, lds, lcs, ys = [], [], [], []
        # temperatures from out-of-fold clean outputs
        oof = {}
        for f in range(5):
            tr_rows, ho = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            hd, hc = train_heads(TR, tr_rows, hl2, seed)
            oof[f] = (ho, hd, hc)
        cl_d = np.concatenate([head_outputs(hd, TR.d["clean:0"][ho])[1] for ho, hd, hc in oof.values()])
        cl_c = np.concatenate([head_outputs(hc, TR.c["clean:0"][ho])[1] for ho, hd, hc in oof.values()])
        cl_y = np.concatenate([TR.y[ho] for ho, _, _ in oof.values()])
        t_d, t_c = G.fit_temperature(cl_d, cl_y), G.fit_temperature(cl_c, cl_y)
        for ho, hd, hc in oof.values():
            for s in SEEN:
                lpd, lpc, x, av = outputs_for(TR, ho, hd, hc, s, t_d, t_c, groups)
                xs.append(x[av]); lds.append(lpd[av]); lcs.append(lpc[av]); ys.append(TR.y[ho][av])
        hd, hc = train_heads(TR, all_tr, hl2, seed)
        val = {s: outputs_for(VA, all_va, hd, hc, s, t_d, t_c, groups) for s in ALL}
        return (np.concatenate(xs), np.concatenate(lds), np.concatenate(lcs), np.concatenate(ys)), val, (t_d, t_c)

    def acc_table(val, w_fn):
        return {s: float((G.fuse(val[s][0], val[s][1], np.where(val[s][3], w_fn(s), 1.0)).argmax(1) == VA.y).mean())
                for s in ALL}

    # ---- gate hyperparameters on validation SEEN (seed 0) ----
    train0, val0, temps0 = build(0)
    gate_grid = {}
    for hidden in (0, 32):
        for l2 in (1e-4, 1e-3, 1e-2):
            g = G.train_gate(*train0, hidden=hidden, l2=l2, seed=0)
            r = acc_table(val0, lambda s: g.weight(val0[s][2]))
            gate_grid[f"h{hidden}_l2{l2}"] = float(np.mean([r[s] for s in SEEN]))
    best = max(gate_grid, key=gate_grid.get)
    hid, gl2 = int(best.split("_")[0][1:]), float(best.split("l2")[1])
    fixed_grid = {float(w): acc_table(val0, lambda s, w=w: w)["clean:0"] for w in np.round(np.linspace(0, 1, 21), 2)}
    w_star = max(fixed_grid, key=fixed_grid.get)

    # ---- final: 5 seeds ----
    rows = {}
    def add(name, r):
        rows.setdefault(name, []).append(r)
    for seed in SEEDS:
        tr, val, _ = build(seed)
        add("depth head only", {s: float((val[s][0].argmax(1) == VA.y).mean()) for s in ALL})
        add("colour head only", {s: float((np.where(val[s][3][:, None], val[s][1], 0).argmax(1) == VA.y).mean()) for s in ALL})
        add("heads: average", acc_table(val, lambda s: 0.5))
        add("heads: fixed weight", acc_table(val, lambda s: w_star))
        g = G.train_gate(*tr, hidden=hid, l2=gl2, seed=seed)
        add("heads + gate (all signals)", acc_table(val, lambda s: g.weight(val[s][2])))
        perm = np.random.default_rng(123).permutation(len(VA.y))
        add("control: heads + gate, shuffled signals", acc_table(val, lambda s: g.weight(val[s][2][perm])))
        trc, valc, _ = build(seed, ("conf",))
        gc = G.train_gate(*trc, hidden=hid, l2=gl2, seed=seed)
        add("heads + conf-only gate (QMF-like)", acc_table(valc, lambda s: gc.weight(valc[s][2])))
        # concatenation probe (early fusion) for reference, same training data
        xs = np.concatenate([np.concatenate([TR.d[s].astype(np.float32).mean(1),
                                             TR.c[s].astype(np.float32).mean(1) * TR.avail[s][:, None]], 1) for s in SEEN])
        ys = np.concatenate([TR.y for _ in SEEN])
        pr = G.train_probe(xs, ys, K, l2=1e-5, seed=seed)
        add("concat probe (early fusion)", {s: float((G.probe_logits(pr, np.concatenate(
            [VA.d[s].astype(np.float32).mean(1), VA.c[s].astype(np.float32).mean(1) * VA.avail[s][:, None]], 1)).argmax(1) == VA.y).mean())
            for s in ALL})
        print(f"seed {seed} done, {time.time() - t0:.0f} s", flush=True)

    mean = {n: {s: float(np.mean([r[s] for r in rs])) for s in ALL} for n, rs in rows.items()}
    std = {n: {s: float(np.std([r[s] for r in rs])) for s in ALL} for n, rs in rows.items()}
    out = ROOT / "results/val"
    summary = {"selection": {"head_l2": hl2, "head_grid": head_grid, "gate": {"hidden": hid, "l2": gl2}, "gate_grid": gate_grid,
                             "fixed_weight": w_star},
               "folds": "5 scene-grouped folds of training objects, seed 0", "seen": SEEN, "unseen": UNSEEN,
               "results_mean": mean, "results_std": std, "seconds": round(time.time() - t0, 1)}
    (out / "heads_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    cols = {"clean": ["clean:0"], "no camera": ["colour_missing:0"]}
    for n in ("low_light", "depth_noise", "dropout", "yaw", "colour_shift", "occlusion"):
        cols[n] = [f"{n}:{l}" for l in (1, 2, 3)]
    cols["clutter*"], cols["conflict*"] = ["clutter:0"], ["conflict:0"]
    lines = [f"Closed-set track, validation accuracy (%), {len(VA.y)} objects, mean of 5 seeds. "
             "Unseen (never used for training or selection): colour_shift, occlusion, clutter, conflict.", "",
             "| method | " + " | ".join(cols) + " | seen mean | unseen mean |", "|" + "---|" * (len(cols) + 3)]
    for n, r in mean.items():
        lines.append(f"| {n} | " + " | ".join(f"{100 * np.mean([r[s] for s in v]):.1f}" for v in cols.values())
                     + f" | {100 * np.mean([r[s] for s in SEEN]):.1f} | {100 * np.mean([r[s] for s in UNSEEN]):.1f} |")
    (out / "heads_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(json.dumps(summary["selection"]))


if __name__ == "__main__":
    main()
