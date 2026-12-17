"""Phase 2-3 on the VALIDATION split: every baseline, the reliability gate and its ablations, all conditions.

Fitting uses the training split only (temperatures, gate, probe). Hyperparameters are chosen on validation,
using the SEEN conditions only (D6); unseen conditions are reported but never used for any choice.
The test split is not read.

Outputs: results/val/summary.json, results/val/table.md, results/val/selection.json
Usage (from practical/): ../project/.venv/Scripts/python.exe scripts/run_val.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import corruptions, data  # noqa: E402
from src import gate as G  # noqa: E402
from src.encoder import COLOUR_TEMPLATE, DEPTH_TEMPLATE, Clip, class_prompts  # noqa: E402

CACHE = ROOT / "data/cache"
SEEDS = [0, 1, 2, 3, 4]
POINT = [f"{n}:{l}" for n in corruptions.POINT_CORRUPTIONS for l in (1, 2, 3)]
SEEN = ["clean:0", "colour_missing:0"] + [f"{n}:{l}" for n in ("low_light", "depth_noise", "dropout", "yaw") for l in (1, 2, 3)]
UNSEEN = [f"{n}:{l}" for n in ("colour_shift", "occlusion") for l in (1, 2, 3)] + ["clutter:0", "conflict:0"]
ALL = SEEN + UNSEEN


def colour_stats_for(split: str, spec: str, objs: dict) -> dict:
    name, level = spec.split(":")
    level = int(level)
    f = CACHE / split / f"{name}_L{level}_cstats.npz"
    if f.exists():
        return dict(np.load(f))
    o = objs["bg" if name == "clutter" else "obj"]
    kind = "clean" if name == "clutter" else name
    rgb = np.stack([corruptions.apply(kind, max(level, 1), o.xyz[j], o.rgb[j], int(o.index[j]))[1]
                    for j in range(len(o.label))])
    st = G.colour_stats(rgb)
    np.savez(f, **st)
    return st


def partner(label: np.ndarray, seed: int = 0) -> np.ndarray:
    """For each object, another object of a DIFFERENT class (fixed seed) - for the conflict condition."""
    rng = np.random.default_rng(seed)
    out = np.empty(len(label), int)
    for j, y in enumerate(label):
        cand = np.flatnonzero(label != y)
        out[j] = rng.choice(cand)
    return out


class Split:
    """All per-condition quantities for one split."""

    def __init__(self, split, text_d, text_c, t_d=None, t_c=None):
        self.split = split
        objs = {"obj": data.load(split), "bg": data.load(split, source="bg")}
        self.y = objs["obj"].label
        self.t_d, self.t_c = t_d, t_c
        self.c = {}
        clean = np.load(CACHE / split / "clean_L0.npz")
        if t_d is None:  # temperatures fitted on this (training) split, clean condition
            self.t_d = G.fit_temperature(G.branch_logits_from_views(G.per_view_cos(clean["depth"], text_d)), self.y)
            self.t_c = G.fit_temperature(G.branch_logits_from_views(G.per_view_cos(clean["colour"], text_c)), self.y)
        part = partner(self.y)
        for spec in ALL:
            name, level = spec.split(":")
            if name in ("colour_missing", "conflict"):
                z = dict(clean)
                st = colour_stats_for(split, "clean:0", objs)
                if name == "conflict":
                    z["colour"] = clean["colour"][part]
                    st = {k: v[part] for k, v in st.items()}
            else:
                z = dict(np.load(CACHE / split / f"{name}_L{level}.npz"))
                if "depth" not in z:
                    z["depth"] = clean["depth"]
                st = colour_stats_for(split, spec, objs)
            cos_d, cos_c = G.per_view_cos(z["depth"], text_d), G.per_view_cos(z["colour"], text_c)
            ld, lc = G.branch_logits_from_views(cos_d), G.branch_logits_from_views(cos_c)
            lpd, lpc = G.log_softmax(ld, self.t_d), G.log_softmax(lc, self.t_c)
            sd = G.signals(z["depth"], cos_d, lpd, ld, self.t_d)
            sc = G.signals(z["colour"], cos_c, lpc, lc, self.t_c)
            avail = np.full(len(self.y), name != "colour_missing")
            mean_d = z["depth"].astype(np.float32).mean(1)
            mean_c = z["colour"].astype(np.float32).mean(1) * avail[:, None]
            self.c[spec] = dict(lpd=lpd, lpc=lpc, sd=sd, sc=sc, st=st, avail=avail,
                                probe_x=np.concatenate([mean_d, mean_c], 1))

    def x(self, spec, groups=G.GROUPS):
        c = self.c[spec]
        return G.gate_inputs(c["sd"], c["sc"], c["lpd"], c["lpc"], c["st"], groups)


def acc(lp, y):
    return float((lp.argmax(1) == y).mean())


def evaluate(method, S: Split, model=None, w_fixed=None, groups=G.GROUPS):
    """Accuracy per condition for one method on split S."""
    out = {}
    for spec in ALL:
        c = S.c[spec]
        lpd, lpc, avail = c["lpd"], c["lpc"], c["avail"]
        if method == "depth_only":
            lp = lpd
        elif method == "colour_only":
            lp = np.where(avail[:, None], lpc, -np.log(lpc.shape[1]))  # no camera: uniform (chance)
        elif method in ("average", "fixed_weight"):
            w = 0.5 if method == "average" else w_fixed
            lp = G.fuse(lpd, lpc, np.where(avail, w, 1.0))
        elif method == "energy_weight":
            lp = G.fuse(lpd, lpc, np.where(avail, G.energy_weights(c["sd"], c["sc"]), 1.0))
        elif method == "gate":
            lp = G.fuse(lpd, lpc, model.weight(S.x(spec, groups), avail))
        elif method == "gate_shuffled":  # P1 control: same gate, inputs permuted across objects
            xs = S.x(spec, groups)[np.random.default_rng(123).permutation(len(S.y))]
            lp = G.fuse(lpd, lpc, model.weight(xs, avail))
        elif method == "oracle":  # P1 upper bound: best of 11 fixed weights chosen per object WITH the label
            ws = np.linspace(0, 1, 11)
            hit = np.zeros(len(S.y), bool)
            for w in ws:
                hit |= G.fuse(lpd, lpc, np.where(avail, w, 1.0)).argmax(1) == S.y
            out[spec] = float(hit.mean())
            continue
        elif method == "probe":
            lp = G.probe_logits(model, c["probe_x"])
        else:
            raise ValueError(method)
        out[spec] = acc(lp, S.y)
    return out


def mean_over(res, specs):
    return float(np.mean([res[s] for s in specs]))


def main():
    t0 = time.time()
    h = h5py.File(ROOT / "data/processed/scanobjectnn_rgb.h5", "r")
    classes = [c.decode() for c in h["class_names"][:]]
    clip = Clip()
    text_d = clip.texts(class_prompts(classes, DEPTH_TEMPLATE)).cpu().numpy()
    text_c = clip.texts(class_prompts(classes, COLOUR_TEMPLATE)).cpu().numpy()
    del clip

    TR = Split("train", text_d, text_c)
    VA = Split("val", text_d, text_c, TR.t_d, TR.t_c)
    k = len(classes)

    def stack(S, specs, groups=G.GROUPS):
        x = np.concatenate([S.x(s, groups) for s in specs])
        ld = np.concatenate([S.c[s]["lpd"] for s in specs])
        lc = np.concatenate([S.c[s]["lpc"] for s in specs])
        av = np.concatenate([S.c[s]["avail"] for s in specs])
        y = np.concatenate([S.y for _ in specs])
        return x, ld, lc, av, y

    # ---- selection on validation, SEEN conditions only ----
    selection = {}
    grid_w = np.round(np.linspace(0, 1, 21), 2)
    sel_w = {float(w): mean_over(evaluate("fixed_weight", VA, w_fixed=w), ["clean:0"]) for w in grid_w}
    w_star = max(sel_w, key=sel_w.get)
    selection["fixed_weight"] = {"chosen": w_star, "rule": "best val accuracy on clean", "scores": sel_w}

    x, ld, lc, av, y = stack(TR, SEEN)
    # the gate never trains on rows where colour is known missing (its weight is forced to 1 there)
    keep = av
    gate_grid = {}
    for hidden in (0, 32):
        for l2 in (1e-4, 1e-3, 1e-2):
            m = G.train_gate(x[keep], ld[keep], lc[keep], y[keep], hidden=hidden, l2=l2, seed=0)
            gate_grid[f"h{hidden}_l2{l2}"] = mean_over(evaluate("gate", VA, m), SEEN)
    best_gate = max(gate_grid, key=gate_grid.get)
    hidden, l2 = int(best_gate.split("_")[0][1:]), float(best_gate.split("l2")[1])
    selection["gate"] = {"chosen": {"hidden": hidden, "l2": l2}, "rule": "best val mean over SEEN", "scores": gate_grid}

    px = np.concatenate([TR.c[s]["probe_x"] for s in SEEN])
    probe_grid = {}
    for pl2 in (1e-5, 1e-4, 1e-3):
        m = G.train_probe(px, y, k, l2=pl2, seed=0)
        probe_grid[str(pl2)] = mean_over(evaluate("probe", VA, m), SEEN)
    best_pl2 = float(max(probe_grid, key=probe_grid.get))
    selection["probe"] = {"chosen": {"l2": best_pl2}, "rule": "best val mean over SEEN", "scores": probe_grid}

    # ---- final validation results, 5 seeds for learned parts ----
    results = {}
    results["depth_only"] = evaluate("depth_only", VA)
    results["colour_only"] = evaluate("colour_only", VA)
    results["average"] = evaluate("average", VA)
    results["fixed_weight"] = evaluate("fixed_weight", VA, w_fixed=w_star)
    results["energy_weight (QMF-style, no training)"] = evaluate("energy_weight", VA)

    def seeded(fn):
        runs = [fn(s) for s in SEEDS]
        return {spec: float(np.mean([r[spec] for r in runs])) for spec in ALL}, \
               {spec: float(np.std([r[spec] for r in runs])) for spec in ALL}

    variants = {"gate (all signals)": G.GROUPS}
    for g in G.GROUPS:
        variants[f"gate without {g}"] = tuple(x_ for x_ in G.GROUPS if x_ != g)
    variants["gate conf only (learned QMF-like)"] = ("conf",)
    stds = {}
    for label, groups in variants.items():
        xg, ldg, lcg, avg_, yg = stack(TR, SEEN, groups)
        results[label], stds[label] = seeded(lambda s: evaluate(
            "gate", VA, G.train_gate(xg[avg_], ldg[avg_], lcg[avg_], yg[avg_], hidden=hidden, l2=l2, seed=s), groups=groups))
    xg, ldg, lcg, avg_, yg = stack(TR, SEEN)
    results["control: gate with shuffled signals"], stds["control: gate with shuffled signals"] = seeded(lambda s: evaluate(
        "gate_shuffled", VA, G.train_gate(xg[avg_], ldg[avg_], lcg[avg_], yg[avg_], hidden=hidden, l2=l2, seed=s)))
    results["oracle per-object weight (upper bound, uses labels)"] = evaluate("oracle", VA)
    results["probe (learned concat, closed-set)"], stds["probe (learned concat, closed-set)"] = seeded(
        lambda s: evaluate("probe", VA, G.train_probe(px, y, k, l2=best_pl2, seed=s)))

    summary = {"split": "val", "n_objects": int(len(VA.y)), "temperatures": {"depth": TR.t_d, "colour": TR.t_c},
               "seen": SEEN, "unseen": UNSEEN, "results": results, "seed_std": stds,
               "seconds": round(time.time() - t0, 1)}
    out = ROOT / "results/val"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "selection.json").write_text(json.dumps(selection, indent=2))

    groups_cols = {"clean": ["clean:0"], "no camera": ["colour_missing:0"]}
    for n in ("low_light", "depth_noise", "dropout", "yaw", "colour_shift", "occlusion"):
        groups_cols[n] = [f"{n}:{l}" for l in (1, 2, 3)]
    groups_cols["clutter*"] = ["clutter:0"]
    groups_cols["conflict*"] = ["conflict:0"]
    head = "| method | " + " | ".join(groups_cols) + " | seen mean | unseen mean |"
    lines = [f"Validation accuracy (%), {len(VA.y)} objects. Levels 1-3 averaged. "
             "Unseen (never used for training or selection): colour_shift, occlusion, clutter, conflict. "
             "Learned rows: mean of 5 seeds.", "", head, "|" + "---|" * (len(groups_cols) + 3)]
    for mth, r in results.items():
        cells = [f"{100 * mean_over(r, v):.1f}" for v in groups_cols.values()]
        lines.append(f"| {mth} | " + " | ".join(cells) + f" | {100 * mean_over(r, SEEN):.1f} | {100 * mean_over(r, UNSEEN):.1f} |")
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(json.dumps({k_: v["chosen"] for k_, v in selection.items()}))


if __name__ == "__main__":
    main()
