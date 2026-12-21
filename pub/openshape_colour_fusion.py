"""Does reliability gating help when the 3D branch is a strong 3D foundation model (OpenShape) instead of our depth views?

Branches: OpenShape (B/32 or bigG/14, zero-shot, cached features) and our CLIP colour branch (rendered colour views).
Gate: same design as the frozen gate (MLP, hidden/L2 from results/val/selection.json, 60 epochs, 5 seeds) with 18
inputs: OpenShape confidence (maxp, margin, entropy, energy), colour confidence (4), colour view signals (3),
cross-branch signals (agree, JS, p_colour at the OpenShape prediction, p_OpenShape at the colour prediction),
colour statistics (3). OpenShape has no views, so its 3 view signals are left out.

A) ScanObjectNN: temperature and gate fitted on the TRAINING split (SEEN conditions, colour available),
   evaluated on VALIDATION (all 22 conditions). Test split: not used.
B) DTTD-Mobile real (B/32 only): (i) the ScanObjectNN-trained gate transferred as is; (ii) a gate trained on DTTD,
   scene-disjoint 5-fold, same folds as pub/dttd_gate_cv.py.
Methods compared on the same objects: OpenShape only, colour only, equal weights, one fixed weight chosen by NLL on
the training rows, the gate, and the oracle per-object weight (uses labels; upper bound).
Intervals: paired bootstrap, 10,000 resamples (objects for ScanObjectNN validation, scenes for DTTD).

Needs: data/cache/openshape_{b32_noswap,g14}/{train,val}/ (pub/run_openshape_val.py --split train/val),
data/cache/{train,val}/ (ours), data/cache/openshape_b32_noswap/dttd_all/, data/cache/dttd_ours_x/all/.
Loads the CLIP text model once (~1 GB) for our colour branch on ScanObjectNN. CPU, ~10 min.
Output: results/pub/openshape_colour_fusion.{json,md}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from pub import guard  # noqa: E402

SEEDS = range(5)
B = 10000
COLOUR_COLS = [4, 5, 6, 7, 11, 12, 13, 18, 19, 20]  # colour conf (4), colour views (3), colour stats (3) in the 21 inputs
WGRID = np.linspace(0, 1, 21)
TAGS = {"b32": "openshape_b32_noswap", "g14": "openshape_g14"}


def lsm(x, t):
    z = x / t
    return z - np.logaddexp.reduce(z, axis=1, keepdims=True)


def os_signals(logits, t):
    lp = lsm(logits, t)
    p = np.exp(lp)
    s = np.sort(p, 1)
    k = p.shape[1]
    energy = -t * np.log(np.exp(logits / t - (logits / t).max(1, keepdims=True)).sum(1)) - logits.max(1)
    return lp, np.stack([s[:, -1], s[:, -1] - s[:, -2], -(p * lp).sum(1) / np.log(k), energy], 1)


def inputs(lpo, conf_o, lpc, x21):
    po, pc = np.exp(lpo), np.exp(lpc)
    a, b = po.argmax(1), pc.argmax(1)
    mix = 0.5 * (po + pc)
    js = 0.5 * ((po * (lpo - np.log(mix + 1e-12))).sum(1) + (pc * (lpc - np.log(mix + 1e-12))).sum(1))
    i = np.arange(len(a))
    cross = np.stack([(a == b).astype(np.float32), js, pc[i, a], po[i, b]], 1)
    return np.concatenate([conf_o, x21[:, COLOUR_COLS[:7]], cross, x21[:, COLOUR_COLS[7:]]], 1).astype(np.float32)


def fuse(lpo, lpc, w):
    return w[:, None] * lpo + (1 - w[:, None]) * lpc


def nll(lpo, lpc, w, y):
    f = fuse(lpo, lpc, np.full(len(y), w))
    f = f - np.logaddexp.reduce(f, axis=1, keepdims=True)
    return -float(f[np.arange(len(y)), y].mean())


def evaluate(D, conds, y, gates, w_fixed, idx=None):
    """Per-object hits for every method. D[cond] = dict(lpo, lpc, x, avail). gates: list of TrainedGate."""
    idx = np.arange(len(y)) if idx is None else idx
    out = {}
    for s in conds:
        d = D[s]
        lpo, lpc, av, x, yt = d["lpo"][idx], d["lpc"][idx], d["avail"][idx], d["x"][idx], y[idx]
        hit = lambda lp: (lp.argmax(1) == yt).astype(np.float32)  # noqa: E731
        on = lambda w: np.where(av, w, 1.0)  # noqa: E731
        r = {"OpenShape only": hit(lpo), "colour only": hit(lpc) * av, "equal weights (0.5)": hit(fuse(lpo, lpc, on(np.full(len(yt), 0.5)))),
             "fixed weight (train NLL)": hit(fuse(lpo, lpc, on(np.full(len(yt), w_fixed))))}
        if gates:
            r["gate"] = np.mean([hit(fuse(lpo, lpc, g.weight(x, av))) for g in gates], 0)
            r["_w"] = np.mean([g.weight(x, av) for g in gates], 0)
        o = np.zeros(len(yt), bool)
        for w in np.linspace(0, 1, 11):
            o |= fuse(lpo, lpc, on(np.full(len(yt), w))).argmax(1) == yt
        r["oracle per-object weight (uses labels)"] = o.astype(np.float32)
        out[s] = r
    return out


def train(D, conds, y, idx, hidden, l2):
    import src.gate as G
    rows = [(D[s]["x"][idx], D[s]["lpo"][idx], D[s]["lpc"][idx], D[s]["avail"][idx], y[idx]) for s in conds]
    x, lo, lc, av, yy = (np.concatenate([r[i] for r in rows]) for i in range(5))
    gates = [G.train_gate(x[av], lo[av], lc[av], yy[av], hidden=hidden, l2=l2, seed=sd) for sd in SEEDS]
    w_fixed = float(WGRID[int(np.argmin([nll(lo[av], lc[av], w, yy[av]) for w in WGRID]))])
    return gates, w_fixed


def boot(a, b, unit=None, seed=0):
    rng = np.random.default_rng(seed)
    d = a - b
    if unit is None:
        draws = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    else:
        units = np.unique(unit); ui = np.searchsorted(units, unit); S = len(units)
        ds, ns = np.bincount(ui, weights=d, minlength=S), np.bincount(ui, minlength=S).astype(float)
        cnt = np.stack([np.bincount(r, minlength=S) for r in rng.integers(0, S, (B, S))])
        draws = (cnt @ ds) / (cnt @ ns)
    return {"diff_pp": 100 * float(d.mean()), "ci95": [100 * float(np.percentile(draws, 2.5)), 100 * float(np.percentile(draws, 97.5))]}


def means(H, conds_seen, conds_unseen):
    return {"clean": H["clean:0"], "seen": np.mean([H[s] for s in conds_seen], 0), "unseen": np.mean([H[s] for s in conds_unseen], 0)}


def table(title, res, conds, seen_nc, uns, methods, wkey=True):
    L = [f"### {title}", "", "| condition | " + " | ".join(methods) + (" | w(OpenShape), gate |" if wkey else " |"),
         "|---|" + "---:|" * (len(methods) + (1 if wkey else 0))]
    for s in conds:
        L.append(f"| {s} | " + " | ".join(f"{100 * res[s][m].mean():.1f}" for m in methods)
                 + (f" | {res[s]['_w'].mean():.2f} |" if wkey and "_w" in res[s] else (" | |" if wkey else " |")))
    for lab, cs in (("mean SEEN (no camera-off)", seen_nc), ("mean UNSEEN", uns)):
        L.append(f"| **{lab}** | " + " | ".join(f"{100 * np.mean([res[s][m].mean() for s in cs]):.1f}" for m in methods) + (" | |" if wkey else " |"))
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-free-gb", type=float, default=2.0)
    ap.add_argument("--code-check", action="store_true",
                    help="CODE CHECK ONLY: use validation as the 'training' split; writes *_codecheck files, not results")
    args = ap.parse_args()
    fit = "val" if args.code_check else "train"
    sys.stdout.reconfigure(encoding="utf-8")
    guard.require(args.min_free_gb, "OpenShape + colour fusion")
    guard.low_priority()
    import h5py
    import src.gate as G
    from pub import openshape_wrapper as ow
    from run_val import ALL, SEEN, UNSEEN, Split
    from src.encoder import COLOUR_TEMPLATE, DEPTH_TEMPLATE, Clip, class_prompts

    sel = json.loads((ROOT / "results/val/selection.json").read_text())
    hidden, l2 = sel["gate"]["chosen"]["hidden"], sel["gate"]["chosen"]["l2"]
    with h5py.File(ROOT / "data/processed/scanobjectnn_rgb.h5", "r") as h:
        classes = [c.decode() for c in h["class_names"][:]]
    assert classes == ow.CLASSES_OPENSHAPE
    clip = Clip()
    td = clip.texts(class_prompts(classes, DEPTH_TEMPLATE)).cpu().numpy()
    tc = clip.texts(class_prompts(classes, COLOUR_TEMPLATE)).cpu().numpy()
    del clip
    TR = Split(fit, td, tc)
    VA = Split("val", td, tc, TR.t_d, TR.t_c)
    seen_nc = [s for s in SEEN if s != "colour_missing:0"]
    out, md = {"hidden": hidden, "l2": l2, "seeds": len(SEEDS)}, ["# OpenShape + our colour branch, with a reliability gate", ""]
    methods = ["OpenShape only", "colour only", "equal weights (0.5)", "fixed weight (train NLL)", "gate", "oracle per-object weight (uses labels)"]
    son_gate_b32 = None
    for model in ("b32", "g14"):
        text = ow.text_features(model, classes)
        lg = {}
        for split, S in (("train", TR), ("val", VA)):
            lg[split] = {}
            src_split = fit if split == "train" else "val"
            for s in ALL:
                z = np.load(ROOT / f"data/cache/{TAGS[model]}/{src_split}/{s.split(':')[0]}_L{s.split(':')[1]}.npz")
                assert np.array_equal(z["label"], S.y), f"object order differs ({model} {split} {s})"
                lg[split][s] = ow.logits(z["feat"].astype(np.float32), text)
        t_os = G.fit_temperature(lg["train"]["clean:0"], TR.y)
        D = {}
        for split, S in (("train", TR), ("val", VA)):
            D[split] = {}
            for s in ALL:
                lpo, conf = os_signals(lg[split][s], t_os)
                c = S.c[s]
                D[split][s] = {"lpo": lpo, "lpc": c["lpc"], "avail": c["avail"], "x": inputs(lpo, conf, c["lpc"], S.x(s))}
        gates, w_fixed = train(D["train"], SEEN, TR.y, np.arange(len(TR.y)), hidden, l2)
        if model == "b32":
            son_gate_b32 = (gates, w_fixed, t_os)
        res = evaluate(D["val"], ALL, VA.y, gates, w_fixed)
        mo, mg, mc = (means({s: res[s][m] for s in ALL}, seen_nc, UNSEEN) for m in ("OpenShape only", "gate", "colour only"))
        out[f"scanobjectnn_val_{model}"] = {
            "t_openshape": t_os, "fixed_weight": w_fixed,
            "acc": {s: {m: float(res[s][m].mean()) for m in res[s]} for s in ALL},
            "means": {m: {k: float(v.mean()) for k, v in means({s: res[s][m] for s in ALL}, seen_nc, UNSEEN).items()} for m in methods},
            "gate_minus_openshape": {k: boot(mg[k], mo[k]) for k in mg},
            "gate_minus_colour": {k: boot(mg[k], mc[k]) for k in mg}}
        md += table(f"ScanObjectNN validation, OpenShape {model} ({len(VA.y)} objects; gate trained on the training split)", res, ALL, seen_nc, UNSEEN, methods)
        g = out[f"scanobjectnn_val_{model}"]
        md += ["", f"Fixed weight on OpenShape chosen on train: {w_fixed:.2f}. Gate − OpenShape only (object bootstrap): "
               + ", ".join(f"{k} {v['diff_pp']:+.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}]" for k, v in g["gate_minus_openshape"].items()) + ".", ""]
        print(f"ScanObjectNN {model} done", flush=True)
    del TR, VA

    # ---------------- DTTD (B/32) ----------------
    from pub.run_dttd_gate import CONDS
    cache = ROOT / "data/cache/dttd_ours_x/all"
    C = {s: dict(np.load(cache / f"{s.split(':')[0]}_L{s.split(':')[1]}.npz")) for s in CONDS}
    y, scene = C["clean:0"]["label"], C["clean:0"]["scene"]
    with h5py.File(ROOT / "data/processed/dttd2_objects.h5", "r") as h:
        dclasses = [c.decode() for c in h["class_names"][:]]
    text = ow.text_features("b32", dclasses)
    gates_son, w_son, t_os = son_gate_b32
    D = {}
    for s in CONDS:
        z = np.load(ROOT / f"data/cache/openshape_b32_noswap/dttd_all/{s.split(':')[0]}_L{s.split(':')[1]}.npz")
        assert np.array_equal(z["label"], y)
        lpo, conf = os_signals(ow.logits(z["feat"].astype(np.float32), text), t_os)
        D[s] = {"lpo": lpo, "lpc": C[s]["lpc"], "avail": C[s]["avail"], "x": inputs(lpo, conf, C[s]["lpc"], C[s]["x"])}
    dseen = [s for s in SEEN if s in CONDS]
    dseen_nc = [s for s in dseen if s != "colour_missing:0"]
    duns = [s for s in UNSEEN if s in CONDS]
    transfer = evaluate(D, CONDS, y, gates_son, w_son)
    scenes = np.array(sorted(set(scene)))
    fold_of = {sc: i % 5 for i, sc in enumerate(np.random.default_rng(0).permutation(scenes))}
    fold = np.array([fold_of[s] for s in scene])
    cv = {s: {} for s in CONDS}
    wf = []
    for k in range(5):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        gates, w_fixed = train(D, dseen, y, tr, hidden, l2)
        wf.append(w_fixed)
        r = evaluate(D, CONDS, y, gates, w_fixed, te)
        for s in CONDS:
            for m, v in r[s].items():
                cv[s].setdefault(m, np.zeros(len(y), np.float32))[te] = v
        print(f"DTTD fold {k} done", flush=True)
    for name, res in (("dttd_transfer_from_scanobjectnn", transfer), ("dttd_cv_trained_on_dttd", cv)):
        mo, mg, mc = (means({s: res[s][m] for s in CONDS}, dseen_nc, duns) for m in ("OpenShape only", "gate", "colour only"))
        out[name] = {"acc": {s: {m: float(res[s][m].mean()) for m in res[s]} for s in CONDS},
                     "means": {m: {kk: float(v.mean()) for kk, v in means({s: res[s][m] for s in CONDS}, dseen_nc, duns).items()} for m in methods},
                     "gate_minus_colour": {kk: boot(mg[kk], mc[kk], scene) for kk in mg},
                     "gate_minus_openshape": {kk: boot(mg[kk], mo[kk], scene) for kk in mg}}
    out["dttd_cv_trained_on_dttd"]["fixed_weight_per_fold"] = wf
    for title, name, res in ((f"DTTD real, B/32: gate trained on ScanObjectNN, transferred as is (fixed weight {w_son:.2f})", "dttd_transfer_from_scanobjectnn", transfer),
                             (f"DTTD real, B/32: gate trained on DTTD (scene-disjoint 5-fold; fixed weights per fold {', '.join(f'{w:.2f}' for w in wf)})", "dttd_cv_trained_on_dttd", cv)):
        md += table(title, res, CONDS, dseen_nc, duns, methods)
        g = out[name]
        md += ["", "Scene bootstrap: gate − colour only: " + ", ".join(f"{k} {v['diff_pp']:+.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}]" for k, v in g["gate_minus_colour"].items())
               + "; gate − OpenShape only: " + ", ".join(f"{k} {v['diff_pp']:+.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}]" for k, v in g["gate_minus_openshape"].items()) + ".", ""]
    rd = ROOT / "results/pub"
    name = "openshape_colour_fusion" + ("_codecheck" if args.code_check else "")
    (rd / f"{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (rd / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
