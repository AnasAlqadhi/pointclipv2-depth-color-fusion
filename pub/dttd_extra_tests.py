"""Three follow-up tests on DTTD-Mobile real (all from saved features; CPU, no new encoding).

1. All 5 frozen ScanObjectNN gates (models/gate_seed{0..4}.npz; seeds 1-4 from pub/export_gate_seeds.py) on DTTD.
2. Few-label recalibration: k = 1, 5, 10 labelled objects per class from the TRAINING scenes of the same scene-disjoint
   5 folds as pub/dttd_gate_cv.py, 10 random draws each, evaluated on the held-out scenes (every object once):
     a) constant weight: one w in {0, 0.05, ..., 1} chosen by fused NLL on the labelled objects (no gate),
     b) frozen gate + bias: the frozen gate's logit shifted by one number b, chosen the same way (1 parameter),
     c) gate retrained from scratch on the labelled objects (same settings as the frozen gate).
   Labelled objects are used under the SEEN conditions with colour available, as in training.
3. Paired bootstrap over SCENES (10,000 resamples; objects in one scene are not independent) for the key comparisons.
   Needs data/cache/dttd_ours_x/cv_preds.npz (pub/dttd_gate_cv.py) for the DTTD-trained gate rows.

Output: results/pub/dttd_extra_tests.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.gate as G  # noqa: E402
from pub import guard  # noqa: E402
from pub.run_dttd_gate import CONDS  # noqa: E402
from pub.run_openshape_val import SEEN, UNSEEN  # noqa: E402

CACHE = ROOT / "data/cache/dttd_ours_x/all"
SEEN_NC = [s for s in SEEN if s in CONDS and s != "colour_missing:0"]  # seen, without camera-off
UNS = [s for s in UNSEEN if s in CONDS]
KS, DRAWS, B = (1, 5, 10), 10, 10000
WGRID = np.linspace(0, 1, 21)
BGRID = np.arange(-40, 8.01, 0.5)  # wide: on DTTD the best bias is far below -8


def nll(lpd, lpc, w, y):
    f = G.fuse(lpd, lpc, w)
    f = f - np.logaddexp.reduce(f, axis=1, keepdims=True)
    return -float(f[np.arange(len(y)), y].mean())


def summ(per_obj: dict) -> dict:
    """per_obj[cond] -> per-object hit (or hit rate); returns clean / seen / unseen means (%)."""
    return {"clean": 100 * float(per_obj["clean:0"].mean()),
            "seen": 100 * float(np.mean([per_obj[s].mean() for s in SEEN_NC])),
            "unseen": 100 * float(np.mean([per_obj[s].mean() for s in UNS]))}


def obj_means(per_obj: dict) -> dict:
    """Per-object averages for the bootstrap: clean, mean over seen, mean over unseen."""
    return {"clean": per_obj["clean:0"].astype(float),
            "seen": np.mean([per_obj[s] for s in SEEN_NC], 0).astype(float),
            "unseen": np.mean([per_obj[s] for s in UNS], 0).astype(float)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    guard.low_priority()
    C = {s: dict(np.load(CACHE / f"{s.split(':')[0]}_L{s.split(':')[1]}.npz")) for s in CONDS}
    y, scene = C["clean:0"]["label"], C["clean:0"]["scene"]
    n = len(y)
    K = int(C["clean:0"]["lpd"].shape[1])
    scenes = np.array(sorted(set(scene)))
    fold_of_scene = {sc: i % 5 for i, sc in enumerate(np.random.default_rng(0).permutation(scenes))}
    fold = np.array([fold_of_scene[s] for s in scene])
    hit = lambda lp, _=None: lp.argmax(1) == y  # noqa: E731
    out = {"objects": n, "scenes": len(scenes), "classes": K}
    P = {}  # per-object results for the bootstrap

    # ---------------- test 1: five frozen gates ----------------
    gates = [G.load_gate(ROOT / f"models/gate_seed{s}.npz")[0] for s in range(5)]
    per_seed, wseed = [], []
    for g in gates:
        po = {s: hit(G.fuse(C[s]["lpd"], C[s]["lpc"], g.weight(C[s]["x"], C[s]["avail"])), None) for s in CONDS}
        per_seed.append(po)
        wseed.append(float(g.weight(C["clean:0"]["x"], C["clean:0"]["avail"]).mean()))
    t1 = {f"seed {i}": {**summ(po), "w_clean": wseed[i]} for i, po in enumerate(per_seed)}
    for key in ("clean", "seen", "unseen", "w_clean"):
        vals = [t1[f"seed {i}"][key] for i in range(5)]
        t1.setdefault("mean", {})[key] = float(np.mean(vals))
        t1.setdefault("std", {})[key] = float(np.std(vals))
    out["test1_frozen_gate_seeds"] = t1
    P["frozen gate, seed 0"] = per_seed[0]
    P["frozen gate, 5-seed mean"] = {s: np.mean([po[s] for po in per_seed], 0) for s in CONDS}
    P["depth only"] = {s: hit(C[s]["lpd"], None) for s in CONDS}
    P["colour only"] = {s: hit(C[s]["lpc"], None) & C[s]["avail"] for s in CONDS}
    print("test 1 done:", json.dumps(t1["mean"]), flush=True)

    # ---------------- test 2: few labels ----------------
    frozen = gates[0]
    seen_tr = [s for s in SEEN if s in CONDS]
    logit_frozen = {}
    for s in CONDS:
        w = np.clip(frozen.weight(C[s]["x"]), 1e-6, 1 - 1e-6)
        logit_frozen[s] = np.log(w) - np.log1p(-w)
    meth = ("constant weight", "frozen gate + bias", "gate retrained on k labels")
    t2, chosen = {}, {}
    for k in KS:
        acc = {m: {s: np.zeros(n) for s in CONDS} for m in meth}
        nlab, ws, bs = [], [], []
        for f in range(5):
            tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            for r in range(DRAWS):
                rng = np.random.default_rng(10000 * k + 100 * f + r)
                lab = np.concatenate([rng.choice(tr[y[tr] == c], min(k, int((y[tr] == c).sum())), replace=False)
                                      for c in range(K) if (y[tr] == c).any()])
                nlab.append(len(lab))
                rows = [(s, lab[C[s]["avail"][lab]]) for s in seen_tr]
                ld = np.concatenate([C[s]["lpd"][i] for s, i in rows])
                lc = np.concatenate([C[s]["lpc"][i] for s, i in rows])
                yy = np.concatenate([y[i] for s, i in rows])
                xx = np.concatenate([C[s]["x"][i] for s, i in rows])
                lf = np.concatenate([logit_frozen[s][i] for s, i in rows])
                w_c = WGRID[int(np.argmin([nll(ld, lc, w, yy) for w in WGRID]))]
                b = BGRID[int(np.argmin([nll(ld, lc, 1 / (1 + np.exp(-(lf + b_))), yy) for b_ in BGRID]))]
                g = G.train_gate(xx, ld, lc, yy, hidden=32, l2=1e-4, seed=r)
                ws.append(float(w_c)); bs.append(float(b))
                for s in CONDS:
                    c = C[s]; av = c["avail"][te]; lpd, lpc = c["lpd"][te], c["lpc"][te]; yt = y[te]
                    wb = 1 / (1 + np.exp(-(logit_frozen[s][te] + b)))
                    for m, w in (("constant weight", np.full(len(te), w_c)), ("frozen gate + bias", wb),
                                 ("gate retrained on k labels", g.weight(c["x"][te]))):
                        w = np.where(av, w, 1.0)
                        acc[m][s][te] += (G.fuse(lpd, lpc, w).argmax(1) == yt) / DRAWS
            print(f"test 2: k={k} fold {f} done", flush=True)
        t2[f"k={k}"] = {m: summ(acc[m]) for m in meth}
        t2[f"k={k}"]["labelled objects per draw (mean)"] = float(np.mean(nlab))
        chosen[f"k={k}"] = {"constant w: mean, min, max": [float(np.mean(ws)), float(np.min(ws)), float(np.max(ws))],
                            "bias b: mean, min, max": [float(np.mean(bs)), float(np.min(bs)), float(np.max(bs))]}
        for m in meth:
            P[f"{m}, k={k}"] = acc[m]
    out["test2_few_labels"] = t2
    out["test2_chosen_values"] = chosen

    # ---------------- OpenShape B/32 per object ----------------
    from pub import openshape_wrapper as ow
    import h5py
    with h5py.File(ROOT / "data/processed/dttd2_objects.h5", "r") as h:
        classes = [c.decode() for c in h["class_names"][:]]
    text = ow.text_features("b32", classes)
    po = {}
    for s in CONDS:
        z = np.load(ROOT / f"data/cache/openshape_b32_noswap/dttd_all/{s.split(':')[0]}_L{s.split(':')[1]}.npz")
        assert np.array_equal(z["label"], y), "OpenShape and our caches are not in the same object order"
        po[s] = ow.logits(z["feat"].astype(np.float32), text).argmax(1) == y
    P["OpenShape B/32"] = po

    # ---------------- DTTD-trained gate (cross-validated) ----------------
    cvf = CACHE.parent / "cv_preds.npz"
    if cvf.exists():
        z = np.load(cvf)
        assert np.array_equal(z["label"], y)
        for m, name in (("gate trained on DTTD", "gate trained on all DTTD training scenes"),
                        ("conf-only gate trained on DTTD", "conf-only gate trained on DTTD"),
                        ("oracle per-object weight (uses labels)", "oracle")):
            P[name] = {s: z[f"{m}|{s}"] for s in CONDS}
    else:
        print("cv_preds.npz missing: run pub/dttd_gate_cv.py first; DTTD-gate comparisons skipped", flush=True)

    # ---------------- test 3: scene bootstrap ----------------
    S = len(scenes)
    sidx = np.searchsorted(scenes, scene)
    idx = np.random.default_rng(0).integers(0, S, (B, S))
    counts = np.zeros((B, S))
    for b in range(B):
        counts[b] = np.bincount(idx[b], minlength=S)
    n_per = np.bincount(sidx, minlength=S).astype(float)

    def boot(a: np.ndarray, b_: np.ndarray):
        d = np.bincount(sidx, weights=a - b_, minlength=S)
        draws = (counts @ d) / (counts @ n_per)
        return {"diff_pp": 100 * float((a - b_).mean()),
                "ci95": [100 * float(np.percentile(draws, 2.5)), 100 * float(np.percentile(draws, 97.5))]}

    pairs = [("colour only", "depth only"), ("frozen gate, seed 0", "colour only"),
             ("frozen gate, 5-seed mean", "colour only"), ("OpenShape B/32", "colour only")]
    pairs += [(f"{m}, k={k}", "colour only") for k in KS for m in meth]
    if cvf.exists():
        pairs += [("gate trained on all DTTD training scenes", "colour only"),
                  ("conf-only gate trained on DTTD", "colour only"),
                  ("oracle", "gate trained on all DTTD training scenes"),
                  ("gate retrained on k labels, k=10", "gate trained on all DTTD training scenes")]
    om = {name: obj_means(v) for name, v in P.items()}
    t3 = {f"{a} − {b_}": {part: boot(om[a][part], om[b_][part]) for part in ("clean", "seen", "unseen")} for a, b_ in pairs}
    out["test3_scene_bootstrap"] = {"resamples": B, "unit": "scene", "comparisons": t3}

    # ---------------- write ----------------
    rd = ROOT / "results/pub"
    (rd / "dttd_extra_tests.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    L = [f"# DTTD-Mobile real: extra tests ({n} objects, {len(scenes)} scenes, {K} classes)", "",
         "Means: seen = SEEN conditions without camera-off, unseen = UNSEEN without clutter. Accuracy in %.", "",
         "## Test 1: the five frozen ScanObjectNN gates", "", "| gate | clean | seen | unseen | w(depth), clean |", "|---|---:|---:|---:|---:|"]
    for key in [f"seed {i}" for i in range(5)] + ["mean", "std"]:
        v = t1[key]
        L.append(f"| {key} | {v['clean']:.1f} | {v['seen']:.1f} | {v['unseen']:.1f} | {v['w_clean']:.2f} |")
    cs = summ(P["colour only"])
    L += ["", f"Colour only for reference: clean {cs['clean']:.1f}, seen {cs['seen']:.1f}, unseen {cs['unseen']:.1f}.", "",
          f"## Test 2: few labels (scene-disjoint 5 folds × {DRAWS} draws; labelled objects from training scenes only)", "",
          "| labels per class | method | clean | seen | unseen |", "|---|---|---:|---:|---:|"]
    for k in KS:
        for m in meth:
            v = t2[f"k={k}"][m]
            L.append(f"| {k} (≈{t2[f'k={k}']['labelled objects per draw (mean)']:.0f} objects) | {m} | {v['clean']:.1f} | {v['seen']:.1f} | {v['unseen']:.1f} |")
    L += ["", "Chosen values: " + "; ".join(
        f"k={k}: constant w {chosen[f'k={k}']['constant w: mean, min, max'][0]:.2f} "
        f"[{chosen[f'k={k}']['constant w: mean, min, max'][1]:.2f}–{chosen[f'k={k}']['constant w: mean, min, max'][2]:.2f}], "
        f"bias {chosen[f'k={k}']['bias b: mean, min, max'][0]:+.1f}" for k in KS) + ".", "",
          f"## Test 3: paired differences with 95% intervals ({B:,} resamples of scenes)", "",
          "| A − B | clean | seen | unseen |", "|---|---:|---:|---:|"]
    for name, v in t3.items():
        L.append(f"| {name} | " + " | ".join(f"{v[p]['diff_pp']:+.1f} [{v[p]['ci95'][0]:+.1f}, {v[p]['ci95'][1]:+.1f}]"
                                             for p in ("clean", "seen", "unseen")) + " |")
    (rd / "dttd_extra_tests.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
