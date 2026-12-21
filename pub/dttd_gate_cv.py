"""Does reliability gating work on DTTD when the gate is trained ON THIS SENSOR? Scene-disjoint 5-fold test.

For each fold, a new gate (same architecture and settings as the frozen one: 21 inputs, hidden 32, L2 1e-4,
60 epochs, seeds 0-4) is trained on the SEEN conditions of the training scenes (rows with colour available, as in
scripts/run_val.py) and evaluated on the held-out scenes under all 21 conditions. Every object is evaluated
exactly once (when its scene is held out). Compared on the same objects with: depth only, colour only, equal
weights, the frozen ScanObjectNN gate, a confidence-only gate (first 8 inputs) trained the same way, and the oracle.

Needs data/cache/dttd_ours_x/all (run `pub/run_dttd_gate.py --save-x`). CPU only, a few minutes.
Output: results/pub/dttd_gate_cv.{json,md}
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

SEEDS = range(5)
CACHE = ROOT / "data/cache/dttd_ours_x/all"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    guard.low_priority()
    C = {s: dict(np.load(CACHE / f"{s.split(':')[0]}_L{s.split(':')[1]}.npz")) for s in CONDS}
    y = C["clean:0"]["label"]
    scene = C["clean:0"]["scene"]
    scenes = np.array(sorted(set(scene)))
    fold_of_scene = {sc: i % 5 for i, sc in enumerate(np.random.default_rng(0).permutation(scenes))}
    fold = np.array([fold_of_scene[s] for s in scene])
    frozen, _ = G.load_gate(ROOT / "models/gate_seed0.npz")
    seen = [s for s in SEEN if s in C]
    n = len(y)
    pred = {m: {s: np.zeros(n, bool) for s in CONDS} for m in
            ("depth only", "colour only", "equal weights (0.5)", "frozen ScanObjectNN gate",
             "conf-only gate trained on DTTD", "gate trained on DTTD", "oracle per-object weight (uses labels)")}
    for m in ("conf-only gate trained on DTTD", "gate trained on DTTD"):  # seed-mean hit rates, not booleans
        pred[m] = {s: np.zeros(n, np.float32) for s in CONDS}
    wmean = {s: np.zeros(n, np.float32) for s in CONDS}
    for k in range(5):
        tr, te = fold != k, fold == k
        rows = [(C[s]["x"][tr], C[s]["lpd"][tr], C[s]["lpc"][tr], C[s]["avail"][tr], y[tr]) for s in seen]
        x, ld, lc, av, yy = (np.concatenate([r[i] for r in rows]) for i in range(5))
        full = [G.train_gate(x[av], ld[av], lc[av], yy[av], hidden=32, l2=1e-4, seed=sd) for sd in SEEDS]
        conf = [G.train_gate(x[av][:, :8], ld[av], lc[av], yy[av], hidden=32, l2=1e-4, seed=sd) for sd in SEEDS]
        for s in CONDS:
            c = C[s]
            lpd, lpc, av_t, xt, yt = c["lpd"][te], c["lpc"][te], c["avail"][te], c["x"][te], y[te]
            hit = lambda lp: lp.argmax(1) == yt  # noqa: E731
            pred["depth only"][s][te] = hit(lpd)
            pred["colour only"][s][te] = hit(lpc) & av_t
            pred["equal weights (0.5)"][s][te] = hit(G.fuse(lpd, lpc, np.where(av_t, 0.5, 1.0)))
            pred["frozen ScanObjectNN gate"][s][te] = hit(G.fuse(lpd, lpc, frozen.weight(xt, av_t)))
            # seed-mean accuracy: average the per-seed hits (no vote across seeds)
            wf = np.mean([m.weight(xt, av_t) for m in full], 0)
            hf = np.mean([hit(G.fuse(lpd, lpc, m.weight(xt, av_t))) for m in full], 0)
            hc = np.mean([hit(G.fuse(lpd, lpc, m.weight(xt[:, :8], av_t))) for m in conf], 0)
            pred["gate trained on DTTD"][s][te] = hf
            pred["conf-only gate trained on DTTD"][s][te] = hc
            wmean[s][te] = wf
            o = np.zeros(te.sum(), bool)
            for w in np.linspace(0, 1, 11):
                o |= hit(G.fuse(lpd, lpc, np.where(av_t, w, 1.0)))
            pred["oracle per-object weight (uses labels)"][s][te] = o
        print(f"fold {k}: {int(te.sum())} test objects, {len(set(scene[te]))} scenes", flush=True)

    # per-object results (hit or seed-mean hit rate) for scene-bootstrap intervals (pub/dttd_extra_tests.py)
    np.savez(CACHE.parent / "cv_preds.npz", scene=scene, label=y,
             **{f"{m}|{s}": pred[m][s] for m in pred for s in CONDS}, **{f"w|{s}": wmean[s] for s in CONDS})
    res = {s: {m: float(pred[m][s].mean()) for m in pred} for s in CONDS}
    for s in CONDS:
        res[s]["mean weight on depth (DTTD gate)"] = float(wmean[s].mean())
    methods = list(pred)
    useen = [s for s in SEEN if s in res and s != "colour_missing:0"]
    uns = [s for s in UNSEEN if s in res]
    summary = {"objects": n, "scenes": len(scenes), "folds": 5, "seeds": len(SEEDS), "conditions": res,
               "seen_mean_without_camera_off": {m: float(np.mean([res[s][m] for s in useen])) for m in methods},
               "unseen_mean_no_clutter": {m: float(np.mean([res[s][m] for s in uns])) for m in methods}}
    # paired bootstrap over SCENES (objects within a scene are not independent): DTTD gate - colour only, clean
    rng = np.random.default_rng(0)
    a = pred["gate trained on DTTD"]["clean:0"].astype(float)
    b = pred["colour only"]["clean:0"].astype(float)
    per_scene = {sc: np.flatnonzero(scene == sc) for sc in scenes}
    diffs = []
    for _ in range(10000):
        pick = np.concatenate([per_scene[sc] for sc in rng.choice(scenes, len(scenes))])
        diffs.append(a[pick].mean() - b[pick].mean())
    summary["clean_gateDTTD_minus_colour_pp"] = {"mean": float(100 * (a.mean() - b.mean())),
                                                 "ci95": [float(100 * np.percentile(diffs, 2.5)), float(100 * np.percentile(diffs, 97.5))],
                                                 "bootstrap": "10,000 resamples of scenes"}
    rd = ROOT / "results/pub"
    (rd / "dttd_gate_cv.json").write_text(json.dumps(summary, indent=1))
    short = {"depth only": "depth", "colour only": "colour", "equal weights (0.5)": "equal",
             "frozen ScanObjectNN gate": "frozen gate", "conf-only gate trained on DTTD": "conf gate (DTTD)",
             "gate trained on DTTD": "gate (DTTD)", "oracle per-object weight (uses labels)": "oracle"}
    L = [f"# DTTD: gate trained on DTTD scenes (5-fold, scene-disjoint, {n} objects, {len(scenes)} scenes, 5 seeds)", "",
         "| condition | " + " | ".join(short[m] for m in methods) + " | w(depth), DTTD gate |", "|---|" + "---:|" * (len(methods) + 1)]
    for s in CONDS:
        L.append(f"| {s} | " + " | ".join(f"{100 * res[s][m]:.1f}" for m in methods) + f" | {res[s]['mean weight on depth (DTTD gate)']:.2f} |")
    for lab, key in (("mean SEEN (no camera-off)", "seen_mean_without_camera_off"), ("mean UNSEEN (no clutter)", "unseen_mean_no_clutter")):
        L.append(f"| **{lab}** | " + " | ".join(f"{100 * summary[key][m]:.1f}" for m in methods) + " | |")
    d = summary["clean_gateDTTD_minus_colour_pp"]
    L += ["", f"Clean, gate (DTTD) − colour only: {d['mean']:+.1f} pp, 95% CI [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}] ({d['bootstrap']})."]
    (rd / "dttd_gate_cv.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
