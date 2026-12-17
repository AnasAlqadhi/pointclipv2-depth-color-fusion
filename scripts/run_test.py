"""THE test run (T29-T34), zero-shot track. Refuses to run unless FREEZE.md exists. Run once.

Uses exactly the frozen choices: temperatures fitted on training objects, hyperparameters from
results/val/selection.json, seeds 0-4. Reports the official test split (587) and the unseen-scene subset (63).
Statistics: paired bootstrap over OBJECTS (each object's accuracy averaged over the conditions of a group),
10,000 resamples, seed 0.

Outputs results/test/summary.json, results/test/table.md, results/test/stats.md, results/test/per_object.npz
Usage (from practical/): ../project/.venv/Scripts/python.exe scripts/run_test.py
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
sys.path.insert(0, str(ROOT / "scripts"))
from run_val import ALL, SEEN, UNSEEN, Split  # noqa: E402
from src import data  # noqa: E402
from src import gate as G  # noqa: E402
from src.encoder import COLOUR_TEMPLATE, DEPTH_TEMPLATE, Clip, class_prompts  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
GROUPS_COLS = {"clean": ["clean:0"], "no camera": ["colour_missing:0"]}
for _n in ("low_light", "depth_noise", "dropout", "yaw", "colour_shift", "occlusion"):
    GROUPS_COLS[_n] = [f"{_n}:{l}" for l in (1, 2, 3)]
GROUPS_COLS["clutter*"], GROUPS_COLS["conflict*"] = ["clutter:0"], ["conflict:0"]


def correct_per_condition(method, S, model=None, w=None, groups=G.GROUPS):
    out = {}
    for spec in ALL:
        c = S.c[spec]
        lpd, lpc, av = c["lpd"], c["lpc"], c["avail"]
        if method == "depth_only":
            lp = lpd
        elif method == "colour_only":
            lp = np.where(av[:, None], lpc, -np.log(lpc.shape[1]))
        elif method == "fixed":
            lp = G.fuse(lpd, lpc, np.where(av, w, 1.0))
        elif method == "energy":
            lp = G.fuse(lpd, lpc, np.where(av, G.energy_weights(c["sd"], c["sc"]), 1.0))
        elif method == "gate":
            lp = G.fuse(lpd, lpc, model.weight(S.x(spec, groups), av))
        elif method == "gate_shuffled":
            lp = G.fuse(lpd, lpc, model.weight(S.x(spec, groups)[np.random.default_rng(123).permutation(len(S.y))], av))
        elif method == "oracle":
            hit = np.zeros(len(S.y), bool)
            for ww in np.linspace(0, 1, 11):
                hit |= G.fuse(lpd, lpc, np.where(av, ww, 1.0)).argmax(1) == S.y
            out[spec] = hit
            continue
        elif method == "probe":
            lp = G.probe_logits(model, c["probe_x"])
        out[spec] = lp.argmax(1) == S.y
    return out


def boot(a, b, n=10000, seed=0):
    d = a - b
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    bs = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    if not (ROOT / "FREEZE.md").exists():
        raise SystemExit("FREEZE.md missing: the design is not frozen; the test split may not be evaluated.")
    t0 = time.time()
    sel = json.loads((ROOT / "results/val/selection.json").read_text())
    hid, l2 = sel["gate"]["chosen"]["hidden"], sel["gate"]["chosen"]["l2"]
    w_fix, pl2 = sel["fixed_weight"]["chosen"], sel["probe"]["chosen"]["l2"]
    h = h5py.File(ROOT / "data/processed/scanobjectnn_rgb.h5", "r")
    classes = [c.decode() for c in h["class_names"][:]]
    clip = Clip()
    td = clip.texts(class_prompts(classes, DEPTH_TEMPLATE)).cpu().numpy()
    tc = clip.texts(class_prompts(classes, COLOUR_TEMPLATE)).cpu().numpy()
    del clip
    TR = Split("train", td, tc)
    TE = Split("test", td, tc, TR.t_d, TR.t_c)
    files = data.load("test").file
    disjoint = {l.split()[0] for l in (ROOT / "splits/test_scene_disjoint.txt").read_text().splitlines() if l.strip()}
    dmask = np.array([f in disjoint for f in files])

    def stack(groups):
        x = np.concatenate([TR.x(s, groups) for s in SEEN])
        ld = np.concatenate([TR.c[s]["lpd"] for s in SEEN])
        lc = np.concatenate([TR.c[s]["lpc"] for s in SEEN])
        av = np.concatenate([TR.c[s]["avail"] for s in SEEN])
        y = np.concatenate([TR.y for _ in SEEN])
        return x[av], ld[av], lc[av], y[av]

    corr = {}  # method -> list over seeds of {spec: bool[N]}
    corr["depth only"] = [correct_per_condition("depth_only", TE)]
    corr["colour only"] = [correct_per_condition("colour_only", TE)]
    corr["average"] = [correct_per_condition("fixed", TE, w=0.5)]
    corr["fixed weight"] = [correct_per_condition("fixed", TE, w=w_fix)]
    corr["QMF-style energy weight"] = [correct_per_condition("energy", TE)]
    corr["oracle (upper bound)"] = [correct_per_condition("oracle", TE)]
    variants = {"gate (all signals)": G.GROUPS, "conf-only gate (QMF-like)": ("conf",)}
    for g in G.GROUPS:
        variants[f"gate without {g}"] = tuple(x for x in G.GROUPS if x != g)
    for name, groups in variants.items():
        d = stack(groups)
        corr[name] = []
        for s in SEEDS:
            m = G.train_gate(*d, hidden=hid, l2=l2, seed=s)
            corr[name].append(correct_per_condition("gate", TE, m, groups=groups))
            if name == "gate (all signals)":
                corr.setdefault("control: shuffled signals", []).append(correct_per_condition("gate_shuffled", TE, m))
    px = np.concatenate([TR.c[s]["probe_x"] for s in SEEN])
    py = np.concatenate([TR.y for _ in SEEN])
    corr["closed-set concat probe"] = [correct_per_condition("probe", TE, G.train_probe(px, py, len(classes), l2=pl2, seed=s))
                                       for s in SEEDS]

    def acc(name, specs, mask):
        return [float(np.mean([r[s][mask].mean() for s in specs])) for r in corr[name]]

    out = {"n_test": int(len(TE.y)), "n_disjoint": int(dmask.sum()), "selection": sel, "results": {}, "stats": {}}
    for subset, mask in (("official_587", np.ones(len(TE.y), bool)), ("unseen_scenes_63", dmask)):
        res = {}
        for name in corr:
            res[name] = {g: acc(name, v, mask) for g, v in GROUPS_COLS.items()}
            res[name]["seen mean"] = acc(name, SEEN, mask)
            res[name]["unseen mean"] = acc(name, UNSEEN, mask)
        out["results"][subset] = res
        st = {}
        gate_obj = {k: np.mean([np.mean([r[s][mask] for s in specs], 0) for r in corr["gate (all signals)"]], 0)
                    for k, specs in (("clean", ["clean:0"]), ("seen", SEEN), ("unseen", UNSEEN))}
        for base in ("depth only", "colour only", "average", "fixed weight", "QMF-style energy weight",
                     "conf-only gate (QMF-like)", "control: shuffled signals"):
            st[base] = {}
            for k, specs in (("clean", ["clean:0"]), ("seen", SEEN), ("unseen", UNSEEN)):
                b = np.mean([np.mean([r[s][mask] for s in specs], 0) for r in corr[base]], 0)
                st[base][k] = boot(gate_obj[k], b)
        out["stats"][subset] = st
    out["seconds"] = round(time.time() - t0, 1)
    od = ROOT / "results/test"
    od.mkdir(parents=True, exist_ok=True)
    (od / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    np.savez_compressed(od / "per_object.npz", **{f"{m}|{i}|{s}": r[s] for m, rs in corr.items() for i, r in enumerate(rs) for s in ALL})
    lines = []
    for subset, res in out["results"].items():
        lines += [f"## Test accuracy (%), {subset}. Learned rows: mean of 5 seeds.", "",
                  "| method | " + " | ".join(GROUPS_COLS) + " | seen mean | unseen mean |", "|" + "---|" * (len(GROUPS_COLS) + 3)]
        for name, r in res.items():
            lines.append(f"| {name} | " + " | ".join(f"{100 * np.mean(r[g]):.1f}" for g in list(GROUPS_COLS) + ["seen mean", "unseen mean"]) + " |")
        lines.append("")
    (od / "table.md").write_text("\n".join(lines), encoding="utf-8")
    sl = []
    for subset, st in out["stats"].items():
        sl += [f"## Gate minus baseline (pp), {subset}, paired bootstrap over objects, 95% interval", "",
               "| baseline | clean | seen | unseen |", "|---|---|---|---|"]
        for base, r in st.items():
            sl.append(f"| {base} | " + " | ".join(f"{100 * r[k][0]:+.1f} [{100 * r[k][1]:+.1f}, {100 * r[k][2]:+.1f}]" for k in ("clean", "seen", "unseen")) + " |")
        sl.append("")
    (od / "stats.md").write_text("\n".join(sl), encoding="utf-8")
    print("\n".join(lines + sl))


if __name__ == "__main__":
    main()
