"""P5: our depth + colour branches and the FROZEN gate (models/gate_seed0.npz, trained on ScanObjectNN only) on
DTTD-Mobile: a real iPhone RGB-D sensor and 18 new object classes. Pure transfer evaluation, nothing is fitted
on DTTD (temperatures and gate come from the frozen ScanObjectNN run).

Conditions: the same corruption code as the course run; 'clutter' is skipped (no background points kept for
DTTD). Conflict = colour views rendered from a partner object of another class (same rule as scripts/run_val.py).
Methods: depth only, colour only, equal weights (0.5, = 'average' in run_val.py), frozen gate (seed 0),
oracle per-object weight (upper bound, uses labels; 11 weights as in run_val.py).

Per-condition outputs cached in data/cache/dttd_ours/ (per-object log-probs and gate weights only).
Usage:  python pub/run_dttd_gate.py [--subset all|official_test] [--conditions clean:0 low_light:3 ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pub import guard  # noqa: E402
from pub.run_openshape_val import SEEN, UNSEEN, partner  # noqa: E402

CONDS = [c for c in SEEN + UNSEEN if c != "clutter:0"]


def accs(lpd, lpc, w, avail, y):
    import src.gate as G
    out = {"depth only": (lpd.argmax(1) == y).mean(), "colour only": (lpc.argmax(1) == y).mean(),
           "equal weights (0.5)": (G.fuse(lpd, lpc, np.where(avail, 0.5, 1.0)).argmax(1) == y).mean(),
           "frozen gate": (G.fuse(lpd, lpc, w).argmax(1) == y).mean()}
    hit = np.zeros(len(y), bool)
    for wf in np.linspace(0, 1, 11):
        hit |= G.fuse(lpd, lpc, np.where(avail, wf, 1.0)).argmax(1) == y
    out["oracle per-object weight (uses labels)"] = hit.mean()
    if not avail.any():
        out["colour only"] = float("nan")
    return {k: float(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["all", "official_test"], default="all")
    ap.add_argument("--conditions", nargs="*", default=CONDS)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--save-x", action="store_true", help="also store the 21 gate inputs per object (for retraining tests)")
    ap.add_argument("--min-free-gb", type=float, default=2.5, help="needed before the job starts")
    ap.add_argument("--min-free-gb-during", type=float, default=0.5,
                    help="stop between conditions below this (the job itself already holds ~1-1.5 GB)")
    args = ap.parse_args()
    guard.require(args.min_free_gb, "DTTD encoding")
    guard.low_priority()

    import torch
    import src.gate as G
    from pub import dttd_data
    from src import corruptions
    from src.encoder import COLOUR_TEMPLATE, DEPTH_TEMPLATE, Clip, class_prompts
    from src.render import Renderer

    gate, z = G.load_gate(ROOT / "models/gate_seed0.npz")
    t_d, t_c = float(z["t_d"]), float(z["t_c"])
    o = dttd_data.load(args.subset)
    y = o.label
    tag = "dttd_ours_x" if args.save_x else "dttd_ours"
    cache = ROOT / "data/cache" / tag / args.subset
    cache.mkdir(parents=True, exist_ok=True)
    clip = r = td = tc = None
    res = {}
    for spec in args.conditions:
        name, level = spec.split(":")
        level = int(level)
        out = cache / f"{name}_L{level}.npz"
        if not out.exists():
            guard.require(args.min_free_gb_during, spec, override=False)
            if clip is None:
                clip, r = Clip(), Renderer()
                td = clip.texts(class_prompts(o.classes, DEPTH_TEMPLATE)).cpu().numpy()
                tc = clip.texts(class_prompts(o.classes, COLOUR_TEMPLATE)).cpu().numpy()
            part = partner(y) if name == "conflict" else None
            n = len(y)
            LPD, LPC, W, ST, XS = [], [], [], [], []
            t0 = time.time()
            for s in range(0, n, args.batch):
                js = range(s, min(n, s + args.batch))
                xs, cs, cxs, ccs = [], [], [], []
                for j in js:
                    if name in ("clean", "colour_missing", "conflict"):
                        x, c = o.xyz[j], o.rgb[j]
                    else:
                        x, c = corruptions.apply(name, level, o.xyz[j], o.rgb[j], int(o.index[j]), 0)
                    xs.append(x); cs.append(c)
                    if name == "conflict":
                        cxs.append(o.xyz[part[j]]); ccs.append(o.rgb[part[j]])
                    else:
                        cxs.append(x); ccs.append(c)
                X, CX, CC = (torch.from_numpy(np.stack(a).astype(np.float32)) for a in (xs, cxs, ccs))
                b = len(xs)
                with torch.no_grad():
                    fd = clip.images(r.depth(X), normalise=False).view(b, r.num_views, -1).cpu().numpy().astype(np.float16)
                    fc = clip.images(r.colour(CX, CC), normalise=True).view(b, r.num_views, -1).cpu().numpy().astype(np.float16)
                cos_d, cos_c = G.per_view_cos(fd, td), G.per_view_cos(fc, tc)
                ld, lc = G.branch_logits_from_views(cos_d), G.branch_logits_from_views(cos_c)
                lpd, lpc = G.log_softmax(ld, t_d), G.log_softmax(lc, t_c)
                sd, sc = G.signals(fd, cos_d, lpd, ld, t_d), G.signals(fc, cos_c, lpc, lc, t_c)
                st = G.colour_stats(np.stack(ccs))
                avail = np.full(b, name != "colour_missing")
                xin = G.gate_inputs(sd, sc, lpd, lpc, st)
                XS.append(xin)
                W.append(gate.weight(xin, avail))
                LPD.append(lpd); LPC.append(lpc)
            sec = time.time() - t0
            np.savez(out, lpd=np.concatenate(LPD).astype(np.float32), lpc=np.concatenate(LPC).astype(np.float32),
                     w=np.concatenate(W).astype(np.float32), label=y, index=o.index,
                     avail=np.full(n, name != "colour_missing"),
                     **({"x": np.concatenate(XS).astype(np.float32), "scene": np.array(o.scene)} if args.save_x else {}))
            out.with_suffix(".json").write_text(json.dumps({"seconds": round(sec, 1), "ms_per_object": round(1000 * sec / n, 1)}))
            print(f"{spec:18s} {n} objects in {sec:.0f}s", flush=True)
        d = np.load(out)
        res[spec] = accs(d["lpd"], d["lpc"], d["w"], d["avail"], d["label"])
        res[spec]["mean gate weight on depth"] = float(d["w"].mean())
        print(f"{spec:18s} " + "  ".join(f"{k.split(' (')[0]} {100 * v:.1f}" for k, v in res[spec].items() if "weight on" not in k), flush=True)

    methods = [k for k in next(iter(res.values())) if "weight on" not in k]
    seen = [s for s in SEEN if s in res]
    unseen = [s for s in UNSEEN if s in res]
    summary = {"subset": args.subset, "objects": int(len(y)), "classes": o.classes, "conditions": res,
               "seen_mean": {m: float(np.nanmean([res[s][m] for s in seen])) for m in methods},
               "unseen_mean (no clutter)": {m: float(np.nanmean([res[s][m] for s in unseen])) for m in methods}}
    rd = ROOT / "results/pub"
    rd.mkdir(parents=True, exist_ok=True)
    (rd / f"{tag}_{args.subset}.json").write_text(json.dumps(summary, indent=1))
    head = "| condition | " + " | ".join(methods) + " | gate w(depth) |"
    lines = [f"# DTTD-Mobile ({args.subset}, {len(y)} objects, 18 classes): our branches + frozen gate", "",
             head, "|---|" + "---:|" * (len(methods) + 1)]
    for s, v in res.items():
        lines.append(f"| {s} | " + " | ".join(f"{100 * v[m]:.1f}" for m in methods) + f" | {v['mean gate weight on depth']:.2f} |")
    for lab, key in (("mean SEEN", "seen_mean"), ("mean UNSEEN (no clutter)", "unseen_mean (no clutter)")):
        lines.append(f"| **{lab}** | " + " | ".join(f"{100 * summary[key][m]:.1f}" for m in methods) + " | |")
    (rd / f"{tag}_{args.subset}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
