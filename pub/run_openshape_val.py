"""P6: OpenShape zero-shot under the SAME conditions as our method, on the VALIDATION split.

Publication track only; the frozen course results are not touched. The test split is refused here: using it for
the paper needs a new written freeze first (AGENTS.md).

Same objects, same per-object point sampling (data.load, 2,048 points, seed 0) and the same corruption code
(src/corruptions.py) as our pipeline, so differences come from the model, not the inputs.
OpenShape takes one coloured point cloud, so the fusion-level conditions become:
  colour_missing  colour channel set to 0.4 grey (OpenShape's own convention for missing colour)
  conflict        colour taken from the partner object (run_val.partner, same seed): each point gets the colour of
                  the nearest partner point after both objects are centred and scaled to the unit ball
  clutter         background points kept (data.load(source='bg')), as in our pipeline

Resumable: features per condition are cached in data/cache/openshape_<model>/<split>/ (gitignored).
Usage:  python pub/run_openshape_val.py --model b32         (then --model g14)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pub import guard  # noqa: E402

SEEN = ["clean:0", "colour_missing:0"] + [f"{n}:{l}" for n in ("low_light", "depth_noise", "dropout", "yaw") for l in (1, 2, 3)]
UNSEEN = [f"{n}:{l}" for n in ("colour_shift", "occlusion") for l in (1, 2, 3)] + ["clutter:0", "conflict:0"]
ALL = SEEN + UNSEEN  # same lists as scripts/run_val.py (copied to avoid importing it)


def partner(label: np.ndarray, seed: int = 0) -> np.ndarray:
    """Copy of scripts/run_val.partner (same seed -> same partner objects)."""
    rng = np.random.default_rng(seed)
    out = np.empty(len(label), int)
    for j, y in enumerate(label):
        out[j] = rng.choice(np.flatnonzero(label != y))
    return out


def _unit(p: np.ndarray) -> np.ndarray:
    p = p - p.mean(0)
    r = np.linalg.norm(p, axis=1).max()
    return p / r if r > 1e-6 else p


def transfer_colour(xyz: np.ndarray, xyz_src: np.ndarray, rgb_src: np.ndarray) -> np.ndarray:
    _, nn = cKDTree(_unit(xyz_src)).query(_unit(xyz))
    return rgb_src[nn]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["b32", "g14"], default="b32")
    ap.add_argument("--split", choices=["val", "train", "dttd_all"], default="val",
                    help="dttd_all = every DTTD-Mobile object (pub/convert_dttd.py); b32 only, no clutter")
    ap.add_argument("--points", type=int, default=2048, help="points loaded per object (ours: 2048)")
    ap.add_argument("--no-y-swap", action="store_true", help="do not swap y/z (only if the smoke test says so)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--min-free-gb", type=float, default=2.5, help="needed before the job starts")
    ap.add_argument("--min-free-gb-during", type=float, default=0.5,
                    help="stop between conditions below this (the job itself already holds ~1-1.5 GB)")
    ap.add_argument("--conditions", nargs="*", default=ALL)
    args = ap.parse_args()

    dttd = args.split == "dttd_all"
    if dttd:
        if args.model == "g14":
            raise SystemExit("g14 needs OpenShape's pre-computed bigG text features, which exist only for the ScanObjectNN classes")
        args.conditions = [c for c in args.conditions if c != "clutter:0"]
    guard.require(args.min_free_gb, f"OpenShape {args.model}")
    guard.low_priority()
    from pub import openshape_wrapper as ow
    from src import corruptions, data

    tag = f"openshape_{args.model}" + ("" if args.points == 2048 else f"_p{args.points}") + ("_noswap" if args.no_y_swap else "")
    cache = ROOT / "data/cache" / tag / args.split
    cache.mkdir(parents=True, exist_ok=True)
    if dttd:
        import h5py
        with h5py.File(ROOT / "data/processed/dttd2_objects.h5", "r") as h:
            classes = [c.decode() for c in h["class_names"][:]]
    else:
        classes = ow.CLASSES_OPENSHAPE
    text = ow.text_features(args.model, classes)  # first, so the CLIP text model is freed before anything else loads
    model = None
    loaded = {}
    res = {}
    for spec in args.conditions:
        name, level = spec.split(":")
        level = int(level)
        out = cache / f"{name}_L{level}.npz"
        if not out.exists():
            guard.require(args.min_free_gb_during, spec, override=False)
            source = "bg" if name == "clutter" else "obj"
            if source not in loaded:
                if dttd:
                    from pub import dttd_data
                    loaded[source] = dttd_data.load("all", n_points=args.points)
                else:
                    loaded[source] = data.load(args.split, n_points=args.points, source=source)
            o = loaded[source]
            if model is None:
                model = ow.load_encoder(args.model)
            xs, cs = [], []
            part = partner(o.label) if name == "conflict" else None
            for j in range(len(o.label)):
                if name in ("clean", "clutter", "colour_missing", "conflict"):
                    x, c = o.xyz[j], o.rgb[j]
                else:
                    x, c = corruptions.apply(name, level, o.xyz[j], o.rgb[j], int(o.index[j]), 0)
                if name == "conflict":
                    c = transfer_colour(x, o.xyz[part[j]], o.rgb[part[j]])
                xs.append(x)
                cs.append(c)
            t0 = time.time()
            f = ow.encode(model, np.stack(xs), None if name == "colour_missing" else np.stack(cs),
                          batch=args.batch, y_up=not args.no_y_swap)
            sec = time.time() - t0
            np.savez(out, feat=f.astype(np.float16), label=o.label, index=o.index)
            out.with_suffix(".json").write_text(json.dumps({"seconds": round(sec, 1), "ms_per_object": round(1000 * sec / len(f), 1)}))
            print(f"{spec:18s} encoded {len(f)} objects in {sec:.0f}s", flush=True)
        z = np.load(out)
        res[spec] = float((ow.logits(z["feat"].astype(np.float32), text).argmax(1) == z["label"]).mean())
        print(f"{spec:18s} acc {100 * res[spec]:5.1f}%", flush=True)

    seen = [res[s] for s in SEEN if s in res]
    unseen = [res[s] for s in UNSEEN if s in res]
    summary = {"model": args.model, "split": args.split, "points": args.points, "y_swap": not args.no_y_swap,
               "acc": res, "seen_mean": float(np.mean(seen)) if seen else None,
               "unseen_mean": float(np.mean(unseen)) if unseen else None}
    rdir = ROOT / "results/pub"
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / f"{tag}_{args.split}.json").write_text(json.dumps(summary, indent=1))
    lines = [f"# OpenShape {args.model} zero-shot, {args.split} ({len(res)} conditions)", "",
             "| condition | accuracy % |", "|---|---:|"] + [f"| {k} | {100 * v:.1f} |" for k, v in res.items()]
    if seen:
        lines.append(f"| **mean SEEN** | {100 * summary['seen_mean']:.1f} |")
    if unseen:
        lines.append(f"| **mean UNSEEN** | {100 * summary['unseen_mean']:.1f} |")
    (rdir / f"{tag}_{args.split}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
