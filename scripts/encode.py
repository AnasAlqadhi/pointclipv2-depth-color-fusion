"""Encode objects once per (split, condition, level) with frozen CLIP, both branches, all 10 views.

Saves data/cache/<split>/<condition>_L<level>[_bg].npz with
    depth  [N, 10, 512] float16   (absent for colour-only conditions: reuse the clean depth features)
    colour [N, 10, 512] float16
    label [N], index [N] (row in the h5 file)
plus timing (seconds, images encoded). The test split is refused unless FREEZE.md exists (design frozen, D3).

Usage (from practical/):
    ../project/.venv/Scripts/python.exe scripts/encode.py --split val --conditions clean low_light:1 ...
    ../project/.venv/Scripts/python.exe scripts/encode.py --split train --all
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import corruptions, data  # noqa: E402
from src.encoder import Clip  # noqa: E402
from src.render import Renderer  # noqa: E402

ALL = ["clean:0", "clutter:0"] + [f"{n}:{l}" for n in corruptions.POINT_CORRUPTIONS for l in (1, 2, 3)]


def lower_priority():
    if sys.platform == "win32":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--conditions", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--n-points", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.split == "test" and not (ROOT / "FREEZE.md").exists():
        raise SystemExit("Refusing to encode the test split: write FREEZE.md first (design freeze, D3/T28).")
    lower_priority()
    conds = ALL if args.all else args.conditions

    renderer, clip = Renderer(), Clip()
    out_dir = ROOT / "data/cache" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    loaded = {}
    for spec in conds:
        name, level = spec.split(":") if ":" in spec else (spec, "0")
        level = int(level)
        source = "bg" if name == "clutter" else "obj"
        out = out_dir / f"{name}_L{level}.npz"
        if out.exists() and not args.overwrite:
            print("exists, skip:", out.name)
            continue
        if source not in loaded:
            loaded[source] = data.load(args.split, n_points=args.n_points, source=source, seed=args.seed)
        obj = loaded[source]
        n = len(obj.label)
        colour_only = name in corruptions.COLOUR_ONLY
        dfeat = None if colour_only else np.empty((n, renderer.num_views, 512), np.float16)
        cfeat = np.empty((n, renderer.num_views, 512), np.float16)
        t0, images = time.time(), 0
        torch.cuda.reset_peak_memory_stats()
        for s in range(0, n, args.batch):
            xs, cs = [], []
            for j in range(s, min(n, s + args.batch)):
                kind = "clean" if name == "clutter" else name
                x, c = corruptions.apply(kind, max(level, 1), obj.xyz[j], obj.rgb[j], int(obj.index[j]), args.seed)
                xs.append(x)
                cs.append(c)
            xt, ct = torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(cs))
            b = len(xs)
            if dfeat is not None:
                f = clip.images(renderer.depth(xt), normalise=False)
                dfeat[s:s + b] = f.view(b, renderer.num_views, -1).cpu().numpy()
                images += f.shape[0]
            f = clip.images(renderer.colour(xt, ct), normalise=True)
            cfeat[s:s + b] = f.view(b, renderer.num_views, -1).cpu().numpy()
            images += f.shape[0]
        torch.cuda.synchronize()
        sec = time.time() - t0
        payload = {"colour": cfeat, "label": obj.label, "index": obj.index}
        if dfeat is not None:
            payload["depth"] = dfeat
        np.savez(out, **payload)
        info = {"split": args.split, "condition": name, "level": level, "objects": n, "images": images,
                "seconds": round(sec, 2), "ms_per_object": round(1000 * sec / n, 2),
                "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                "n_points": args.n_points, "seed": args.seed, "batch": args.batch}
        out.with_suffix(".json").write_text(json.dumps(info))
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
