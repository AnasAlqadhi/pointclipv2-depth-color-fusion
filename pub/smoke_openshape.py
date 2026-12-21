"""Smoke test for the OpenShape wrapper on a VALIDATION sample (never the test split).

Checks that the models load, and which axis convention (y_up swap or not) matches our converted data.
Usage: python pub/smoke_openshape.py [b32|g14] [n_objects]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pub import guard  # noqa: E402

guard.require(2.5, "the smoke test")
guard.low_priority()
from pub import openshape_wrapper as ow  # noqa: E402
from src import data  # noqa: E402

which = sys.argv[1] if len(sys.argv) > 1 else "g14"
n_obj = int(sys.argv[2]) if len(sys.argv) > 2 else 128

objs = data.load("val", n_points=2048)  # same points as our pipeline and run_openshape_val.py
assert objs.classes == ow.CLASSES_OPENSHAPE, (objs.classes, ow.CLASSES_OPENSHAPE)
sel = np.sort(np.random.default_rng(0).choice(len(objs.label), n_obj, replace=False))
xyz, rgb, y = objs.xyz[sel], objs.rgb[sel], objs.label[sel]

t0 = time.time()
model = ow.load_encoder(which)
text = ow.text_features(which, objs.classes)
print(f"{which}: loaded in {time.time() - t0:.1f}s, text {text.shape}")

out = {"model": which, "objects": n_obj, "split": "val", "runs": []}
for y_up in (True, False):
    for colour in (True, False):
        t0 = time.time()
        f = ow.encode(model, xyz, rgb if colour else None, y_up=y_up)
        acc = (ow.logits(f, text).argmax(1) == y).mean() * 100
        ms = (time.time() - t0) / n_obj * 1000
        out["runs"].append({"y_up": y_up, "colour": colour, "acc": round(float(acc), 1), "ms_per_object": round(ms, 1)})
        print(f"y_up={y_up!s:5} colour={colour!s:5} acc={acc:5.1f}%  ({ms:.0f} ms/obj)", flush=True)
best = max((r for r in out["runs"] if r["colour"]), key=lambda r: r["acc"])
out["use_y_swap"] = best["y_up"]  # decided on validation only
d = Path(__file__).resolve().parents[1] / "results/pub"
d.mkdir(parents=True, exist_ok=True)
(d / f"smoke_{which}.json").write_text(json.dumps(out, indent=1))
print("use_y_swap =", out["use_y_swap"])
