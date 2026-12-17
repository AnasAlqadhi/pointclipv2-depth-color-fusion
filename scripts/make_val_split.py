"""Carve a validation split from the official ScanObjectNN training objects, grouped by scene.

No scene appears in both train and validation, so the validation score is not inflated by near-duplicate
objects from the same room. Uses training objects only; the official test objects are never read.

Rule (fixed before looking at any model output): shuffle training scenes with seed s, take scenes until
about --frac of the training objects are in validation. Use the first seed s = 0, 1, 2, ... for which every
class has at least --min-per-class validation objects. The chosen seed is written to the output.

Output: splits/train_val_split.txt  (one row per training object: '<file> <label> <train|val>')
        splits/train_val_split.json (summary)
Usage (from practical/): ../project/.venv/Scripts/python.exe scripts/make_val_split.py
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--min-per-class", type=int, default=5)
    ap.add_argument("--max-seed", type=int, default=100)
    args = ap.parse_args()

    meta = ROOT / "data/meta"
    classes = [c.strip() for c in (meta / "shape_names_ext.txt").read_text().splitlines() if c.strip()]
    scene_of = {}
    for line in (meta / "object_labels.txt").read_text().splitlines():
        p = line.split()
        if len(p) >= 4:
            scene_of[f"{p[0]}_{p[1]}.bin"] = p[0]
    train = []
    for line in (meta / "main_split.txt").read_text().splitlines():
        p = line.split()
        if p and not (len(p) > 2 and p[2] == "t"):
            train.append((p[0], int(p[1]), scene_of[p[0]]))

    by_scene = collections.defaultdict(list)
    for f, lab, sc in train:
        by_scene[sc].append((f, lab))
    scenes = sorted(by_scene)
    target = args.frac * len(train)

    for seed in range(args.max_seed):
        order = np.random.default_rng(seed).permutation(len(scenes))
        val_scenes, n = set(), 0
        for k in order:
            if n >= target:
                break
            val_scenes.add(scenes[k])
            n += len(by_scene[scenes[k]])
        per_class = collections.Counter(lab for f, lab, sc in train if sc in val_scenes)
        if all(per_class[c] >= args.min_per_class for c in range(len(classes))):
            break
    else:
        raise SystemExit("no seed satisfied the class-coverage rule")

    out = ROOT / "splits"
    out.mkdir(exist_ok=True)
    rows = [f"{f} {lab} {'val' if sc in val_scenes else 'train'}" for f, lab, sc in train]
    (out / "train_val_split.txt").write_text("\n".join(rows) + "\n")
    train_pc = collections.Counter(lab for f, lab, sc in train if sc not in val_scenes)
    summary = {
        "rule": f"first seed with >= {args.min_per_class} val objects per class; scenes until >= {args.frac:.0%} of train",
        "seed": seed,
        "train_objects": sum(train_pc.values()), "val_objects": sum(per_class.values()),
        "train_scenes": len(scenes) - len(val_scenes), "val_scenes": len(val_scenes),
        "per_class": {classes[c]: {"train": train_pc[c], "val": per_class[c]} for c in range(len(classes))},
    }
    (out / "train_val_split.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
