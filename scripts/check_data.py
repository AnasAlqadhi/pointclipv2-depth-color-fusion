"""Sanity checks on data/processed/scanobjectnn_rgb.h5 (made by scripts/convert_raw.py).

Checks: object counts per split and class, point counts, finite coordinates, colour statistics, object-mask
fraction, and that the validation split only uses training objects. Saves results/data_check.json and a figure
with a few coloured example objects (train split only), rendered from above and from the side.

Usage (from practical/): ../project/.venv/Scripts/python.exe scripts/check_data.py
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    h = h5py.File(ROOT / "data/processed/scanobjectnn_rgb.h5", "r")
    classes = [c.decode() for c in h["class_names"][:]]
    label, is_test = h["label"][:], h["is_test"][:]
    files = [f.decode() for f in h["file"][:]]
    oc, bc = h["obj_count"][:], h["bg_count"][:]
    n = len(label)

    split_rows = [l.split() for l in (ROOT / "splits/train_val_split.txt").read_text().splitlines() if l.strip()]
    val_files = {r[0] for r in split_rows if r[2] == "val"}
    test_files = {f for f, t in zip(files, is_test) if t}

    rgb_means, rgb_stds, grey_frac, mask_frac, finite = [], [], [], [], True
    for i in range(n):
        k = oc[i]
        xyz = h["obj_xyz"][i, :k]
        rgb = h["obj_rgb"][i, :k].astype(np.float32)
        finite &= bool(np.isfinite(xyz).all())
        rgb_means.append(rgb.mean(0))
        rgb_stds.append(rgb.std(0).mean())
        grey_frac.append(float((rgb.max(1) - rgb.min(1) < 10).mean()))  # near-grey points
        kb = bc[i]
        mask_frac.append(float(h["bg_mask"][i, :kb].mean()))

    per_class = {classes[c]: {"train": int(((label == c) & ~is_test).sum()), "test": int(((label == c) & is_test).sum())}
                 for c in range(len(classes))}
    summary = {
        "objects": n, "test": int(is_test.sum()), "train": int((~is_test).sum()),
        "val_objects_in_file": len(val_files & set(files)),
        "val_overlaps_test": len(val_files & test_files),
        "all_xyz_finite": finite,
        "object_points_kept": {"min": int(oc.min()), "median": float(np.median(oc)), "max": int(oc.max()),
                               "below_1024": int((oc < 1024).sum()), "below_2048": int((oc < 2048).sum())},
        "object_fraction_in_bg_set": {"min": float(np.min(mask_frac)), "median": float(np.median(mask_frac)),
                                      "max": float(np.max(mask_frac))},
        "rgb_mean_over_objects": np.mean(rgb_means, 0).round(1).tolist(),
        "rgb_within_object_std_median": float(np.median(rgb_stds)),
        "near_grey_point_fraction_median": float(np.median(grey_frac)),
        "per_class": per_class,
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "data_check.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_class"}, indent=2))

    # one training example per class for the first 8 classes, top and side views
    figdir = out / "figures"
    figdir.mkdir(exist_ok=True)
    picks = []
    for c in range(8):
        idx = np.flatnonzero((label == c) & ~is_test)
        picks.append(int(idx[0]))
    fig, axes = plt.subplots(2, 8, figsize=(20, 5.5))
    for j, i in enumerate(picks):
        k = oc[i]
        xyz, rgb = h["obj_xyz"][i, :k], h["obj_rgb"][i, :k] / 255.0
        for r, (a, b) in enumerate([(0, 1), (0, 2)]):
            ax = axes[r, j]
            ax.scatter(xyz[:, a], xyz[:, b], c=rgb, s=0.5)
            ax.set_aspect("equal")
            ax.axis("off")
        axes[0, j].set_title(f"{classes[label[i]]}\n{files[i]}", fontsize=8)
    fig.suptitle("ScanObjectNN raw objects with their own colours (train split; rows: two projections)")
    fig.tight_layout()
    fig.savefig(figdir / "data_examples_rgb.png", dpi=110)
    print("figure:", figdir / "data_examples_rgb.png")


if __name__ == "__main__":
    main()
