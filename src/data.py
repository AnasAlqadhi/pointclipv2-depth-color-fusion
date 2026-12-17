"""Load the converted ScanObjectNN objects (data/processed/scanobjectnn_rgb.h5) and the project splits.

Every object is resampled to a fixed number of points (default 2,048, the standard ScanObjectNN size, fixed a
priori) with a per-object seed, so the same object always gets the same points in every experiment.
Objects with fewer points than requested are padded by repeating points (harmless for both projections, which
keep the max depth per pixel).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
H5 = ROOT / "data/processed/scanobjectnn_rgb.h5"


@dataclass
class Objects:
    xyz: np.ndarray      # [N, P, 3] float32
    rgb: np.ndarray      # [N, P, 3] float32 in [0, 1]
    label: np.ndarray    # [N]
    file: list[str]
    scene: list[str]
    index: np.ndarray    # row index in the h5 file
    classes: list[str]


def split_indices(split: str) -> np.ndarray:
    """Row indices for 'train', 'val', 'trainval', 'test' or 'test_disjoint'."""
    with h5py.File(H5, "r") as h:
        files = [f.decode() for f in h["file"][:]]
        is_test = h["is_test"][:]
    row = {f: i for i, f in enumerate(files)}
    if split in ("train", "val"):
        rows = [l.split() for l in (ROOT / "splits/train_val_split.txt").read_text().splitlines() if l.strip()]
        return np.array(sorted(row[r[0]] for r in rows if r[2] == split))
    if split == "trainval":
        return np.flatnonzero(~is_test)
    if split == "test":
        return np.flatnonzero(is_test)
    if split == "test_disjoint":
        names = [l.split()[0] for l in (ROOT / "splits/test_scene_disjoint.txt").read_text().splitlines() if l.strip()]
        return np.array(sorted(row[n] for n in names))
    raise ValueError(split)


def load(split: str, n_points: int = 2048, source: str = "obj", seed: int = 0) -> Objects:
    """source 'obj' = object only; 'bg' = object with its surrounding background (clutter)."""
    idx = split_indices(split)
    with h5py.File(H5, "r") as h:
        classes = [c.decode() for c in h["class_names"][:]]
        cnt = h[f"{source}_count"][:]
        files = [f.decode() for f in h["file"][:]]
        scenes = [s.decode() for s in h["scene"][:]]
        label = h["label"][:]
        xyz = np.empty((len(idx), n_points, 3), np.float32)
        rgb = np.empty((len(idx), n_points, 3), np.float32)
        for j, i in enumerate(idx):
            k = int(cnt[i])
            rng = np.random.default_rng([seed, int(i)])
            sel = rng.choice(k, size=n_points, replace=k < n_points)
            xyz[j] = h[f"{source}_xyz"][i, :k][sel]
            rgb[j] = h[f"{source}_rgb"][i, :k][sel] / 255.0
    return Objects(xyz, rgb, label[idx].astype(np.int64), [files[i] for i in idx], [scenes[i] for i in idx], idx, classes)
