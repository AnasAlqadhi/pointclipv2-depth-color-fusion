"""Load data/processed/dttd2_objects.h5 (made by pub/convert_dttd.py) in the same form as src.data.load.

Same per-object sampling rule as src/data.py: a fixed number of points per object (2,048), seed [seed, row].
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from src.data import Objects

ROOT = Path(__file__).resolve().parents[1]
H5 = ROOT / "data/processed/dttd2_objects.h5"


def load(subset: str = "all", n_points: int = 2048, seed: int = 0, h5: Path = H5) -> Objects:
    """subset: 'all', 'official_test' (frames in the official test list) or 'not_test'."""
    with h5py.File(h5, "r") as h:
        classes = [c.decode() for c in h["class_names"][:]]
        cnt = h["obj_count"][:]
        is_test = h["is_test"][:]
        idx = {"all": np.arange(len(cnt)), "official_test": np.flatnonzero(is_test),
               "not_test": np.flatnonzero(~is_test)}[subset]
        files = [f.decode() for f in h["file"][:]]
        scenes = [s.decode() for s in h["scene"][:]]
        label = h["label"][:]
        xyz = np.empty((len(idx), n_points, 3), np.float32)
        rgb = np.empty((len(idx), n_points, 3), np.float32)
        for j, i in enumerate(idx):
            k = int(cnt[i])
            sel = np.random.default_rng([seed, int(i)]).choice(k, size=n_points, replace=k < n_points)
            xyz[j] = h["obj_xyz"][i, :k][sel]
            rgb[j] = h["obj_rgb"][i, :k][sel] / 255.0
    return Objects(xyz, rgb, label[idx].astype(np.int64), [files[i] for i in idx], [scenes[i] for i in idx], idx, classes)
