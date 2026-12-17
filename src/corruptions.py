"""Degraded inputs a robot meets in use. Each takes one object's (xyz [P,3], rgb [P,3] in [0,1]) and returns a new
pair with the same number of points. Every corruption is deterministic given (seed, object index).

Which ones the gate may see during training and which are held out (unseen) is fixed in DECISIONS.md (D6)
before any gate is trained. Severity levels 1-3 were fixed a priori, before any result.

Camera side (colour only; geometry and the depth branch are unchanged):
  low_light     the image gets dark and noisy (unknown to the system)
  colour_shift  wrong white balance / tinted light (unknown to the system)
Depth side (geometry; changes both renders, because the colour image is formed from the scan points):
  depth_noise   sensor noise on the 3D positions
  dropout       sparse scan: only a fraction of the points survive
  occlusion     part of the object is hidden: points beyond a random plane are removed
  yaw           the object is turned about the vertical (+Y) axis by a random angle
Handled elsewhere (not point transforms):
  colour_missing  camera off: the system KNOWS colour is absent (availability flag)  -> fusion level
  conflict        colour comes from a different object of another class (association/calibration error) -> fusion level
  clutter         background points left in (segmentation failure)                    -> data.load(source='bg')
"""
from __future__ import annotations

import numpy as np

UP = 1  # +Y is vertical (checked by eye in results/figures/render_examples_val.png; same as the research project)

SEVERITY = {
    "low_light": [(0.35, 0.02), (0.15, 0.04), (0.06, 0.06)],   # (brightness gain, noise std)
    "colour_shift": [0.15, 0.30, 0.50],                         # max per-channel gain change
    "depth_noise": [0.01, 0.02, 0.04],                          # noise std as a fraction of object size
    "dropout": [0.50, 0.25, 0.10],                              # fraction of points kept
    "occlusion": [0.20, 0.35, 0.50],                            # fraction of points removed
    "yaw": [30.0, 90.0, 180.0],                                 # max |angle| in degrees (uniform)
}
POINT_CORRUPTIONS = list(SEVERITY)
COLOUR_ONLY = {"low_light", "colour_shift"}


def _rng(seed: int, idx: int, name: str) -> np.random.Generator:
    return np.random.default_rng([seed, idx, sum(map(ord, name))])


def _resample(xyz, rgb, keep: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    keep = np.flatnonzero(keep) if keep.dtype == bool else keep
    if len(keep) == 0:
        keep = np.array([0])
    sel = keep[rng.choice(len(keep), size=len(xyz), replace=True)]
    return xyz[sel], rgb[sel]


def rotate_yaw(xyz: np.ndarray, deg: float) -> np.ndarray:
    a, b = [i for i in range(3) if i != UP]
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    out = xyz.copy()
    out[:, a] = c * xyz[:, a] - s * xyz[:, b]
    out[:, b] = s * xyz[:, a] + c * xyz[:, b]
    return out


def apply(name: str, level: int, xyz: np.ndarray, rgb: np.ndarray, idx: int, seed: int = 0):
    """Return corrupted (xyz, rgb). level is 1, 2 or 3."""
    if name == "clean":
        return xyz, rgb
    p = SEVERITY[name][level - 1]
    rng = _rng(seed, idx, f"{name}{level}")
    xyz, rgb = xyz.astype(np.float32), rgb.astype(np.float32)
    if name == "low_light":
        gain, noise = p
        return xyz, np.clip(rgb * gain + rng.normal(0, noise, rgb.shape), 0, 1).astype(np.float32)
    if name == "colour_shift":
        g = 1 + rng.uniform(-p, p, 3)
        return xyz, np.clip(rgb * g, 0, 1).astype(np.float32)
    size = float(np.ptp(xyz, axis=0).max())
    if name == "depth_noise":
        return (xyz + rng.normal(0, p * size, xyz.shape)).astype(np.float32), rgb
    if name == "dropout":
        keep = rng.choice(len(xyz), size=max(1, int(round(p * len(xyz)))), replace=False)
        return _resample(xyz, rgb, keep, rng)
    if name == "occlusion":
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        proj = (xyz - xyz.mean(0)) @ d
        cut = np.quantile(proj, 1 - p)
        return _resample(xyz, rgb, proj < cut, rng)
    if name == "yaw":
        return rotate_yaw(xyz, float(rng.uniform(-p, p))).astype(np.float32), rgb
    raise ValueError(name)
