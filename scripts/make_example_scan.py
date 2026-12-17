"""Make a small SYNTHETIC coloured scan (a wooden table: top + 4 legs, y up)
so the demo can run without the licensed ScanObjectNN data. Output demo/example_table.npz (xyz [P,3], rgb [P,3] 0..1).
Usage: ../project/.venv/Scripts/python.exe scripts/make_example_scan.py
"""
from pathlib import Path

import numpy as np

rng = np.random.default_rng(0)


def box_surface(cx, cy, cz, sx, sy, sz, n):
    """n points on the surface of an axis-aligned box (centre, size); y is up."""
    faces = rng.integers(0, 6, n)
    u, v = rng.random(n) - 0.5, rng.random(n) - 0.5
    p = np.zeros((n, 3))
    ax = faces // 2
    sign = np.where(faces % 2 == 0, -0.5, 0.5)
    other = [(1, 2), (0, 2), (0, 1)]
    size = np.array([sx, sy, sz])
    for a in range(3):
        m = ax == a
        p[m, a] = sign[m] * size[a]
        i, j = other[a]
        p[m, i] = u[m] * size[i]
        p[m, j] = v[m] * size[j]
    return p + np.array([cx, cy, cz])


parts = [box_surface(0, 0.72, 0, 1.2, 0.05, 0.8, 4000)]
for x in (-0.55, 0.55):
    for z in (-0.35, 0.35):
        parts.append(box_surface(x, 0.35, z, 0.06, 0.7, 0.06, 600))
xyz = np.concatenate(parts).astype(np.float32)
wood = np.array([0.55, 0.36, 0.2])
rgb = np.clip(wood + rng.normal(0, 0.04, (len(xyz), 3)), 0, 1).astype(np.float32)
out = Path(__file__).resolve().parents[1] / "demo/example_table.npz"
np.savez_compressed(out, xyz=xyz, rgb=rgb)
print(out, xyz.shape)
