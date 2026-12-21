"""CPU-only checks for the publication-track helpers (no model weights loaded, no licensed data needed).
Run: python -m pytest -q pub/test_pub.py
"""
import numpy as np
import torch

from pub import openshape_wrapper as ow
from pub.run_openshape_val import ALL, SEEN, UNSEEN, partner, transfer_colour


def naive_fps(p, k):
    sel, d = [0], np.full(len(p), np.inf)
    for _ in range(k - 1):
        d = np.minimum(d, ((p - p[sel[-1]]) ** 2).sum(1))
        sel.append(int(d.argmax()))
    return np.array(sel)


def test_fps_shim_matches_naive():
    p = np.random.default_rng(0).normal(size=(2, 300, 3)).astype(np.float32)
    got = ow._fps(torch.from_numpy(p), 32).numpy()
    for b in range(2):
        assert (got[b] == naive_fps(p[b], 32)).all()
        assert len(set(got[b])) == 32


def test_dgl_shim_installed():
    import dgl.geometry
    assert dgl.geometry.farthest_point_sampler is ow._fps


def test_prep_shape_and_unit_ball():
    rng = np.random.default_rng(1)
    xyz, rgb = rng.normal(size=(500, 3)) * 5 + 3, rng.uniform(size=(500, 3))
    x = ow.prep(xyz, rgb, n=1000)
    assert x.shape == (6, 1000) and x.dtype == np.float32
    assert abs(np.linalg.norm(x[:3].T, axis=1).max() - 1) < 1e-5
    assert np.allclose(ow.prep(xyz, None, n=10)[3:], 0.4)


def test_y_swap():
    xyz = np.zeros((100, 3), np.float32)
    xyz[:, 1] = np.linspace(-1, 1, 100)          # spread along y only
    up = ow.prep(xyz, None, n=50, y_up=True)[:3].T
    assert np.abs(up[:, 2]).max() > 0.5 and np.allclose(up[:, 1], 0)
    keep = ow.prep(xyz, None, n=50, y_up=False)[:3].T
    assert np.abs(keep[:, 1]).max() > 0.5 and np.allclose(keep[:, 2], 0)


def test_transfer_colour_identity():
    rng = np.random.default_rng(2)
    xyz, rgb = rng.normal(size=(200, 3)), rng.uniform(size=(200, 3))
    assert np.allclose(transfer_colour(xyz, xyz, rgb), rgb)


def test_partner_other_class_and_conditions():
    y = np.repeat(np.arange(15), 4)
    p = partner(y)
    assert (y[p] != y).all()
    assert len(ALL) == 22 and set(SEEN).isdisjoint(UNSEEN)
