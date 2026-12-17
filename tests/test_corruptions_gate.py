"""CPU tests for corruptions, reliability signals and fusion."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import corruptions as C  # noqa: E402
from src import gate as G  # noqa: E402


def _obj(n=2048, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1, 1, (n, 3)).astype(np.float32), rng.uniform(0, 1, (n, 3)).astype(np.float32)


@pytest.mark.parametrize("name", C.POINT_CORRUPTIONS)
@pytest.mark.parametrize("level", [1, 2, 3])
def test_corruptions_keep_shape_range_and_are_deterministic(name, level):
    xyz, rgb = _obj()
    a = C.apply(name, level, xyz, rgb, idx=7)
    b = C.apply(name, level, xyz, rgb, idx=7)
    assert a[0].shape == xyz.shape and a[1].shape == rgb.shape
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert a[1].min() >= 0 and a[1].max() <= 1


def test_colour_only_corruptions_leave_geometry_alone():
    xyz, rgb = _obj()
    for name in C.COLOUR_ONLY:
        out = C.apply(name, 2, xyz, rgb, idx=1)
        assert np.array_equal(out[0], xyz)


def test_low_light_is_darker_with_severity():
    xyz, rgb = _obj()
    b = [C.apply("low_light", l, xyz, rgb, idx=3)[1].mean() for l in (1, 2, 3)]
    assert rgb.mean() > b[0] > b[1] > b[2]


def test_yaw_keeps_height_and_distances():
    xyz, rgb = _obj()
    r = C.rotate_yaw(xyz, 37.0)
    assert np.allclose(r[:, C.UP], xyz[:, C.UP])
    assert np.allclose(np.linalg.norm(r, axis=1), np.linalg.norm(xyz, axis=1), atol=1e-5)


def test_occlusion_removes_one_side():
    xyz, rgb = _obj(4000)
    out, _ = C.apply("occlusion", 3, xyz, rgb, idx=2)
    # half the points removed, then resampled: far fewer distinct points survive
    assert len(np.unique(out, axis=0)) <= 0.55 * len(xyz)


def test_signals_confident_vs_flat():
    k, v, c = 5, 10, 8
    rng = np.random.default_rng(0)
    text = np.eye(k, c, dtype=np.float32)
    sharp = np.tile(text[0], (1, v, 1))          # every view points at class 0
    flat = rng.normal(size=(1, v, c)).astype(np.float32)
    flat /= np.linalg.norm(flat, axis=-1, keepdims=True)
    out = {}
    for name, f in (("sharp", sharp), ("flat", flat)):
        cos = G.per_view_cos(f, text)
        lg = G.branch_logits_from_views(cos)
        lp = G.log_softmax(lg, 10.0)
        out[name] = G.signals(f, cos, lp, lg, 10.0)
    assert out["sharp"]["view_agree"][0] == 1.0
    assert out["sharp"]["view_cos"][0] == pytest.approx(1.0, abs=1e-5)
    assert out["sharp"]["maxp"][0] > out["flat"]["maxp"][0]
    assert out["sharp"]["entropy"][0] < out["flat"]["entropy"][0]


def test_gate_forces_depth_when_camera_missing():
    x = np.random.default_rng(0).normal(size=(50, 4)).astype(np.float32)
    ld = G.log_softmax(np.random.default_rng(1).normal(size=(50, 3)), 1.0)
    lc = G.log_softmax(np.random.default_rng(2).normal(size=(50, 3)), 1.0)
    y = np.random.default_rng(3).integers(0, 3, 50)
    g = G.train_gate(x, ld, lc, y, hidden=0, epochs=2)
    avail = np.zeros(50, bool)
    assert np.all(g.weight(x, avail) == 1.0)


def test_fuse_endpoints():
    ld, lc = np.log(np.array([[0.7, 0.3]])), np.log(np.array([[0.2, 0.8]]))
    assert np.allclose(G.fuse(ld, lc, 1.0), ld) and np.allclose(G.fuse(ld, lc, 0.0), lc)


def test_save_load_gate_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 21)).astype(np.float32)
    ld = np.log(rng.dirichlet(np.ones(15), 300)).astype(np.float32)
    lc = np.log(rng.dirichlet(np.ones(15), 300)).astype(np.float32)
    y = rng.integers(0, 15, 300)
    g = G.train_gate(x, ld, lc, y, hidden=32, epochs=2, seed=0)
    G.save_gate(tmp_path / "g.npz", g, t_d=3.0, classes=np.array(["a", "b"]))
    g2, extra = G.load_gate(tmp_path / "g.npz")
    assert np.allclose(g.weight(x), g2.weight(x))
    assert float(extra["t_d"]) == 3.0 and list(extra["classes"]) == ["a", "b"]
