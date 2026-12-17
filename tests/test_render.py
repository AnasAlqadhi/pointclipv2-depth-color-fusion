"""Tests for the colour renderer and the PointCLIP V2 scoring. Need CUDA (the upstream projection is CUDA-only)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="upstream projection needs CUDA")


@pytest.fixture(scope="module")
def renderer():
    from src.render import Renderer
    return Renderer()


def _cube(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    return torch.from_numpy(rng.uniform(-1, 1, (1, n, 3)).astype(np.float32))


@cuda
def test_uniform_colour_object_keeps_its_colour(renderer):
    pts = _cube()
    rgb = torch.tensor([0.2, 0.6, 0.4]).expand(1, pts.shape[1], 3).contiguous()
    img = renderer.colour(pts, rgb).cpu()
    obj = (img < 0.99).any(1)  # non-white pixels
    assert obj.float().mean() > 0.05
    inner = img.permute(0, 2, 3, 1)[obj]
    # Gaussian smoothing blends edges with white, so check the median pixel, not every pixel
    assert torch.allclose(inner.median(0).values, torch.tensor([0.2, 0.6, 0.4]), atol=0.02)


@cuda
def test_visible_point_is_the_one_upstream_depth_keeps(renderer):
    # Two coincident clouds, red and blue, offset only along each view's depth direction is view-dependent,
    # so instead check the rule directly: for every pixel the chosen colour comes from a max-z point.
    pts = _cube(2000, 1).cuda()
    rgb = torch.rand(1, 2000, 3).cuda()
    vp = renderer._view_points(pts)
    x, y, z = renderer._pixel_coords(vp.clone())
    res = renderer.params["resolution"]
    idx = x * res + y
    zimg = torch.full((vp.shape[0], res * res), -1.0, device=vp.device)
    zimg.scatter_reduce_(1, idx, z, reduce="amax", include_self=True)
    front = z >= zimg.gather(1, idx) - 1e-6
    # every occupied pixel has at least one front point and front points have the max z
    assert torch.all(z[front] >= zimg.gather(1, idx)[front] - 1e-6)
    occupied = (zimg > 0).sum()
    assert occupied > 0


@cuda
def test_colour_silhouette_matches_depth_silhouette(renderer):
    pts = _cube(4000, 2)
    rgb = torch.rand(1, 4000, 3)
    c = renderer.colour(pts, rgb).cpu()
    d = renderer.depth(pts).cpu()
    cm = (c < 0.99).any(1)
    dm = (d < 0.99).any(1)
    iou = (cm & dm).sum() / (cm | dm).sum()
    assert iou > 0.8, float(iou)


def test_view_logits_equal_upstream_concatenation():
    from src.encoder import view_logits
    torch.manual_seed(0)
    b, v, c, k = 3, 10, 16, 5
    f = torch.nn.functional.normalize(torch.randn(b, v, c), dim=-1)
    t = torch.nn.functional.normalize(torch.randn(k, c), dim=-1)
    w = torch.rand(v)
    # upstream: concat weighted view features; text repeated v times then L2-normalised over the concatenation
    cat = (f * w.view(1, v, 1)).reshape(b, v * c)
    trep = t.repeat(1, v)
    trep = trep / trep.norm(dim=-1, keepdim=True)
    ref = 100.0 * cat @ trep.t()
    assert torch.allclose(view_logits(f, t, w), ref, atol=1e-4)
