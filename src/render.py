"""Depth and colour images from a coloured point cloud, from the same ten PointCLIP V2 viewpoints.

Depth branch: the upstream PointCLIP V2 projection, unchanged (`Realistic_Projection.get_img`), imported from
the pinned upstream checkout used in the research project (commit 17df8a269c14cb1601b596b3bc19274964fbd0d9).

Colour branch (ours): uses exactly the same view rotations, centring, scaling and pixel grid as the upstream
depth projection, so a pixel in the colour image and the same pixel in the depth image see the same surface.
For each pixel, the visible point is the one with the largest depth value `_z`, which is the same point the
upstream depth image keeps (it takes a max over `_z`). Holes are filled the way upstream densifies depth: inside a
7x7 window the point with the largest `_z` wins (max-pooling on depth, with its colour carried along). A 3x3
Gaussian then smooths the colours. Empty background is white, as in the upstream depth images.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
# Upstream PointCLIP V2 code (pinned commit below). Looked up in this order: $POINTCLIP_V2_DIR, ./third_party
# (public repository, see SETUP.md), then the research project's copy (Anas's laptop).
_CANDIDATES = [Path(os.environ["POINTCLIP_V2_DIR"])] if os.environ.get("POINTCLIP_V2_DIR") else []
_CANDIDATES += [ROOT / "third_party" / "PointCLIP_V2" / "zeroshot_cls",
                ROOT.parent / "project" / "third_party" / "PointCLIP_V2" / "zeroshot_cls"]
UPSTREAM = next((c for c in _CANDIDATES if c.is_dir()), _CANDIDATES[0])
UPSTREAM_COMMIT = "17df8a269c14cb1601b596b3bc19274964fbd0d9"


def install_torch_scatter_shim() -> bool:
    """`torch_scatter.scatter(reduce='max')` via native scatter_reduce_ (same shim as the research project)."""
    try:
        import torch_scatter  # noqa: F401
        return False
    except ImportError:
        pass

    def scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
        if reduce != "max" or out is None:
            raise NotImplementedError("shim supports reduce='max' with out= only (upstream's only use)")
        return out.scatter_reduce_(dim, index, src, reduce="amax", include_self=True)

    mod = types.ModuleType("torch_scatter")
    mod.scatter = scatter  # type: ignore[attr-defined]
    sys.modules["torch_scatter"] = mod
    return True


def _upstream():
    install_torch_scatter_shim()
    if not UPSTREAM.is_dir():
        raise FileNotFoundError(f"upstream PointCLIP V2 not found at {UPSTREAM}")
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    from trainers import mv_utils_zs  # type: ignore
    return mv_utils_zs


class Renderer:
    """Renders depth and colour images for a batch of clouds, 10 views each."""

    def __init__(self, imsize: int = 224):
        self.mv = _upstream()
        self.proj = self.mv.Realistic_Projection()
        self.num_views = self.proj.num_views
        self.params = self.mv.params
        self.imsize = imsize
        k = self.mv.get2DGaussianKernel(3, 1.0).float()
        self.smooth = k.view(1, 1, 3, 3).repeat(3, 1, 1, 1).cuda()

    # ---------- depth (upstream, unchanged) ----------
    @torch.no_grad()
    def depth(self, points: torch.Tensor) -> torch.Tensor:
        """points [B, P, 3] -> [B*V, 3, imsize, imsize], values in [0, 1], exactly as upstream PointCLIP V2."""
        img = self.proj.get_img(points.cuda())
        return F.interpolate(img, size=(self.imsize, self.imsize), mode="bilinear", align_corners=True)

    # ---------- colour (ours, same geometry) ----------
    def _view_points(self, points: torch.Tensor) -> torch.Tensor:
        b = points.shape[0]
        v = self.num_views
        p = self.proj
        return p.point_transform(
            points=torch.repeat_interleave(points, v, dim=0),
            rot_mat=p.rot_mat.repeat(b, 1, 1),
            rot_mat2=p.rot_mat2.repeat(b, 1, 1),
            translation=p.translation.repeat(b, 1, 1),
        )

    def _pixel_coords(self, pts: torch.Tensor):
        """Same normalisation and pixel mapping as upstream points2grid. Returns x, y (long) and z (float)."""
        prm = self.params
        res, depth = prm["resolution"], prm["depth"]
        pmax, pmin = pts.max(dim=1)[0], pts.min(dim=1)[0]
        pcent = ((pmax + pmin) / 2)[:, None, :]
        prange = (pmax - pmin).max(dim=-1)[0][:, None, None]
        pts = (pts - pcent) / prange * 2.0
        pts[:, :, :2] = pts[:, :, :2] * prm["obj_ratio"]
        db = prm["depth_bias"]
        x = torch.clip(((pts[:, :, 0] + 1) / 2 * res).ceil(), 1, res - 2).long()
        y = torch.clip(((pts[:, :, 1] + 1) / 2 * res).ceil(), 1, res - 2).long()
        z = torch.clip(((pts[:, :, 2] + 1) / 2 + db) / (1 + db) * (depth - 2), 1, depth - 2)
        return x, y, z

    @torch.no_grad()
    def colour(self, points: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
        """points [B, P, 3], rgb [B, P, 3] in [0, 1] -> [B*V, 3, imsize, imsize] in [0, 1]."""
        points, rgb = points.cuda().float(), rgb.cuda().float()
        res = self.params["resolution"]
        v = self.num_views
        pts = self._view_points(points)
        col = torch.repeat_interleave(rgb, v, dim=0)
        bv, n, _ = pts.shape
        x, y, z = self._pixel_coords(pts)
        idx = x * res + y  # same [x][y] layout as upstream's permute(0, 1, 3, 2)

        zimg = torch.full((bv, res * res), -1.0, device=pts.device)
        zimg.scatter_reduce_(1, idx, z, reduce="amax", include_self=True)
        front = (z >= zimg.gather(1, idx) - 1e-6).float()
        csum = torch.zeros(bv, res * res, 3, device=pts.device)
        csum.scatter_add_(1, idx[..., None].expand(-1, -1, 3), col * front[..., None])
        cnt = torch.zeros(bv, res * res, device=pts.device).scatter_add_(1, idx, front)
        cimg = csum / cnt.clamp(min=1)[..., None]

        # densify like upstream: inside a 7x7 window the largest-z pixel wins, and brings its colour
        zimg = zimg.view(bv, 1, res, res)
        pooled, arg = F.max_pool2d(zimg, kernel_size=7, stride=1, padding=3, return_indices=True)
        cimg = cimg.view(bv, res * res, 3).gather(1, arg.view(bv, -1, 1).expand(-1, -1, 3))
        cimg = cimg.view(bv, res, res, 3).permute(0, 3, 1, 2)
        filled = (pooled > 0).float()
        img = cimg * filled + (1 - filled) * 1.0  # white background
        img = F.conv2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), self.smooth, groups=3)
        return F.interpolate(img, size=(self.imsize, self.imsize), mode="bilinear", align_corners=True).clamp(0, 1)


def to_numpy_images(imgs: torch.Tensor) -> np.ndarray:
    return (imgs.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
