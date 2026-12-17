"""Frozen CLIP (the upstream PointCLIP V2 copy of OpenAI CLIP), shared by both branches. Nothing here trains.

Depth images go to CLIP exactly as upstream PointCLIP V2 feeds them (no mean/std normalisation), so the depth
branch is the published pipeline. Colour images are ordinary RGB pictures, so they get CLIP's standard
normalisation, which is how CLIP was trained on photos. Both choices were fixed before any result.
"""
from __future__ import annotations

import torch

from .render import _upstream, UPSTREAM  # noqa: F401  (ensures upstream on sys.path)

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

# Fixed a priori (before any result). T20 may compare a few templates on the VALIDATION split only.
DEPTH_TEMPLATE = "a depth map of a {}."   # the research project's plain template
COLOUR_TEMPLATE = "a photo of a {}."       # CLIP's standard zero-shot template


class Clip:
    def __init__(self, backbone: str = "ViT-B/16"):
        _upstream()
        from clip import clip as upstream_clip  # type: ignore
        self.clip = upstream_clip
        path = upstream_clip._download(upstream_clip._MODELS[backbone])
        try:
            sd = torch.jit.load(path, map_location="cpu").eval().state_dict()
        except RuntimeError:
            sd = torch.load(path, map_location="cpu")
        self.model = upstream_clip.build_model(sd).cuda().eval()
        self.dtype = self.model.dtype
        self.backbone = backbone

    @torch.no_grad()
    def images(self, imgs: torch.Tensor, normalise: bool) -> torch.Tensor:
        """[N, 3, 224, 224] in [0, 1] -> L2-normalised features [N, 512] (float32)."""
        imgs = imgs.cuda().float()
        if normalise:
            imgs = (imgs - CLIP_MEAN.cuda()) / CLIP_STD.cuda()
        f = self.model.visual(imgs.type(self.dtype)).float()
        return f / f.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def texts(self, prompts: list[str]) -> torch.Tensor:
        tok = torch.cat([self.clip.tokenize(p) for p in prompts]).cuda()
        f = self.model.encode_text(tok).float()
        return f / f.norm(dim=-1, keepdim=True)


def class_prompts(classes: list[str], template: str) -> list[str]:
    return [template.format(c.replace("_", " ")) for c in classes]


def view_logits(view_feat: torch.Tensor, text_feat: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    """PointCLIP V2 scoring. view_feat [B, V, C] (each view L2-normalised), text_feat [K, C].

    Upstream concatenates the weighted view features and compares them with the text feature repeated V times
    and re-normalised, which equals 100 / sqrt(V) * sum_v w_v <f_v, t>.
    """
    b, v, _ = view_feat.shape
    w = torch.ones(v, device=view_feat.device) if weights is None else weights.to(view_feat.device)
    per_view = torch.einsum("bvc,kc->bvk", view_feat, text_feat)
    return 100.0 / v ** 0.5 * (per_view * w.view(1, v, 1)).sum(1)
