"""OpenShape (Liu et al., NeurIPS 2023) colour-point encoder, run on our ScanObjectNN objects.

Publication track (P6), not part of the frozen course method. Nothing in src/ is changed.

- Code: third_party/openshape-demo-support (HF repo OpenShape/openshape-demo-support, MIT), cloned by SETUP.
- Weights: Hugging Face OpenShape/openshape-pointbert-vitb32-rgb (MIT, 101 MB) and -vitg14-rgb (388 MB),
  cached in third_party/hf_cache (set HF_HOME before import; loaded offline).
- dgl is only used upstream for farthest point sampling; we replace it with a plain PyTorch version below
  (deterministic start point 0), so dgl does not need installing on Windows.
- Pre-processing follows OpenShape_code/src/data.py ScanObjectNNTest: sample 10,000 points (with replacement),
  swap y and z (ScanObjectNN is y-up), centre and scale to the unit ball, RGB in [0, 1]; missing colour = 0.4 grey.
"""
from __future__ import annotations

import os
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "third_party/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

META_ZIP_GLOB = "hub/datasets--OpenShape--openshape-training-data/snapshots/*/meta_data.zip"
CLASSES_OPENSHAPE = ["bag", "bin", "box", "cabinet", "chair", "desk", "display", "door", "shelf", "table",
                     "bed", "pillow", "sink", "sofa", "toilet"]


def _fps(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """Farthest point sampling, [B, N, 3] -> indices [B, npoint]; same algorithm as dgl, start index 0."""
    b, n, _ = xyz.shape
    idx = torch.zeros(b, npoint, dtype=torch.long, device=xyz.device)
    dist = torch.full((b, n), float("inf"), device=xyz.device)
    far = torch.zeros(b, dtype=torch.long, device=xyz.device)
    ar = torch.arange(b, device=xyz.device)
    for i in range(npoint):
        idx[:, i] = far
        c = xyz[ar, far].unsqueeze(1)
        dist = torch.minimum(dist, ((xyz - c) ** 2).sum(-1))
        far = dist.argmax(-1)
    return idx


def _install_dgl_shim() -> None:
    if "dgl" in sys.modules:
        return
    dgl = types.ModuleType("dgl")
    geom = types.ModuleType("dgl.geometry")
    geom.farthest_point_sampler = _fps
    dgl.geometry = geom
    sys.modules["dgl"] = dgl
    sys.modules["dgl.geometry"] = geom


_install_dgl_shim()
sys.path.insert(0, str(ROOT / "third_party/openshape-demo-support"))
import openshape  # noqa: E402

MODELS = {"b32": "openshape-pointbert-vitb32-rgb", "g14": "openshape-pointbert-vitg14-rgb"}


def load_encoder(which: str = "b32"):
    return openshape.load_pc_encoder(MODELS[which])


def prep(xyz: np.ndarray, rgb: np.ndarray | None, n: int = 10000, seed: int = 0, y_up: bool = True) -> np.ndarray:
    """One object -> [6, n] float32 (xyz, rgb)."""
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(xyz), size=n, replace=True)
    p = xyz[sel].astype(np.float32).copy()
    c = (np.full_like(p, 0.4) if rgb is None else rgb[sel].astype(np.float32))
    if y_up:
        p[:, [1, 2]] = p[:, [2, 1]]
    p -= p.mean(0)
    r = np.linalg.norm(p, axis=1).max()
    p = np.zeros_like(p) if r < 1e-6 else p / r
    return np.concatenate([p, c], 1).T


@torch.no_grad()
def encode(model, xyz: np.ndarray, rgb: np.ndarray | None, batch: int = 16, seed: int = 0, y_up: bool = True,
           n: int = 10000) -> np.ndarray:
    """[N, P, 3] objects -> [N, D] shape features (not normalised)."""
    dev = next(model.parameters()).device
    out = []
    for s in range(0, len(xyz), batch):
        x = np.stack([prep(xyz[i], None if rgb is None else rgb[i], n, seed + i, y_up)
                      for i in range(s, min(s + batch, len(xyz)))])
        out.append(model(torch.from_numpy(x).to(dev)).float().cpu().numpy())
    return np.concatenate(out)


def text_features(which: str, classes: list[str]) -> np.ndarray:
    """Class-name text features in the space each encoder was trained against.

    g14: OpenShape's own pre-computed OpenCLIP ViT-bigG/14 features of the ScanObjectNN class names
         (meta_data.zip: scanobjectnn/cat_name_pt_feat.npy), so the 10 GB bigG model is not needed.
    b32: OpenAI CLIP ViT-B/32 (open_clip 'ViT-B-32', pretrained='openai') on the plain class names.
    """
    if which == "g14":
        z = next((ROOT / "third_party/hf_cache").glob(META_ZIP_GLOB))
        out_dir = ROOT / "third_party/openshape_meta"
        f = out_dir / "scanobjectnn/cat_name_pt_feat.npy"
        if not f.exists():
            with zipfile.ZipFile(z) as zz:
                name = next(n for n in zz.namelist() if n.endswith("scanobjectnn/cat_name_pt_feat.npy"))
                out_dir.joinpath("scanobjectnn").mkdir(parents=True, exist_ok=True)
                f.write_bytes(zz.read(name))
        d = np.load(f, allow_pickle=True).item()
        return np.concatenate([np.asarray(d[c]["open_clip_text_feat"]).reshape(1, -1) for c in classes]).astype(np.float32)
    import hashlib
    key = hashlib.sha1("|".join(classes).encode()).hexdigest()[:12]
    f = ROOT / f"third_party/openshape_meta/text_b32_{key}.npy"  # class-name features only (no dataset content)
    if f.exists():
        return np.load(f)
    import gc
    import open_clip
    m, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    m.eval()
    with torch.no_grad():
        t = m.encode_text(open_clip.tokenize(classes)).float().numpy()
    del m
    gc.collect()
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, t)
    return t


def logits(feat: np.ndarray, text: np.ndarray) -> np.ndarray:
    f = feat / np.linalg.norm(feat, axis=1, keepdims=True)
    t = text / np.linalg.norm(text, axis=1, keepdims=True)
    return 100.0 * f @ t.T
