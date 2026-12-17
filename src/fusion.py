"""Scoring and fusion on cached features. Everything here is cheap (no CLIP calls).

Zero-shot branch logits use the PointCLIP V2 formula (src.encoder.view_logits) with uniform view weights.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .encoder import COLOUR_TEMPLATE, DEPTH_TEMPLATE, class_prompts, view_logits

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/cache"


def load_cache(split: str, name: str, level: int = 0) -> dict:
    """Features for one condition. Colour-only conditions borrow the clean depth features."""
    z = dict(np.load(CACHE / split / f"{name}_L{level}.npz"))
    if "depth" not in z:
        z["depth"] = np.load(CACHE / split / "clean_L0.npz")["depth"]
    return z


_text_cache: dict = {}


def text_features(classes: list[str], template: str) -> torch.Tensor:
    key = (tuple(classes), template)
    if key not in _text_cache:
        from .encoder import Clip
        clip = _text_cache.setdefault("clip", Clip())
        _text_cache[key] = clip.texts(class_prompts(classes, template)).cpu()
    return _text_cache[key]


def branch_logits(feat: np.ndarray, text: torch.Tensor) -> np.ndarray:
    return view_logits(torch.from_numpy(feat.astype(np.float32)), text).numpy()


def softmax(x: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = x / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def accuracy(logits: np.ndarray, label: np.ndarray) -> float:
    return float((logits.argmax(1) == label).mean())


def macro_accuracy(logits: np.ndarray, label: np.ndarray) -> float:
    pred = logits.argmax(1)
    return float(np.mean([(pred[label == c] == c).mean() for c in np.unique(label)]))
