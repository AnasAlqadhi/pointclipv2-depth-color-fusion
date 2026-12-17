"""Reliability signals, the reliability gate, and every fusion baseline. Works on cached features only.

The gate is CLASS-AGNOSTIC: its inputs say how trustworthy each branch looks for this object (confidence, agreement
across the 10 views, agreement between branches, colour statistics), never which class it is. It outputs one weight
w in [0, 1] for depth (colour gets 1 - w), and the fused prediction is the weighted sum of the two branches'
calibrated log-probabilities. Because it never sees class identity, the zero-shot branches stay open-vocabulary.

Signal groups (for the ablation, T31):
  conf   max probability, top-1/top-2 margin, normalised entropy, energy (QMF-style), per branch
  views  agreement of the 10 per-view predictions with the branch prediction, mean per-view entropy,
         mean pairwise cosine of the 10 view features, per branch
  cross  do the branches agree, Jensen-Shannon divergence, each branch's probability for the other's top class
  colour brightness, colour spread and saturation of the input colours
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

GROUPS = ("conf", "views", "cross", "colour")


def log_softmax(x: np.ndarray, t: float) -> np.ndarray:
    z = x / t
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def per_view_cos(feat: np.ndarray, text: np.ndarray) -> np.ndarray:
    """[N, V, C] x [K, C] -> cosine per view and class [N, V, K]."""
    return np.einsum("nvc,kc->nvk", feat.astype(np.float32), text.astype(np.float32))


def branch_logits_from_views(cos: np.ndarray) -> np.ndarray:
    """PointCLIP V2 scoring with uniform weights: 100 / sqrt(V) * sum_v cos_v."""
    return 100.0 / np.sqrt(cos.shape[1]) * cos.sum(1)


def fit_temperature(logits: np.ndarray, y: np.ndarray, grid=None) -> float:
    """Temperature minimising NLL (fitted on TRAINING objects only)."""
    grid = np.exp(np.linspace(np.log(0.3), np.log(30), 60)) if grid is None else grid
    nll = [-log_softmax(logits, t)[np.arange(len(y)), y].mean() for t in grid]
    return float(grid[int(np.argmin(nll))])


def signals(feat: np.ndarray, cos: np.ndarray, logp: np.ndarray, logits: np.ndarray, t: float) -> dict:
    """Per-branch signals. feat [N,V,C], cos [N,V,K], logp [N,K] calibrated log-probs."""
    p = np.exp(logp)
    k = p.shape[1]
    s = np.sort(p, 1)
    pred = p.argmax(1)
    view_pred = cos.argmax(2)
    vlogp = log_softmax(cos * 100.0, t * np.sqrt(cos.shape[1]))  # per-view, same scale as the branch
    m = feat.astype(np.float32).mean(1)
    v = feat.shape[1]
    return {
        "maxp": s[:, -1], "margin": s[:, -1] - s[:, -2],
        "entropy": -(p * logp).sum(1) / np.log(k),
        "energy": -t * np.log(np.exp(logits / t - (logits / t).max(1, keepdims=True)).sum(1)) - logits.max(1),
        "view_agree": (view_pred == pred[:, None]).mean(1),
        "view_entropy": (-(np.exp(vlogp) * vlogp).sum(2) / np.log(k)).mean(1),
        "view_cos": (v * v * (m * m).sum(1) - v) / (v * (v - 1)),
    }


def colour_stats(rgb: np.ndarray) -> dict:
    """rgb [N, P, 3] in [0, 1] (after any corruption)."""
    mx, mn = rgb.max(2), rgb.min(2)
    return {"brightness": rgb.mean((1, 2)), "spread": rgb.std(1).mean(1),
            "saturation": ((mx - mn) / np.maximum(mx, 1e-3)).mean(1)}


def gate_inputs(sd: dict, sc: dict, logp_d: np.ndarray, logp_c: np.ndarray, cstats: dict,
                groups=GROUPS) -> np.ndarray:
    cols = []
    if "conf" in groups:
        cols += [sd[k] for k in ("maxp", "margin", "entropy", "energy")]
        cols += [sc[k] for k in ("maxp", "margin", "entropy", "energy")]
    if "views" in groups:
        cols += [sd[k] for k in ("view_agree", "view_entropy", "view_cos")]
        cols += [sc[k] for k in ("view_agree", "view_entropy", "view_cos")]
    if "cross" in groups:
        pd, pc = np.exp(logp_d), np.exp(logp_c)
        a, b = pd.argmax(1), pc.argmax(1)
        mix = 0.5 * (pd + pc)
        js = 0.5 * ((pd * (logp_d - np.log(mix + 1e-12))).sum(1) + (pc * (logp_c - np.log(mix + 1e-12))).sum(1))
        idx = np.arange(len(a))
        cols += [(a == b).astype(np.float32), js, pc[idx, a], pd[idx, b]]
    if "colour" in groups:
        cols += [cstats[k] for k in ("brightness", "spread", "saturation")]
    return np.stack(cols, 1).astype(np.float32)


class Gate(nn.Module):
    """Small MLP (or logistic if hidden == 0) -> weight for the depth branch."""

    def __init__(self, n_in: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Linear(n_in, 1) if hidden == 0 else nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return torch.sigmoid(self.net(x)).squeeze(-1)


@dataclass
class TrainedGate:
    model: Gate
    mean: np.ndarray
    std: np.ndarray

    def weight(self, x: np.ndarray, colour_available: np.ndarray | None = None) -> np.ndarray:
        with torch.no_grad():
            w = self.model(torch.from_numpy((x - self.mean) / self.std)).numpy()
        if colour_available is not None:
            w = np.where(colour_available, w, 1.0)  # camera known to be off: depth only
        return w


def train_gate(x, logp_d, logp_c, y, hidden=32, l2=1e-3, epochs=60, lr=3e-3, seed=0, batch=256) -> TrainedGate:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mean, std = x.mean(0), x.std(0) + 1e-6
    xt = torch.from_numpy((x - mean) / std)
    ld, lc = torch.from_numpy(logp_d.astype(np.float32)), torch.from_numpy(logp_c.astype(np.float32))
    yt = torch.from_numpy(y.astype(np.int64))
    model = Gate(x.shape[1], hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2)
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for s in range(0, len(y), batch):
            i = torch.from_numpy(order[s:s + batch])
            w = model(xt[i])[:, None]
            fused = torch.log_softmax(w * ld[i] + (1 - w) * lc[i], dim=1)
            loss = nn.functional.nll_loss(fused, yt[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return TrainedGate(model, mean, std)


def fuse(logp_d, logp_c, w):
    w = np.asarray(w, dtype=np.float32).reshape(-1, 1) if np.ndim(w) else np.float32(w)
    return w * logp_d + (1 - w) * logp_c


def energy_weights(sd: dict, sc: dict) -> np.ndarray:
    """QMF-style, training-free: weight each branch by exp(-energy); lower energy = more confident."""
    a, b = -sd["energy"], -sc["energy"]
    m = np.maximum(a, b)
    ea, eb = np.exp(a - m), np.exp(b - m)
    return ea / (ea + eb)


class Probe(nn.Module):
    """Learned-fusion control: linear classifier on [mean depth view feature, mean colour view feature]."""

    def __init__(self, n_in: int, k: int):
        super().__init__()
        self.lin = nn.Linear(n_in, k)

    def forward(self, x):
        return self.lin(x)


def train_probe(x, y, k, l2=1e-4, epochs=60, lr=3e-3, seed=0, batch=256):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Probe(x.shape[1], k)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2)
    xt, yt = torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.int64))
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for s in range(0, len(y), batch):
            i = torch.from_numpy(order[s:s + batch])
            loss = nn.functional.cross_entropy(model(xt[i]), yt[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def probe_logits(model, x):
    with torch.no_grad():
        return model(torch.from_numpy(x.astype(np.float32))).numpy()


def save_gate(path, g: TrainedGate, **extra):
    """Save a trained gate (weights + input normalisation) and any extra arrays/values to one .npz file."""
    sd = {f"w__{k}": v.numpy() for k, v in g.model.state_dict().items()}
    np.savez(path, mean=g.mean, std=g.std, **sd, **{k: np.asarray(v) for k, v in extra.items()})


def load_gate(path):
    """Inverse of save_gate. Returns (TrainedGate, dict of the extra values)."""
    z = dict(np.load(path, allow_pickle=False))
    sd = {k[3:]: torch.from_numpy(v) for k, v in z.items() if k.startswith("w__")}
    hidden = 0 if "net.weight" in sd else sd["net.0.weight"].shape[0]
    n_in = sd["net.weight" if hidden == 0 else "net.0.weight"].shape[1]
    model = Gate(n_in, hidden)
    model.load_state_dict(sd)
    model.eval()
    extra = {k: v for k, v in z.items() if not k.startswith("w__") and k not in ("mean", "std")}
    return TrainedGate(model, z["mean"], z["std"]), extra
