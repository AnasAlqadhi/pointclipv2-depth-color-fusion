"""POST-FREEZE ANALYSIS of the test run (T33, T35, T36). Changes no frozen choice and selects nothing.

Re-builds the frozen system exactly as scripts/run_test.py (same temperatures, hyperparameters, seed 0 for the
gate) to look INSIDE it: what weight the gate gives depth per condition, which classes get confused, why the
conflict case fails, and what it costs to run. Accuracy tables themselves come from results/test/summary.json.

Outputs
  results/failures/analysis.md, analysis.json   per-class accuracy, confusions, conflict and weight analysis
  results/resources.json                         latency / memory / size
  results/figures/fig_accuracy_by_condition.png  dot plot, test 587 objects
  results/figures/fig_gate_weight.png            depth weight per condition
  results/figures/fig_confusion_gate_clean.png   confusion matrix
  results/figures/fig_failure_examples.png       renders of example successes and failures
Usage (from practical/): ../project/.venv/Scripts/python.exe scripts/analyse_test.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_val import ALL, SEEN, UNSEEN, Split, partner  # noqa: E402
from src import data  # noqa: E402
from src import gate as G  # noqa: E402
from src.encoder import COLOUR_TEMPLATE, DEPTH_TEMPLATE, Clip, class_prompts  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
if not (ROOT / "FREEZE.md").exists():
    raise SystemExit("FREEZE.md missing")

# palette: dataviz reference categorical slots 1-4 (validated); text inks stay grey/black
C_DEPTH, C_COLOUR, C_GATE, C_AVG = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
NICE = {"clean:0": "clean", "colour_missing:0": "no camera", "clutter:0": "background clutter*",
        "conflict:0": "conflicting colour*"}
for n, lab in (("low_light", "low light"), ("depth_noise", "depth noise"), ("dropout", "sparse scan"), ("yaw", "rotation"),
               ("colour_shift", "colour shift*"), ("occlusion", "occlusion*")):
    for lv in (1, 2, 3):
        NICE[f"{n}:{lv}"] = f"{lab} {lv}"


def main():
    out_f, out_r = ROOT / "results/failures", ROOT / "results/figures"
    out_f.mkdir(parents=True, exist_ok=True)
    sel = json.loads((ROOT / "results/val/selection.json").read_text())
    hid, l2 = sel["gate"]["chosen"]["hidden"], sel["gate"]["chosen"]["l2"]
    h = h5py.File(ROOT / "data/processed/scanobjectnn_rgb.h5", "r")
    classes = [c.decode() for c in h["class_names"][:]]
    clip = Clip()
    td = clip.texts(class_prompts(classes, DEPTH_TEMPLATE)).cpu().numpy()
    tc = clip.texts(class_prompts(classes, COLOUR_TEMPLATE)).cpu().numpy()
    del clip
    torch.cuda.empty_cache()
    TR = Split("train", td, tc)
    TE = Split("test", td, tc, TR.t_d, TR.t_c)
    y = TE.y
    x = np.concatenate([TR.x(s) for s in SEEN]); av = np.concatenate([TR.c[s]["avail"] for s in SEEN])
    gate = G.train_gate(x[av], np.concatenate([TR.c[s]["lpd"] for s in SEEN])[av],
                        np.concatenate([TR.c[s]["lpc"] for s in SEEN])[av], np.concatenate([y_ for y_ in [TR.y] * len(SEEN)])[av],
                        hidden=hid, l2=l2, seed=0)
    res = {}

    # ---------- depth weight per condition ----------
    W = {s: gate.weight(TE.x(s), TE.c[s]["avail"]) for s in ALL}
    res["depth_weight"] = {s: {"mean": float(W[s].mean()), "q25": float(np.percentile(W[s], 25)),
                               "q75": float(np.percentile(W[s], 75))} for s in ALL}

    # ---------- per-class accuracy, confusions (clean) ----------
    c = TE.c["clean:0"]
    pd_, pc_ = c["lpd"].argmax(1), c["lpc"].argmax(1)
    pg = G.fuse(c["lpd"], c["lpc"], W["clean:0"]).argmax(1)
    res["per_class_clean"] = {classes[k]: {"n": int((y == k).sum()), "depth": float((pd_ == k)[y == k].mean()),
                                           "colour": float((pc_ == k)[y == k].mean()), "gate": float((pg == k)[y == k].mean())}
                              for k in range(len(classes))}
    cm = np.zeros((15, 15), int)
    np.add.at(cm, (y, pg), 1)
    off = [(int(cm[i, j]), classes[i], classes[j]) for i in range(15) for j in range(15) if i != j]
    res["top_confusions_clean"] = [{"count": n, "true": a, "predicted": b} for n, a, b in sorted(off, reverse=True)[:8]]
    res["predicted_class_share_clean"] = {classes[k]: float((pg == k).mean()) for k in range(15)}
    # who rescues whom
    res["clean_outcomes"] = {"both_branches_right": int(((pd_ == y) & (pc_ == y)).sum()),
                             "only_depth_right": int(((pd_ == y) & (pc_ != y)).sum()),
                             "only_colour_right": int(((pd_ != y) & (pc_ == y)).sum()),
                             "neither_right": int(((pd_ != y) & (pc_ != y)).sum()),
                             "gate_right_when_only_depth_right": int(((pd_ == y) & (pc_ != y) & (pg == y)).sum()),
                             "gate_right_when_only_colour_right": int(((pd_ != y) & (pc_ == y) & (pg == y)).sum()),
                             "gate_right_when_neither": int(((pd_ != y) & (pc_ != y) & (pg == y)).sum())}

    # ---------- conflict: why it fails ----------
    cc = TE.c["conflict:0"]
    part = partner(y)
    pgc = G.fuse(cc["lpd"], cc["lpc"], W["conflict:0"]).argmax(1)
    res["conflict"] = {
        "mean_depth_weight_clean": float(W["clean:0"].mean()), "mean_depth_weight_conflict": float(W["conflict:0"].mean()),
        "share_weight_below_0.5_conflict": float((W["conflict:0"] < 0.5).mean()),
        "gate_accuracy": float((pgc == y).mean()), "depth_only_accuracy": float((cc["lpd"].argmax(1) == y).mean()),
        "gate_predicts_the_colour_objects_class": float((pgc == y[part]).mean()),
        "cross_agreement_clean": float((c["lpd"].argmax(1) == c["lpc"].argmax(1)).mean()),
        "cross_agreement_conflict": float((cc["lpd"].argmax(1) == cc["lpc"].argmax(1)).mean()),
    }

    # ---------- resources ----------
    enc = {s: json.loads((ROOT / f"data/cache/test/{s.replace(':', '_L')}.json").read_text()) for s in ("clean:0", "low_light:1")}
    t0 = time.perf_counter()
    for _ in range(20):
        sd = G.signals(np.load(ROOT / "data/cache/test/clean_L0.npz")["depth"][:64], G.per_view_cos(np.load(ROOT / "data/cache/test/clean_L0.npz")["depth"][:64], td),
                       c["lpd"][:64], G.branch_logits_from_views(G.per_view_cos(np.load(ROOT / "data/cache/test/clean_L0.npz")["depth"][:64], td)), TE.t_d)
    t_load_sig = (time.perf_counter() - t0) / 20 / 64
    xs = TE.x("clean:0")
    t0 = time.perf_counter()
    for _ in range(200):
        gate.weight(xs, TE.c["clean:0"]["avail"])
    t_gate = (time.perf_counter() - t0) / 200 / len(y)
    n_par = sum(p.numel() for p in gate.model.parameters()) if hasattr(gate, "model") else None
    res_r = {"note": "measured on the dev laptop (RTX GPU, Windows, below-normal priority, other work running); "
                     "encoding time = render + CLIP image encoding, batch 24",
             "encode_both_branches_ms_per_object": enc["clean:0"]["ms_per_object"],
             "encode_colour_branch_only_ms_per_object": enc["low_light:1"]["ms_per_object"],
             "images_per_object": enc["clean:0"]["images"] // enc["clean:0"]["objects"],
             "peak_gpu_mb_encoding": enc["clean:0"]["peak_gpu_mb"],
             "signals_ms_per_object_upper_bound": round(1000 * t_load_sig, 3),
             "gate_ms_per_object": round(1000 * t_gate, 4), "gate_parameters": n_par,
             "gate_input_size": int(xs.shape[1]), "clip_backbone": "ViT-B/16 (frozen, not trained)"}
    (ROOT / "results/resources.json").write_text(json.dumps(res_r, indent=2), encoding="utf-8")

    # ---------- figure 1: accuracy by condition, dot plot ----------
    summ = json.loads((ROOT / "results/test/summary.json").read_text())
    groups = list(summ["results"]["official_587"]["gate (all signals)"].keys())[:10]
    series = [("depth only", C_DEPTH, "o"), ("colour only", C_COLOUR, "s"), ("average", C_AVG, "D"), ("gate (all signals)", C_GATE, "^")]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ypos = np.arange(len(groups))[::-1]
    for name, col, mk in series:
        v = [100 * np.mean(summ["results"]["official_587"][name][g]) for g in groups]
        ax.plot(v, ypos, mk, color=col, ms=6, mec="white", mew=0.8, label=name.replace(" (all signals)", ""), zorder=3)
    pretty = {"low_light": "low light", "depth_noise": "depth noise", "dropout": "sparse scan", "yaw": "rotation",
              "colour_shift": "colour shift*", "occlusion": "occlusion*", "clutter*": "background clutter*", "conflict*": "conflicting colour*"}
    ax.set_yticks(ypos, [pretty.get(g, g) for g in groups])
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("test accuracy (%), 587 objects; gate = mean of 5 seeds; * = unseen in training")
    ax.set_title("Accuracy per condition (levels averaged)", loc="left", color=INK, fontsize=9)
    ax.legend(frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.13), fontsize=7.5)
    fig.tight_layout(); fig.savefig(out_r / "fig_accuracy_by_condition.png", dpi=200); plt.close(fig)

    # ---------- figure 2: depth weight per condition ----------
    order = ["clean:0", "colour_missing:0"] + [f"{n}:{lv}" for n in ("low_light", "depth_noise", "dropout", "yaw", "colour_shift", "occlusion") for lv in (1, 2, 3)] + ["clutter:0", "conflict:0"]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    yp = np.arange(len(order))[::-1]
    m = [res["depth_weight"][s]["mean"] for s in order]
    lo = [res["depth_weight"][s]["q25"] for s in order]; hi = [res["depth_weight"][s]["q75"] for s in order]
    ax.hlines(yp, lo, hi, color=C_DEPTH, lw=2, alpha=0.35)
    ax.plot(m, yp, "o", color=C_DEPTH, ms=5, zorder=3)
    ax.axvline(res["depth_weight"]["clean:0"]["mean"], color=INK2, lw=0.8, ls="--")
    ax.set_yticks(yp, [NICE[s] for s in order]); ax.set_xlim(0, 1.02)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("depth weight w (0 = colour only, 1 = depth only)\ndot = mean; bar = middle 50% of objects; dashed = clean mean; * = unseen")
    ax.set_title("Gate weight on depth per condition (test, seed 0)", loc="left", color=INK, fontsize=9)
    fig.tight_layout(); fig.savefig(out_r / "fig_gate_weight.png", dpi=200); plt.close(fig)

    # ---------- figure 3: confusion matrix ----------
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    norm = cm / cm.sum(1, keepdims=True)
    im = ax.imshow(norm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#519ced", "#1757ac", "#0e3d7e"]), vmin=0, vmax=1)
    ax.set_xticks(range(15), classes, rotation=60, ha="right"); ax.set_yticks(range(15), classes)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Gate, clean test scans: share of each true class", loc="left", color=INK, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout(); fig.savefig(out_r / "fig_confusion_gate_clean.png", dpi=200); plt.close(fig)

    # ---------- figure 4: example renders ----------
    from src.render import Renderer, to_numpy_images
    obj = data.load("test")
    ex = []
    pll = G.fuse(TE.c["low_light:2"]["lpd"], TE.c["low_light:2"]["lpc"], W["low_light:2"]).argmax(1)
    for title, mask in (("gate right, colour wrong (clean)", (pg == y) & (pc_ != y) & (pd_ == y)),
                        ("gate right, depth wrong (clean)", (pg == y) & (pd_ != y) & (pc_ == y)),
                        ("gate right under low light 2", (pll == y) & (TE.c["low_light:2"]["lpc"].argmax(1) != y)),
                        ("gate wrong, both branches wrong", (pg != y) & (pd_ != y) & (pc_ != y)),
                        ("conflict: gate follows wrong colour", (pgc == y[part]) & (cc["lpd"].argmax(1) == y))):
        idx = np.flatnonzero(mask)
        if len(idx):
            ex.append((title, int(idx[0])))
    r = Renderer()
    fig, ax = plt.subplots(len(ex), 3, figsize=(5.4, 1.9 * len(ex)))
    for i, (title, k) in enumerate(ex):
        pts = torch.from_numpy(obj.xyz[[k]])
        col = torch.from_numpy(obj.rgb[[part[k]] if title.startswith("conflict") else [k]])
        if "low light" in title:
            from src.corruptions import apply
            p2, c2 = apply("low_light", 2, obj.xyz[k], obj.rgb[k], int(obj.index[k]), 0)
            col = torch.from_numpy(c2[None])
        d = to_numpy_images(r.depth(pts)).reshape(r.num_views, 224, 224, 3)
        cimg = to_numpy_images(r.colour(pts if not title.startswith("conflict") else torch.from_numpy(obj.xyz[[part[k]]]), col)).reshape(r.num_views, 224, 224, 3)
        ax[i, 0].imshow(d[0]); ax[i, 1].imshow(cimg[0])
        ax[i, 0].set_ylabel(f"true: {classes[y[k]]}", fontsize=7)
        ax[i, 2].axis("off")
        s = "clean:0" if "clean" in title or "both" in title else ("low_light:2" if "low light" in title else "conflict:0")
        lp = TE.c[s]
        pf = G.fuse(lp["lpd"], lp["lpc"], W[s]).argmax(1)[k]
        ax[i, 2].text(0, 0.5, f"{title}\ndepth says: {classes[lp['lpd'][k].argmax()]}\ncolour says: {classes[lp['lpc'][k].argmax()]}\n"
                              f"gate w(depth) = {W[s][k]:.2f}\nfused: {classes[pf]}", fontsize=7, va="center", color=INK)
    for a in ax[:, :2].ravel():
        a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_title("depth view", fontsize=8); ax[0, 1].set_title("colour view", fontsize=8)
    fig.tight_layout(); fig.savefig(out_r / "fig_failure_examples.png", dpi=170); plt.close(fig)

    (out_f / "analysis.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    L = ["# Post-freeze analysis of the test run (no choices changed). Gate seed 0.", "",
         "## Per-class accuracy, clean test (%)", "", "| class | n | depth | colour | gate |", "|---|---|---|---|---|"]
    for k, v in res["per_class_clean"].items():
        L.append(f"| {k} | {v['n']} | {100 * v['depth']:.0f} | {100 * v['colour']:.0f} | {100 * v['gate']:.0f} |")
    L += ["", "## Top confusions, gate, clean", ""] + [f"- {d['true']} → {d['predicted']}: {d['count']}" for d in res["top_confusions_clean"]]
    L += ["", "## Clean outcomes (objects)", ""] + [f"- {k}: {v}" for k, v in res["clean_outcomes"].items()]
    L += ["", "## Conflict", ""] + [f"- {k}: {v:.3f}" for k, v in res["conflict"].items()]
    L += ["", "## Mean depth weight per condition", ""] + [f"- {NICE[s]}: {res['depth_weight'][s]['mean']:.2f}" for s in order]
    (out_f / "analysis.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L)); print(json.dumps(res_r, indent=2))


if __name__ == "__main__":
    main()
