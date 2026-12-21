"""Why does the frozen gate fail on DTTD? Compare the branch confidences (what the gate reads) with the branch
accuracies (what it should track), on ScanObjectNN validation (where the gate was built) and on DTTD.

Uses cached features only (ScanObjectNN: data/cache/val/*.npz; DTTD: data/cache/dttd_ours*/all/*.npz).
With --x (after `run_dttd_gate.py --save-x`), also reports how far each of the 21 gate inputs on DTTD lies outside
the range the gate was trained on (z-scores with the gate's own mean/std).
Output: results/pub/shift_analysis.{json,md}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CONDS = ["clean:0", "low_light:3", "depth_noise:3", "dropout:3", "colour_shift:3", "occlusion:3", "conflict:0"]
NAMES = ([f"depth_{k}" for k in ("maxp", "margin", "entropy", "energy")] + [f"colour_{k}" for k in ("maxp", "margin", "entropy", "energy")]
         + [f"depth_{k}" for k in ("view_agree", "view_entropy", "view_cos")] + [f"colour_{k}" for k in ("view_agree", "view_entropy", "view_cos")]
         + ["cross_agree", "cross_js", "cross_pc_at_depth_pred", "cross_pd_at_colour_pred"] + ["colour_brightness", "colour_spread", "colour_saturation"])


def summarise(lpd, lpc, y):
    pd, pc = np.exp(lpd), np.exp(lpc)
    cd, cc = pd.argmax(1) == y, pc.argmax(1) == y
    md, mc = pd.max(1), pc.max(1)
    # does higher confidence mean more often right? (AUROC of maxp for correctness)
    def auroc(s, t):
        if t.all() or (~t).all():
            return float("nan")
        r = np.argsort(np.argsort(s)) + 1
        return float((r[t].sum() - t.sum() * (t.sum() + 1) / 2) / (t.sum() * (~t).sum()))
    return {"acc_depth": float(cd.mean()), "acc_colour": float(cc.mean()),
            "maxp_depth": float(md.mean()), "maxp_colour": float(mc.mean()),
            "auroc_conf_depth": auroc(md, cd), "auroc_conf_colour": auroc(mc, cc),
            "colour_more_confident": float((mc > md).mean()), "chance": 1.0 / lpd.shape[1]}


def sonn_val(spec, gate_npz):
    import src.gate as G
    from src.encoder import COLOUR_TEMPLATE, DEPTH_TEMPLATE, Clip, class_prompts
    global _clip, _td, _tc
    name, level = spec.split(":")
    z = np.load(gate_npz)
    classes = [str(c) for c in z["classes"]]
    if "_clip" not in globals():
        _clip = Clip()
        _td = _clip.texts(class_prompts(classes, DEPTH_TEMPLATE)).cpu().numpy()
        _tc = _clip.texts(class_prompts(classes, COLOUR_TEMPLATE)).cpu().numpy()
    src_name = "clean" if name in ("conflict", "colour_missing") else name
    f = np.load(ROOT / f"data/cache/val/{src_name}_L{int(level) if src_name != 'clean' else 0}.npz")
    fd = f["depth"] if "depth" in f else np.load(ROOT / "data/cache/val/clean_L0.npz")["depth"]
    fc = f["colour"]
    y = f["label"]
    if name == "conflict":
        from pub.run_openshape_val import partner
        fc = fc[partner(y)]
    lpd = G.log_softmax(G.branch_logits_from_views(G.per_view_cos(fd, _td)), float(z["t_d"]))
    lpc = G.log_softmax(G.branch_logits_from_views(G.per_view_cos(fc, _tc)), float(z["t_c"]))
    return lpd, lpc, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", action="store_true", help="also z-score the 21 gate inputs (needs dttd_ours_x cache)")
    args = ap.parse_args()
    gate_npz = ROOT / "models/gate_seed0.npz"
    out = {"conditions": {}}
    for spec in CONDS:
        name, level = spec.split(":")
        d = np.load(ROOT / f"data/cache/dttd_ours_x/all/{name}_L{level}.npz")
        lpd, lpc, y = sonn_val(spec, gate_npz)
        out["conditions"][spec] = {"scanobjectnn_val": summarise(lpd, lpc, y),
                                   "dttd": summarise(d["lpd"], d["lpc"], d["label"])}
    if args.x:
        import src.gate as G
        g, _ = G.load_gate(gate_npz)
        d = np.load(ROOT / "data/cache/dttd_ours_x/all/clean_L0.npz")
        zs = (d["x"] - g.mean) / g.std
        out["dttd_clean_input_z"] = {n: {"mean_z": float(zs[:, i].mean()), "abs_z_gt3": float((np.abs(zs[:, i]) > 3).mean())}
                                     for i, n in enumerate(NAMES[: zs.shape[1]])}
    rd = ROOT / "results/pub"
    (rd / "shift_analysis.json").write_text(json.dumps(out, indent=1))
    L = ["# Branch confidence vs accuracy: ScanObjectNN validation (gate built here) vs DTTD", "",
         "AUROC = how well a branch's own confidence (max prob) separates its right from wrong answers (0.5 = no information).", "",
         "| condition | data | acc depth | acc colour | maxp depth | maxp colour | AUROC depth | AUROC colour | colour more confident |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for spec, v in out["conditions"].items():
        for k, lab in (("scanobjectnn_val", "ScanObjectNN val"), ("dttd", "DTTD")):
            s = v[k]
            L.append(f"| {spec} | {lab} | {100 * s['acc_depth']:.1f} | {100 * s['acc_colour']:.1f} | {s['maxp_depth']:.2f} | {s['maxp_colour']:.2f} | "
                     f"{s['auroc_conf_depth']:.2f} | {s['auroc_conf_colour']:.2f} | {100 * s['colour_more_confident']:.0f}% |")
    if "dttd_clean_input_z" in out:
        L += ["", "## DTTD clean: gate inputs relative to the gate's training range (z-score)", "",
              "| input | mean z | share |z|>3 |", "|---|---:|---:|"]
        L += [f"| {n} | {v['mean_z']:+.2f} | {100 * v['abs_z_gt3']:.0f}% |" for n, v in out["dttd_clean_input_z"].items()]
    (rd / "shift_analysis.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
