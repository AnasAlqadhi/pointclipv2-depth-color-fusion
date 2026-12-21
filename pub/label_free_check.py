"""Can a broken branch be detected WITHOUT labels, from a batch of its own predictions on the new sensor?

For every (data, branch, condition): accuracy (needs labels; only for judging) and label-free statistics:
  mean max-probability; spread of predicted classes = entropy of the histogram of predicted classes / log K
  (1 = predictions spread over all classes, 0 = one class for everything); share of the most predicted class;
  mean view agreement (rendered branches only).
Data: ScanObjectNN validation (depth, colour, OpenShape B/32, OpenShape bigG; 22 conditions) and DTTD-Mobile real
(depth, colour, OpenShape B/32; 21 conditions). "Broken" = accuracy below 2 x chance.

Rule (zero labels on the new sensor): flag a branch as broken when its prediction spread is below tau.
tau is chosen on ScanObjectNN validation only (balanced accuracy of the flag), then applied unchanged to DTTD.
Zero-label fusion on DTTD: if exactly one of depth/colour is flagged, use the other branch only; otherwise the frozen
gate. Compared with the frozen gate and colour only. Decisions are per condition (a batch of scans from one sensor
setting), which is what a robot would have after a few minutes with a new camera.

Needs: results/pub/openshape_colour_fusion.json (OpenShape temperatures), the val/DTTD caches. Loads the CLIP text
model once (~1 GB). CPU, a few minutes. Output: results/pub/label_free_check.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from pub import guard  # noqa: E402


def stats(lp, y, view_agree=None):
    k = lp.shape[1]
    pred = lp.argmax(1)
    h = np.bincount(pred, minlength=k) / len(pred)
    nz = h[h > 0]
    r = {"acc": float((pred == y).mean()), "chance": 1 / k, "maxp": float(np.exp(lp).max(1).mean()),
         "spread": float(-(nz * np.log(nz)).sum() / np.log(k)), "top_share": float(h.max())}
    if view_agree is not None:
        r["view_agree"] = float(view_agree.mean())
    r["broken"] = r["acc"] < 2 * r["chance"]
    return r


def rank(a):
    o = np.argsort(a, kind="stable"); r = np.empty(len(a)); r[o] = np.arange(len(a))
    for v in np.unique(a):  # average ranks for ties
        m = a == v; r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = rank(np.asarray(a, float)), rank(np.asarray(b, float))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-check", action="store_true", help="CODE CHECK ONLY: read the *_codecheck fusion file, write *_codecheck output")
    args = ap.parse_args()
    sfx = "_codecheck" if args.code_check else ""
    sys.stdout.reconfigure(encoding="utf-8")
    guard.require(2.0, "label-free check")
    guard.low_priority()
    import h5py
    import src.gate as G
    from pub import openshape_wrapper as ow
    from pub.openshape_colour_fusion import TAGS, lsm
    from pub.run_dttd_gate import CONDS
    from run_val import ALL, Split
    from src.encoder import COLOUR_TEMPLATE, DEPTH_TEMPLATE, Clip, class_prompts

    fus = json.loads((ROOT / f"results/pub/openshape_colour_fusion{sfx}.json").read_text(encoding="utf-8"))
    frozen, z = G.load_gate(ROOT / "models/gate_seed0.npz")
    with h5py.File(ROOT / "data/processed/scanobjectnn_rgb.h5", "r") as h:
        classes = [c.decode() for c in h["class_names"][:]]
    clip = Clip()
    td = clip.texts(class_prompts(classes, DEPTH_TEMPLATE)).cpu().numpy()
    tc = clip.texts(class_prompts(classes, COLOUR_TEMPLATE)).cpu().numpy()
    del clip
    VA = Split("val", td, tc, float(z["t_d"]), float(z["t_c"]))
    rows = []
    for s in ALL:
        c, x = VA.c[s], VA.x(s)
        rows.append(("ScanObjectNN val", "depth", s, stats(c["lpd"], VA.y, x[:, 8])))
        if c["avail"].all():
            rows.append(("ScanObjectNN val", "colour", s, stats(c["lpc"], VA.y, x[:, 11])))
        for m in ("b32", "g14"):
            text = ow.text_features(m, classes)
            f = np.load(ROOT / f"data/cache/{TAGS[m]}/val/{s.split(':')[0]}_L{s.split(':')[1]}.npz")["feat"].astype(np.float32)
            rows.append(("ScanObjectNN val", f"OpenShape {m}", s, stats(lsm(ow.logits(f, text), fus[f"scanobjectnn_val_{m}"]["t_openshape"]), VA.y)))
    cache = ROOT / "data/cache/dttd_ours_x/all"
    C = {s: dict(np.load(cache / f"{s.split(':')[0]}_L{s.split(':')[1]}.npz")) for s in CONDS}
    y = C["clean:0"]["label"]
    with h5py.File(ROOT / "data/processed/dttd2_objects.h5", "r") as h:
        dclasses = [c.decode() for c in h["class_names"][:]]
    text = ow.text_features("b32", dclasses)
    for s in CONDS:
        c = C[s]
        rows.append(("DTTD real", "depth", s, stats(c["lpd"], y, c["x"][:, 8])))
        if c["avail"].all():
            rows.append(("DTTD real", "colour", s, stats(c["lpc"], y, c["x"][:, 11])))
        f = np.load(ROOT / f"data/cache/openshape_b32_noswap/dttd_all/{s.split(':')[0]}_L{s.split(':')[1]}.npz")["feat"].astype(np.float32)
        rows.append(("DTTD real", "OpenShape b32", s, stats(lsm(ow.logits(f, text), fus["scanobjectnn_val_b32"]["t_openshape"]), y)))

    # threshold on ScanObjectNN only
    son = [r for r in rows if r[0] == "ScanObjectNN val"]
    dt = [r for r in rows if r[0] == "DTTD real"]

    def bal(rs, tau):
        b = np.array([r[3]["broken"] for r in rs]); f = np.array([r[3]["spread"] < tau for r in rs])
        tpr = (f & b).sum() / max(b.sum(), 1); tnr = (~f & ~b).sum() / max((~b).sum(), 1)
        return 0.5 * (tpr + tnr), int((f & b).sum()), int(b.sum()), int((f & ~b).sum()), int((~b).sum())

    taus = np.round(np.arange(0.30, 0.995, 0.01), 2)
    scores = [bal(son, t)[0] for t in taus]
    tau = float(taus[int(np.argmax(scores))])
    out = {"tau": tau, "tau_rule": "max balanced accuracy of 'spread < tau' vs 'acc < 2x chance' on ScanObjectNN validation conditions",
           "flag_scanobjectnn": dict(zip(("balanced_acc", "broken_flagged", "broken", "ok_flagged", "ok"), bal(son, tau))),
           "flag_dttd": dict(zip(("balanced_acc", "broken_flagged", "broken", "ok_flagged", "ok"), bal(dt, tau)))}
    out["correlation_with_accuracy_over_chance"] = {}
    for stat in ("maxp", "spread", "top_share", "view_agree"):
        rs = [r for r in rows if stat in r[3]]
        out["correlation_with_accuracy_over_chance"][stat] = {
            "spearman_all": spearman([r[3][stat] for r in rs], [r[3]["acc"] / r[3]["chance"] for r in rs]), "points": len(rs)}

    # zero-label fusion on DTTD
    flag = {(r[1], r[2]): r[3]["spread"] < tau for r in dt}
    spread = {(r[1], r[2]): r[3]["spread"] for r in dt}
    zl, zp, fg, co = {}, {}, {}, {}
    for s in CONDS:
        c = C[s]
        w_fr = frozen.weight(c["x"], c["avail"])
        fd, fc = flag[("depth", s)], flag.get(("colour", s), False)
        w = np.zeros(len(y)) if (fd and not fc) else (np.ones(len(y)) if (fc and not fd) else w_fr)
        w = np.where(c["avail"], w, 1.0)
        zl[s] = float((G.fuse(c["lpd"], c["lpc"], w).argmax(1) == y).mean())
        # POST-HOC variant (written after seeing the DTTD code-check output): when both are flagged, keep the
        # branch with the larger spread instead of falling back to the frozen gate
        if fd and fc:
            w = np.where(c["avail"], float(spread[("depth", s)] > spread[("colour", s)]), 1.0)
        zp[s] = float((G.fuse(c["lpd"], c["lpc"], w).argmax(1) == y).mean())
        fg[s] = float((G.fuse(c["lpd"], c["lpc"], w_fr).argmax(1) == y).mean())
        co[s] = float(((c["lpc"].argmax(1) == y) & c["avail"]).mean())
    from pub.run_openshape_val import SEEN, UNSEEN
    sn = [s for s in SEEN if s in CONDS and s != "colour_missing:0"]; un = [s for s in UNSEEN if s in CONDS]
    out["dttd_zero_label_fusion"] = {name: {"clean": d["clean:0"], "seen": float(np.mean([d[s] for s in sn])), "unseen": float(np.mean([d[s] for s in un])),
                                            "per_condition": d} for name, d in (("zero-label rule (pre-set)", zl), ("zero-label rule, post-hoc variant: both flagged -> larger spread", zp),
                                                                                ("frozen gate", fg), ("colour only", co))}
    out["rows"] = [{"data": a, "branch": b, "condition": s, **r} for a, b, s, r in rows]

    rd = ROOT / "results/pub"
    (rd / f"label_free_check{sfx}.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    L = ["# Label-free check: can a broken branch be spotted from its own predictions?", "",
         "Spread = entropy of the predicted-class histogram / log K (1 = all classes used, 0 = one class). "
         "Broken = accuracy below 2 × chance.", "", "## Clean condition", "",
         "| data | branch | accuracy | × chance | mean maxp | spread | top-class share | view agreement |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for a, b, s, r in rows:
        if s == "clean:0":
            L.append(f"| {a} | {b} | {100 * r['acc']:.1f} | {r['acc'] / r['chance']:.1f} | {r['maxp']:.2f} | {r['spread']:.2f} | "
                     f"{100 * r['top_share']:.0f}% | {r.get('view_agree', float('nan')):.2f} |")
    L += ["", "## Which statistic follows accuracy? (Spearman over all data × branch × condition points)", "",
          "| statistic | Spearman with accuracy / chance | points |", "|---|---:|---:|"]
    for k, v in out["correlation_with_accuracy_over_chance"].items():
        L.append(f"| {k} | {v['spearman_all']:+.2f} | {v['points']} |")
    fs, fd_ = out["flag_scanobjectnn"], out["flag_dttd"]
    L += ["", f"## Zero-label rule: flag a branch when spread < {tau:.2f} (chosen on ScanObjectNN validation)", "",
          f"- ScanObjectNN validation: {fs['broken_flagged']}/{fs['broken']} broken branch-conditions flagged, "
          f"{fs['ok_flagged']}/{fs['ok']} working ones flagged by mistake (balanced accuracy {fs['balanced_acc']:.2f}).",
          f"- DTTD real (rule unchanged): {fd_['broken_flagged']}/{fd_['broken']} broken flagged, {fd_['ok_flagged']}/{fd_['ok']} working "
          f"flagged by mistake (balanced accuracy {fd_['balanced_acc']:.2f}).", "",
          "| DTTD real | clean | seen (no camera-off) | unseen |", "|---|---:|---:|---:|"]
    for name, d in out["dttd_zero_label_fusion"].items():
        L.append(f"| {name} | {100 * d['clean']:.1f} | {100 * d['seen']:.1f} | {100 * d['unseen']:.1f} |")
    L += ["", "## DTTD conditions: which branches the rule flags", "", "| condition | depth spread | flagged | colour spread | flagged |", "|---|---:|---|---:|---|"]
    for s in CONDS:
        d = next(r[3] for r in dt if r[1] == "depth" and r[2] == s)
        c = next((r[3] for r in dt if r[1] == "colour" and r[2] == s), None)
        L.append(f"| {s} | {d['spread']:.2f} | {'yes' if d['spread'] < tau else 'no'} | "
                 + (f"{c['spread']:.2f} | {'yes' if c['spread'] < tau else 'no'} |" if c else "camera off | |"))
    (rd / f"label_free_check{sfx}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
