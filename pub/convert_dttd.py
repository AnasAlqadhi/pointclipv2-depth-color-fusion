"""P5: DTTD-Mobile (iPhone 14 Pro RGB-D, MIT; Huang et al., CVPRW 2025) -> coloured object point clouds in the same
h5 layout as data/processed/scanobjectnn_rgb.h5, so our pipeline and OpenShape can read it.

Real sensor data: iPhone LiDAR depth is low-resolution and noisy, which is the reason to use it.
Read straight from the zip (no 14 GB extraction). Conventions follow the official loader
(github.com/augcog/DTTD2, dataset/dttd_iphone/dataset.py): depth uint16 in mm (cam_scale 1000), label.png holds
object ids, meta.json has 'objects' and 'intrinsic'; colour, depth and label are pixel-aligned.

Choices fixed before any result:
- REAL frames only: the zip also holds 20,000 rendered frames in root/data/synthetic (training material of the
  DTTD authors); they are skipped unless --include-synthetic (bug found 12 Dec: the first conversion included
  them, 1,406 of 3,586 objects);
- every --step-th frame of each scene (default 30) to avoid near-duplicate views;
- an object is kept if it has >= --min-px labelled pixels with valid depth (default 500);
- edge clean-up (iPhone depth is ~7.5x lower-resolution than the colour image, so mask edges pick up background
  depth): erode the label mask by --erode px (8) and keep points within --z-window m (0.20) of the median depth;
  chosen from object extents only (11 Dec check: without it an apple spanned 2.3 m in depth), before any result;
- at most --max-points points per object (random, seed 0);
- camera frame (x right, y down, z forward) -> y flipped so +Y is up, as in our ScanObjectNN data;
- class names = object folder names with '_modified' removed and '_' -> ' ' (e.g. 'tomato can');
- split: the official train/test frame lists (root/*_data_list.txt; they cover 29,859 of 47,668 frames, the rest is
  stored as 'none' in official_list and counts as not-test), else every 5th scene held out.

Usage:  python pub/convert_dttd.py                 (all; resumable is not needed, it is one pass)
        python pub/convert_dttd.py --limit 5       (quick check on 5 frames)
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pub import guard  # noqa: E402

ZIP = ROOT / "data/external/dttd2/DTTD-Mobile.zip"
OUT = ROOT / "data/processed/dttd2_objects.h5"

# official id -> name (dataset_config/objectids.csv in github.com/augcog/DTTD2; id 16 is not used)
OBJECT_IDS = {1: "mac_cheese_modified", 2: "tomato_can_modified", 3: "tuna_can_modified", 4: "cereal_box_modified",
              5: "clam_can_modified", 6: "spam_modified", 7: "cheezit_box_modified", 8: "mustard_modified",
              9: "pop_tarts_modified", 10: "black_expo_marker", 11: "blue_expo_marker", 12: "pink_expo_marker",
              13: "itoen_green_tea", 14: "apple", 15: "pear", 17: "pocky_pink_modified", 18: "pocky_red_modified",
              19: "pocky_white_modified"}


def _scene(member: str) -> str:
    """'root/data/scene12/data/00030_meta.json' -> 'scene12'."""
    m = re.search(r"/data/(scene[^/]+)/data/", member)
    return m.group(1) if m else Path(member).parent.parent.name


def clean_name(n: str) -> str:
    return n.replace("_modified", "").replace("_", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=30)
    ap.add_argument("--min-px", type=int, default=500)
    ap.add_argument("--max-points", type=int, default=8192)
    ap.add_argument("--erode", type=int, default=8, help="mask erosion in colour pixels (depth is ~7.5x lower-res)")
    ap.add_argument("--z-window", type=float, default=0.20, help="keep points within this many metres of the median depth")
    ap.add_argument("--limit", type=int, default=0, help="only this many frames (quick check)")
    ap.add_argument("--include-synthetic", action="store_true",
                    help="also use root/data/synthetic (20,000 rendered frames the DTTD authors use for training); off: real iPhone only")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--min-free-gb", type=float, default=2.0)
    args = ap.parse_args()
    guard.require(args.min_free_gb, "the DTTD conversion")
    guard.low_priority()

    zf = zipfile.ZipFile(ZIP)
    names = zf.namelist()
    metas = sorted(n for n in names if n.endswith("_meta.json"))
    if not args.include_synthetic:
        n_syn = sum("/data/synthetic/" in m for m in metas)
        metas = [m for m in metas if "/data/synthetic/" not in m]
        print(f"skipping {n_syn} synthetic frames (real iPhone frames only)", flush=True)
    print(f"{len(metas)} frames in the zip", flush=True)
    lists = {}
    for split in ("train", "test"):
        cand = [n for n in names if n.endswith(f"{split}_data_list.txt")]
        if cand:
            lists[split] = {l.strip() for l in zf.read(cand[0]).decode().splitlines() if l.strip()}
    print("official lists:", {k: len(v) for k, v in lists.items()} or "none (split by scene)", flush=True)

    by_scene: dict[str, list[str]] = {}
    for m in metas:
        by_scene.setdefault(_scene(m), []).append(m)
    chosen = [m for sc in sorted(by_scene) for m in sorted(by_scene[sc])[::args.step]]
    if args.limit:
        chosen = chosen[:args.limit]
    print(f"{len(by_scene)} scenes, using {len(chosen)} frames (every {args.step}th)", flush=True)

    ids = sorted(OBJECT_IDS)
    cls_index = {i: k for k, i in enumerate(ids)}
    rng = np.random.default_rng(0)
    xyz_l, rgb_l, cnt_l, lab_l, file_l, scene_l, test_l, npx_l, off_l = [], [], [], [], [], [], [], [], []
    for k, m in enumerate(chosen):
        base = m[: -len("_meta.json")]
        meta = json.loads(zf.read(m))
        depth = np.array(Image.open(io.BytesIO(zf.read(base + "_depth.png"))), dtype=np.uint16)
        label = np.array(Image.open(io.BytesIO(zf.read(base + "_label.png"))))
        img = np.array(Image.open(io.BytesIO(zf.read(base + "_color.jpg"))).convert("RGB"))
        if not (depth.shape == label.shape == img.shape[:2]):
            raise SystemExit(f"{base}: shapes differ depth {depth.shape} label {label.shape} colour {img.shape}")
        cam = np.array(meta["intrinsic"], dtype=np.float64)
        fx, fy, cx, cy = cam[0, 0], cam[1, 1], cam[0, 2], cam[1, 2]
        rel = re.sub(r"^.*?/data/(scene[^/]+/data/\d+)$", r"\1", base)
        scene = _scene(m)
        official = "test" if rel in lists.get("test", ()) else "train" if rel in lists.get("train", ()) else "none"
        is_test = (official == "test") if lists else None
        for oid in np.array(meta["objects"]).flatten().astype(int):
            if oid not in cls_index:
                continue
            mask = label == oid
            if args.erode:
                mask = binary_erosion(mask, iterations=args.erode)
            mask &= depth > 0
            v, u = np.nonzero(mask)
            if len(v) < args.min_px:
                continue
            zz = depth[v, u] / 1000.0
            ok = np.abs(zz - np.median(zz)) <= args.z_window
            v, u = v[ok], u[ok]
            if len(v) < args.min_px:
                continue
            if len(v) > args.max_points:
                s = rng.choice(len(v), args.max_points, replace=False)
                v, u = v[s], u[s]
            z = depth[v, u] / 1000.0
            p = np.stack([(u - cx) * z / fx, -((v - cy) * z / fy), z], 1).astype(np.float32)  # y flipped: +Y up
            xyz_l.append(p)
            rgb_l.append(img[v, u].astype(np.uint8))
            cnt_l.append(len(p))
            npx_l.append(int(ok.sum()))
            lab_l.append(cls_index[oid])
            file_l.append(f"{rel}/{oid}")
            scene_l.append(scene)
            test_l.append(is_test)
            off_l.append(official)
        if (k + 1) % 100 == 0:
            print(f"{k + 1}/{len(chosen)} frames, {len(lab_l)} objects", flush=True)

    if not lab_l:
        raise SystemExit("no objects found")
    if test_l[0] is None:  # no official list: hold out every 5th scene
        scenes = sorted(set(scene_l))
        held = set(scenes[::5])
        test_l = [s in held for s in scene_l]
    n, P = len(lab_l), max(cnt_l)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as h:
        X = h.create_dataset("obj_xyz", (n, P, 3), np.float32, compression="gzip")
        C = h.create_dataset("obj_rgb", (n, P, 3), np.uint8, compression="gzip")
        for j in range(n):
            X[j, :cnt_l[j]] = xyz_l[j]
            C[j, :cnt_l[j]] = rgb_l[j]
        h["obj_count"] = np.array(cnt_l, np.int32)
        h["label"] = np.array(lab_l, np.int64)
        h["is_test"] = np.array(test_l, bool)
        h["pixels"] = np.array(npx_l, np.int32)
        h["official_list"] = np.array(off_l, dtype="S")  # 'train' / 'test' / 'none' (frame in neither list)
        h["file"] = np.array(file_l, dtype="S")
        h["scene"] = np.array(scene_l, dtype="S")
        h["class_names"] = np.array([clean_name(OBJECT_IDS[i]) for i in ids], dtype="S")
        h.attrs["source"] = "DTTD-Mobile (HF ZixunH/DTTD2-IPhone), MIT"
        h.attrs["params"] = json.dumps(vars(args))
    lab = np.array(lab_l)
    print(json.dumps({"objects": n, "frames": len(chosen), "scenes": len(set(scene_l)), "test_objects": int(np.sum(test_l)),
                      "official_list": {k: off_l.count(k) for k in ("train", "test", "none")},
                      "per_class": {clean_name(OBJECT_IDS[i]): int((lab == cls_index[i]).sum()) for i in ids},
                      "points_median": int(np.median(cnt_l)), "out": str(out)}, indent=1))


if __name__ == "__main__":
    main()
