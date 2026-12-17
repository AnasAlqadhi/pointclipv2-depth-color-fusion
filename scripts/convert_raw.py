"""Convert official ScanObjectNN raw objects (with per-point RGB) into one compact HDF5 file.

Reads each main object file straight from data/raw/object_dataset.zip (nothing is unpacked to disk).
Raw format (official README): float32; first value = point count m; then m x 11 values
    x y z nx ny nz r g b instance_label semantic_label
For every object in data/meta/main_split.txt we store two point sets, each subsampled to at most N points
with a fixed seed:
    obj_*  object only (points whose instance_label equals the object's instance label in object_labels.txt)
    bg_*   object + surrounding background (all points in the file), with a mask marking object points
Python's zipfile checks each entry's CRC32 while reading, so a corrupt entry raises an error.

Usage (from practical/):
    ../project/.venv/Scripts/python.exe scripts/convert_raw.py
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
import zipfile
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def lower_priority() -> None:
    """Below-normal priority on Windows so the laptop stays usable while teaching."""
    if sys.platform == "win32":
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)  # BELOW_NORMAL_PRIORITY_CLASS


def read_split(meta: Path):
    """main_split.txt rows: '<scene>_<id>.bin<TAB><label>[<TAB>t]'."""
    rows = []
    for line in (meta / "main_split.txt").read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        rows.append({"file": parts[0], "label": int(parts[1]), "test": len(parts) > 2 and parts[2] == "t"})
    return rows


def read_labels(meta: Path):
    """object_labels.txt rows: scene, object_id, class, instance_label -> keyed by '<scene>_<id>.bin'."""
    out = {}
    for line in (meta / "object_labels.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        scene, oid, cls, inst = parts[:4]
        out[f"{scene}_{oid}.bin"] = {"scene": scene, "class": cls, "instance": int(inst)}
    return out


def subsample(n_total: int, n_max: int, rng: np.random.Generator) -> np.ndarray:
    if n_total <= n_max:
        return np.arange(n_total)
    return np.sort(rng.choice(n_total, size=n_max, replace=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(ROOT / "data/raw/object_dataset.zip"))
    ap.add_argument("--meta", default=str(ROOT / "data/meta"))
    ap.add_argument("--out", default=str(ROOT / "data/processed/scanobjectnn_rgb.h5"))
    ap.add_argument("--max-points", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="convert only the first K objects (smoke test)")
    args = ap.parse_args()
    lower_priority()

    meta = Path(args.meta)
    split = read_split(meta)
    labels = read_labels(meta)
    classes = [c.strip() for c in (meta / "shape_names_ext.txt").read_text().splitlines() if c.strip()]
    if args.limit:
        split = split[: args.limit]
    n, N = len(split), args.max_points
    rng = np.random.default_rng(args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    zf = zipfile.ZipFile(args.zip)
    index = {}
    for name in zf.namelist():
        base = name.rsplit("/", 1)[-1]
        if name.endswith(".bin") and not base.endswith(("_indices.bin", "_part.bin", "_bug.bin")):
            index.setdefault(base, []).append(name)

    problems, stats = [], []
    t0 = time.time()
    with h5py.File(out, "w") as h:
        d = {
            "obj_xyz": h.create_dataset("obj_xyz", (n, N, 3), "f4", compression="gzip", compression_opts=4, chunks=(1, N, 3)),
            "obj_rgb": h.create_dataset("obj_rgb", (n, N, 3), "u1", compression="gzip", compression_opts=4, chunks=(1, N, 3)),
            "obj_normal": h.create_dataset("obj_normal", (n, N, 3), "f2", compression="gzip", compression_opts=4, chunks=(1, N, 3)),
            "obj_count": h.create_dataset("obj_count", (n,), "i4"),
            "bg_xyz": h.create_dataset("bg_xyz", (n, N, 3), "f4", compression="gzip", compression_opts=4, chunks=(1, N, 3)),
            "bg_rgb": h.create_dataset("bg_rgb", (n, N, 3), "u1", compression="gzip", compression_opts=4, chunks=(1, N, 3)),
            "bg_mask": h.create_dataset("bg_mask", (n, N), "bool", compression="gzip", compression_opts=4, chunks=(1, N)),
            "bg_count": h.create_dataset("bg_count", (n,), "i4"),
        }
        label_arr = np.zeros(n, "i4")
        test_arr = np.zeros(n, bool)
        files, scenes = [], []
        for i, row in enumerate(split):
            f = row["file"]
            info = labels.get(f)
            cls_from_split = classes[row["label"]]
            matches = index.get(f, [])
            # prefer the entry in the folder of the split's class
            entry = next((m for m in matches if f"/{cls_from_split}/" in m), matches[0] if matches else None)
            label_arr[i], test_arr[i] = row["label"], row["test"]
            files.append(f)
            scenes.append(info["scene"] if info else "")
            if entry is None or info is None:
                problems.append({"file": f, "issue": "missing zip entry or label row"})
                continue
            if info["class"] != cls_from_split:
                problems.append({"file": f, "issue": f"class mismatch split={cls_from_split} labels={info['class']}"})
            raw = np.frombuffer(zf.read(entry), dtype="<f4")
            m = int(raw[0])
            if raw.size != 1 + 11 * m:
                problems.append({"file": f, "issue": f"size {raw.size} != 1+11*{m}"})
                continue
            pts = raw[1:].reshape(m, 11)
            xyz, nrm, rgb = pts[:, 0:3], pts[:, 3:6], pts[:, 6:9]
            inst = pts[:, 9].astype(np.int64)
            obj = inst == info["instance"]
            rgb_u8 = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)

            oi = np.flatnonzero(obj)
            sel = oi[subsample(len(oi), N, rng)]
            k = len(sel)
            d["obj_xyz"][i, :k] = xyz[sel]
            d["obj_rgb"][i, :k] = rgb_u8[sel]
            d["obj_normal"][i, :k] = nrm[sel].astype(np.float16)
            d["obj_count"][i] = k

            sel_b = subsample(m, N, rng)
            kb = len(sel_b)
            d["bg_xyz"][i, :kb] = xyz[sel_b]
            d["bg_rgb"][i, :kb] = rgb_u8[sel_b]
            d["bg_mask"][i, :kb] = obj[sel_b]
            d["bg_count"][i] = kb

            stats.append({
                "file": f, "points": m, "object_points": int(obj.sum()),
                "rgb_min": float(rgb.min()), "rgb_max": float(rgb.max()),
            })
            if k == 0:
                problems.append({"file": f, "issue": "no points match the object's instance label"})
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{n} objects, {time.time() - t0:.0f} s", flush=True)

        h.create_dataset("label", data=label_arr)
        h.create_dataset("is_test", data=test_arr)
        h.create_dataset("file", data=np.array(files, dtype="S"))
        h.create_dataset("scene", data=np.array(scenes, dtype="S"))
        h.create_dataset("class_names", data=np.array(classes, dtype="S"))
        h.attrs.update({"max_points": N, "seed": args.seed, "source_zip": Path(args.zip).name,
                        "format": "xyz float32, rgb uint8 0-255, normal float16; rows padded with zeros past *_count"})

    pts_arr = np.array([s["points"] for s in stats]) if stats else np.zeros(1)
    obj_arr = np.array([s["object_points"] for s in stats]) if stats else np.zeros(1)
    summary = {
        "objects_in_split": n, "converted": len(stats), "problems": problems,
        "test_objects": int(test_arr.sum()), "train_objects": int((~test_arr).sum()),
        "points_per_file": {"min": int(pts_arr.min()), "median": float(np.median(pts_arr)), "max": int(pts_arr.max())},
        "object_points": {"min": int(obj_arr.min()), "median": float(np.median(obj_arr)), "max": int(obj_arr.max())},
        "objects_with_fewer_than_max_points": int((obj_arr < N).sum()),
        "rgb_range": [min(s["rgb_min"] for s in stats), max(s["rgb_max"] for s in stats)] if stats else None,
        "max_points": N, "seed": args.seed, "seconds": round(time.time() - t0, 1),
    }
    summ_path = out.with_suffix(".summary.json")
    summ_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "problems"}, indent=2))
    print(f"problems: {len(problems)} (details in {summ_path})")


if __name__ == "__main__":
    main()
