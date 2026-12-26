"""Run the real demo program (demo/demo.py Pipeline, frozen gate) on the scans used in the short video and save every output.

Nothing here is a new experiment: the frozen model is applied to scans for illustration only, nothing is chosen from it.
  A  three fixed cases from demo/cases.json (table clean / dark camera, box with a wrong colour)
  B  eight test scans picked at random (seed 0, no hand picking)
  C  one real iPhone photo from DTTD-Mobile (scene39/00120), all four labelled objects in it. This photo was CHOSEN
     because it shows right and wrong answers; over all 2,180 phone objects the gate is right 19.1% of the time.
Run from practical/:  ../project/.venv/Scripts/python.exe demo/run_real_cases.py
Writes data/cache/real_video/ (not in git: licensed data).
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "demo")]
from pub import guard  # noqa: E402

guard.require(1.6, "the demo run")
guard.low_priority()
import demo as D  # noqa: E402
from src import corruptions, data  # noqa: E402
from src.encoder import COLOUR_TEMPLATE, DEPTH_TEMPLATE, class_prompts  # noqa: E402

OUT = ROOT / "data/cache/real_video"
OUT.mkdir(parents=True, exist_ok=True)
PHONE = "scene39/data/00120"
pipe = D.Pipeline()
meta, log = [], []


def save(key, title, true, x, c, classes, **kw):
    r = pipe.run(x, c, **kw)
    cx, cc = kw.get("colour_xyz", x), kw.get("colour_rgb", c)
    np.savez_compressed(OUT / f"{key}.npz", xyz=x, rgb=c, colour_xyz=cx, colour_rgb=cc, depth_img=r["depth_img"], colour_img=r["colour_img"])
    top = lambda p: [classes[int(p.argmax())], float(p.max())]  # noqa: E731
    m = {"key": key, "title": title, "true": classes[true], "w_depth": r["w"], "depth": top(r["p_depth"]),
         "colour": top(r["p_colour"]), "fused": top(r["p_fused"]), "ms": r["ms"]}
    m["right"] = m["fused"][0] == m["true"]
    meta.append(m)
    print(f"\n{title}\n" + D.describe(r, classes, true), flush=True)


o = data.load("test")
pipe.run(o.xyz[0], o.rgb[0])  # warm-up, so the times below are normal ones
cases = json.loads((ROOT / "demo/cases.json").read_text())["cases"]
k = cases["typical_then_low_light"]
save("A1_table_clean", "table, clean scan", int(o.label[k]), o.xyz[k], o.rgb[k], o.classes)
x, c = corruptions.apply("low_light", 3, o.xyz[k], o.rgb[k], int(o.index[k]), 0)
save("A2_table_dark", "table, dark camera (simulated)", int(o.label[k]), x, c, o.classes)
k, f = cases["conflict_failure"]["index"], cases["conflict_failure"]["colour_from"]
save("A3_box_wrong_colour", "box, colour from another object (simulated)", int(o.label[k]), o.xyz[k], o.rgb[k], o.classes,
     colour_xyz=o.xyz[f], colour_rgb=o.rgb[f])
for n, k in enumerate(np.random.default_rng(0).choice(len(o.label), 8, replace=False)):
    save(f"B{n}", f"random test scan {k}", int(o.label[k]), o.xyz[k], o.rgb[k], o.classes)

with h5py.File(ROOT / "data/processed/dttd2_objects.h5", "r") as h:
    cls = [s.decode() for s in h["class_names"][:]]
    files = [s.decode() for s in h["file"][:]]
    pipe.classes = cls
    pipe.td = pipe.clip.texts(class_prompts(cls, DEPTH_TEMPLATE)).cpu().numpy()
    pipe.tc = pipe.clip.texts(class_prompts(cls, COLOUR_TEMPLATE)).cpu().numpy()
    for i in [i for i, s in enumerate(files) if s.startswith(PHONE + "/")]:
        cnt = int(h["obj_count"][i])  # same sampling as pub/dttd_data.py
        s = np.random.default_rng([0, i]).choice(cnt, 2048, replace=cnt < 2048)
        save(f"C_{files[i].split('/')[-1]}", f"iPhone photo, object {files[i]}", int(h["label"][i]),
             h["obj_xyz"][i, :cnt][s], h["obj_rgb"][i, :cnt][s] / np.float32(255), cls)
with zipfile.ZipFile(ROOT / "data/external/dttd2/DTTD-Mobile.zip") as z:
    base = next(n for n in z.namelist() if n.endswith(PHONE + "_color.jpg"))[:-len("_color.jpg")]
    for s in ("_color.jpg", "_label.png", "_depth.png"):
        (OUT / f"phone{s}").write_bytes(z.read(base + s))
print(Image.open(io.BytesIO((OUT / "phone_color.jpg").read_bytes())).size)
(OUT / "runs.json").write_text(json.dumps(meta, indent=1))
