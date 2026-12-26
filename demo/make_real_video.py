"""Short silent video (about 80 s) of the real program on real scans, drawn from the outputs saved by demo/run_real_cases.py.
Every picture, weight, answer and time on screen is read from data/cache/real_video/; the animation only paces them.

Run from practical/ (needs Pillow, numpy, imageio-ffmpeg):  python demo/make_real_video.py
"""
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/cache/real_video"
OUT = ROOT / "submission/Alqadhi_YZM5110_Practical_Demo_Real_Data.mp4"
W, H, FPS = 1920, 1080, 20
BG, INK, MUTED, MAROON, GOLD, WHITE = "#F6F2EA", "#2B2521", "#7A6C5D", "#4D1C1C", "#D9A83A", "#FFFFFF"
BLUE, ORANGE, GREEN, RED, LINE = "#257DE0", "#E0601C", "#1E8E4E", "#C62828", "#DDD3C4"
RUNS = {m["key"]: m for m in json.loads((SRC / "runs.json").read_text())}
_f = {}


def font(size, bold=False):
    if (size, bold) not in _f:
        _f[size, bold] = ImageFont.truetype(f"C:/Windows/Fonts/{'arialbd' if bold else 'arial'}.ttf", size)
    return _f[size, bold]


def base(title, caption, tag=None):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((80, 42), title, font=font(54, True), fill=INK)
    if tag:
        w = d.textlength(tag, font=font(30, True))
        d.rectangle([W - 120 - w, 48, W - 80, 100], fill=MAROON)
        d.text((W - 100 - w, 56), tag, font=font(30, True), fill=WHITE)
    for i, ln in enumerate(caption.split("\n")):
        d.text((80, 962 + i * 46), ln, font=font(36), fill=MAROON)
    return im


class Cloud:
    def __init__(self, xyz, rgb, phone=False):
        p = xyz - (xyz.max(0) + xyz.min(0)) / 2
        self.p, self.phone = p / np.linalg.norm(p, axis=1).max(), phone
        self.c = [tuple(int(v) for v in c) for c in (np.clip(rgb, 0, 1) * 255).round()]

    def draw(self, size, t):
        a = np.deg2rad(35 * np.sin(t * 0.9) if self.phone else 40 * t)
        x, y, z = self.p.T
        x, z = x * np.cos(a) - z * np.sin(a), x * np.sin(a) + z * np.cos(a)
        near = -z if self.phone else z  # phone data: camera frame, z points away from the viewer
        im = Image.new("RGB", (size, size), WHITE)
        d = ImageDraw.Draw(im)
        s, r = size * 0.47, max(3, size // 95)
        px, py = size / 2 + x * s, size / 2 - y * s
        for i in np.argsort(near):
            d.ellipse([px[i] - r, py[i] - r, px[i] + r, py[i] + r], fill=self.c[i])
        return im


def verdict(m):
    return ("CORRECT", GREEN) if m["right"] else ("WRONG", RED)


def case(key, title, caption, tag=None, seconds=10.5):
    """scan -> depth and colour pictures -> what each one says -> trust -> answer"""
    m, z = RUNS[key], np.load(SRC / f"{key}.npz")
    other = key == "A3_box_wrong_colour"
    clouds = [Cloud(z["xyz"], z["rgb"])]
    if other:
        clouds.append(Cloud(z["colour_xyz"], z["colour_rgb"]))
    size, views, cell = 540, (0, 1, 3, 5, 6, 8), 165
    b = base(title, caption, tag)
    d = ImageDraw.Draw(b)
    d.text((80, 135), "1. Real 3D scan" + (" (shape)" if other else ""), font=font(34, True), fill=INK)
    d.text((690, 135), "2. Depth pictures (6 of 10)", font=font(34, True), fill=BLUE)
    d.text((690, 545), "3. Colour pictures (6 of 10)", font=font(34, True), fill=ORANGE)
    d.text((1290, 135), "4. What the program says", font=font(34, True), fill=INK)
    for n in range(int(seconds * FPS)):
        t = n / FPS
        im = b.copy()
        d = ImageDraw.Draw(im)
        if other:
            im.paste(clouds[0].draw(350, t), (80, 185))
            d.text((80, 550), "Colour taken from another object", font=font(30, True), fill=INK)
            im.paste(clouds[1].draw(350, t), (80, 595))
            d.multiline_text((450, 195), f"True object:\n{m['true']}", font=font(32), fill=INK, spacing=10)
        else:
            im.paste(clouds[0].draw(size, t), (80, 190))
            d.text((80, 745), f"True object: {m['true']}", font=font(34), fill=INK)
            d.text((80, 795), "2,048 points from a real room scan", font=font(28), fill=MUTED)
        for arr, y0, t0 in (("depth_img", 185, 1.2), ("colour_img", 595, 2.6)):
            for j, v in enumerate(views):
                if t >= t0 + j * 0.18:
                    im.paste(Image.fromarray(z[arr][v]).resize((cell, cell)), (690 + (j % 3) * (cell + 8), y0 + (j // 3) * (cell + 8)))
        if t >= 4.2:
            d.text((1290, 205), "Depth says", font=font(30), fill=MUTED)
            d.text((1290, 240), m["depth"][0], font=font(52, True), fill=BLUE)
        if t >= 4.8:
            d.text((1580, 205), "Colour says", font=font(30), fill=MUTED)
            d.text((1580, 240), m["colour"][0], font=font(52, True), fill=ORANGE)
        if t >= 5.4:
            w = 0.5 + (m["w_depth"] - 0.5) * min(1, (t - 5.4) / 0.9)
            d.text((1290, 365), "The gate decides who to trust", font=font(30), fill=MUTED)
            x = 1290 + 550 * w
            if w > 0.004:
                d.rectangle([1290, 410, x, 470], fill=BLUE)
            if w < 0.996:
                d.rectangle([x, 410, 1840, 470], fill=ORANGE)
            if t >= 6.3:
                d.text((1290, 482), f"depth {m['w_depth']:.2f}", font=font(32, True), fill=BLUE)
                d.text((1840, 482), f"colour {1 - m['w_depth']:.2f}", font=font(32, True), fill=ORANGE, anchor="ra")
        if t >= 6.8:
            v, col = verdict(m)
            d.rectangle([1290, 590, 1840, 830], fill=WHITE, outline=col, width=6)
            d.text((1320, 612), "Final answer", font=font(30), fill=MUTED)
            d.text((1320, 652), m["fused"][0], font=font(84, True), fill=INK)
            d.text((1320, 765), v, font=font(40, True), fill=col)
            d.text((1290, 850), f"Program time: {m['ms']:.0f} ms", font=font(28), fill=MUTED)
        yield im


def random_eight(seconds=17):
    keys = [f"B{i}" for i in range(8)]
    clouds = [Cloud(*(np.load(SRC / f"{k}.npz")[a] for a in ("xyz", "rgb"))) for k in keys]
    b = base("8 real scans, picked at random", "No simulated problem in these scans. The computer picked them, not me.")
    for n in range(int(seconds * FPS)):
        t = n / FPS
        im = b.copy()
        d = ImageDraw.Draw(im)
        for i, k in enumerate(keys):
            x, y = 80 + (i % 4) * 445, 130 + (i // 4) * 405
            m = RUNS[k]
            done = t >= 1.5 + i * 1.3
            v, col = verdict(m)
            d.rectangle([x, y, x + 425, y + 390], fill=WHITE, outline=col if done else LINE, width=6 if done else 2)
            im.paste(clouds[i].draw(270, t + i), (x + 77, y + 10))
            d.text((x + 20, y + 285), f"True: {m['true']}", font=font(28), fill=MUTED)
            if done:
                d.text((x + 20, y + 325), f"Program: {m['fused'][0]}", font=font(36, True), fill=col)
        if t >= 12.6:
            ok = sum(RUNS[k]["right"] for k in keys)
            d.text((80, 1008), f"{ok} of 8 correct here. On all 587 test scans: 38.0% correct (15 object names, guessing gives about 7%).",
                   font=font(36, True), fill=INK)
        yield im


def phone(seconds=20):
    photo = Image.open(SRC / "phone_color.jpg").convert("RGB")
    lab = np.array(Image.open(SRC / "phone_label.png"))
    keys = [k for k in RUNS if k.startswith("C_")]
    k0 = min(1060 / photo.width, 790 / photo.height)
    ph = photo.resize((round(photo.width * k0), round(photo.height * k0)), Image.LANCZOS)
    b = base("Real iPhone photo with depth", "An iPhone took this photo and its depth (DTTD-Mobile, public data). The gate was never trained on it.\nThe boxes come from the dataset. The program only names the object inside each box.")
    b.paste(ph, (80, 135))
    items = []
    for k in keys:
        yy, xx = np.nonzero(lab == int(k[2:]))
        box = [80 + xx.min() * k0, 135 + yy.min() * k0, 80 + xx.max() * k0, 135 + yy.max() * k0]
        z = np.load(SRC / f"{k}.npz")
        items.append((RUNS[k], box, Cloud(z["xyz"], z["rgb"], phone=True)))
    items.sort(key=lambda i: i[1][0])
    step = 3.6
    for n in range(int(seconds * FPS)):
        t = n / FPS
        im = b.copy()
        d = ImageDraw.Draw(im)
        cur = min(int(max(t - 1.2, 0) / step), len(items) - 1)
        labels = []
        for i, (m, box, cloud) in enumerate(items):
            t0 = 1.2 + i * step
            v, col = verdict(m)
            if t >= t0:
                shown = t >= t0 + 1.6
                d.rectangle(box, outline=col if shown else GOLD, width=6)
                if shown:
                    labels.append((m, box, col))
            if i == cur and t >= t0:
                d.text((1200, 135), "3D points from the phone", font=font(34, True), fill=INK)
                im.paste(cloud.draw(420, t), (1200, 185))
                d.text((1200, 625), f"True object: {m['true']}", font=font(34), fill=INK)
                if t >= t0 + 0.8:
                    d.text((1200, 680), f"Trust: depth {m['w_depth']:.2f}, colour {1 - m['w_depth']:.2f}", font=font(34), fill=INK)
                if t >= t0 + 1.6:
                    d.text((1200, 740), "Program: ", font=font(44), fill=INK)
                    d.text((1200, 795), m["fused"][0], font=font(60, True), fill=col)
                    d.text((1200, 870), v, font=font(38, True), fill=col)
        for m, box, col in labels:  # drawn last, so no box covers a name
            w = d.textlength(m["fused"][0], font=font(30, True))
            d.rectangle([box[0], box[1] - 42, box[0] + w + 20, box[1]], fill=col)
            d.text((box[0] + 10, box[1] - 38), m["fused"][0], font=font(30, True), fill=WHITE)
        if t >= 1.2 + step * len(items):
            d.rectangle([80, 1005, W, H], fill=BG)
            ok = sum(i[0]["right"] for i in items)
            d.text((80, 1008), f"{ok} of {len(items)} correct in this photo, which I chose. On all 2,180 phone objects: only 19.1%. This is still hard.",
                   font=font(36, True), fill=INK)
        yield im


def dark(big, small, seconds):
    im = Image.new("RGB", (W, H), MAROON)
    d = ImageDraw.Draw(im)
    d.multiline_text((120, 330), big, font=font(88, True), fill=BG, spacing=24)
    d.multiline_text((120, 620), small, font=font(42), fill=GOLD, spacing=20)
    for _ in range(int(seconds * FPS)):
        yield im


def scenes():
    yield dark("The real program\non real 3D scans", "Anas Alqadhi  ·  YZM5110 Multimodal Learning\nOutputs saved from a real run, slowed down so you can follow", 4)
    yield case("A1_table_clean", "Normal scan", "The program turns one scan into depth and colour pictures, asks both, then decides who to trust.")
    yield case("A2_table_dark", "Same table, dark camera", "The colour is almost black, so the gate moves its trust to depth. The answer stays the same.", "Dark camera is simulated")
    yield random_eight()
    yield phone()
    yield case("A3_box_wrong_colour", "A failure: wrong colour", "The gate trusts the wrong colour and gives a wrong name. This problem is still open.", "Wrong colour is simulated")
    yield dark("Thank you", "Code: github.com/AnasAlqadhi/pointclipv2-depth-color-fusion", 4)


def render(part, path):
    import imageio_ffmpeg
    p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                          "-threads", "2", str(path)], stdin=subprocess.PIPE)
    for i, s in enumerate(scenes()):
        if i in part:
            for f in s:
                p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait():
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:  # worker: scene numbers, output file
        render([int(i) for i in sys.argv[1].split(",")], sys.argv[2])
        raise SystemExit
    import imageio_ffmpeg
    parts = ["0,1,2", "3", "4", "5,6"]  # drawn at the same time, below-normal priority
    files = [SRC / f"part{i}.mp4" for i in range(len(parts))]
    ps = [subprocess.Popen([sys.executable, __file__, p, str(f)], creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS) for p, f in zip(parts, files)]
    if any([p.wait() for p in ps]):
        raise SystemExit("a part failed")
    (SRC / "list.txt").write_text("".join(f"file '{f.name}'\n" for f in files))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-i", str(SRC / "list.txt"), "-c", "copy",
                    "-movflags", "+faststart", str(OUT)], check=True)
    print(OUT, OUT.stat().st_size, "bytes")
