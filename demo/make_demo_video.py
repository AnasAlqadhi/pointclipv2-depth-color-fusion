"""Silent demo video with captions (about 3 minutes), made from the real saved outputs of demo/demo.py:
the terminal text in demo/out/*.txt is replayed line by line, then the picture in demo/out/*.png is shown.
Nothing is recomputed or invented here. The author speaks over it (see demo/RECORDING_GUIDE.md).

Run (needs Pillow + imageio-ffmpeg):  python demo/make_demo_video.py
Writes submission/Alqadhi_YZM5110_Practical_Demo_Silent.mp4 (not committed, too large for git).
"""
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission/Alqadhi_YZM5110_Practical_Demo_Silent.mp4"
W, H = 1920, 1080
BG, TEXT, MUTED, MAROON, GOLD, CREAM = "#F6F2EA", "#2B2521", "#7A6C5D", "#4D1C1C", "#D9A83A", "#F6F2EA"
TERM, TGREY, GREEN, RED = "#1E1E1E", "#D4D4D4", "#6FCF97", "#FF8A80"
FONTS = Path("C:/Windows/Fonts")


def font(size, bold=False, mono=False):
    return ImageFont.truetype(str(FONTS / ("consola.ttf" if mono else "arialbd.ttf" if bold else "arial.ttf")), size)


def wrap(d, s, f, width):
    lines, cur = [], ""
    for word in s.split():
        t = f"{cur} {word}".strip()
        if d.textlength(t, font=f) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = word
    return lines + [cur]


def page(title, caption):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((80, 45), title, font=font(56, True), fill=TEXT)
    f = font(38)
    for i, ln in enumerate(wrap(d, caption, f, W - 160)):
        d.text((80, 925 + i * 50), ln, font=f, fill=MAROON)
    return im, d


def picture(title, path, caption):
    im, _ = page(title, caption)
    p = Image.open(path).convert("RGB")
    k = min((W - 160) / p.width, 750 / p.height)
    p = p.resize((round(p.width * k), round(p.height * k)), Image.LANCZOS)
    im.paste(p, ((W - p.width) // 2, 145 + (750 - p.height) // 2))
    return im


def terminal(title, case, caption):
    """Frames (image, seconds): the command, then each printed line."""
    out = [ln for ln in (ROOT / f"demo/out/{case}.txt").read_text(encoding="utf-8").strip().splitlines()
           if not ln.startswith("saved")]
    out = [ln.split(" ms (")[0] + " ms" if " ms (" in ln else ln for ln in out]
    shown = [f"> python demo/demo.py --case {case}"]
    frames = []
    for ln in [None] + out:
        if ln is not None:
            shown.append(ln)
        if ln == "":
            continue
        im, d = page(title, caption)
        d.rectangle([80, 145, W - 80, 885], fill=TERM)
        d.text((W - 90, 850), "saved output of the real run, replayed", font=font(22), fill="#8A8A8A", anchor="ra")
        for i, t in enumerate(shown):
            col = GREEN if "RIGHT" in t else RED if "WRONG" in t else GOLD if t.startswith(">") else TGREY
            d.text((115, 175 + i * 46), t.replace("✓", ""), font=font(32, mono=True), fill=col)
        frames.append((im, 2.0 if ln is None else 1.1))
    frames[-1] = (frames[-1][0], 5.0)
    return frames


def dark(big, small, seconds):
    im = Image.new("RGB", (W, H), MAROON)
    d = ImageDraw.Draw(im)
    f = font(84, True)
    y = 300
    for ln in wrap(d, big, f, W - 240):
        d.text((120, y), ln, font=f, fill=CREAM)
        y += 105
    y += 40
    for ln in small:
        d.text((120, y), ln, font=font(40), fill=GOLD)
        y += 62
    return [(im, seconds)]


o = ROOT / "demo/out"
scenes = dark("Demo: depth or colour, which one should the robot trust?",
              ["Anas Alqadhi  ·  YZM5110 Multimodal Learning  ·  Practical project"], 7)
scenes += [(picture("How it works", ROOT / "report/figures/architecture.png",
                    "One coloured scan becomes depth pictures (shape) and colour pictures (appearance). Frozen CLIP "
                    "compares both with the class names. A small gate decides how much to trust each one."), 22)]
scenes += terminal("1. Typical case: a table, then a dark camera", "typical_then_low_light",
                   "Clean scan: the gate trusts colour. Dark camera: colour says “chair”, so the gate moves to depth.")
scenes += [(picture("1. Typical case: right both times", o / "typical_then_low_light.png",
                    "Trust in depth goes from 0.03 to 1.00 when the camera is dark. The answer stays “table”."), 20)]
scenes += terminal("2. Camera off: a bag", "colour_rescues_depth",
                   "With colour the answer is right. With the camera off, only depth is left, and it says “toilet”.")
scenes += [(picture("2. Camera off: depth alone is not enough", o / "colour_rescues_depth.png",
                    "Colour corrects the depth mistake. Without a camera the gate cannot invent the missing "
                    "information."), 18)]
scenes += terminal("3. Known failure: wrong colour", "conflict_failure",
                   "The shape is a box, but the colour comes from another object.")
scenes += [(picture("3. Known failure: the gate trusts the wrong colour", o / "conflict_failure.png",
                    "The wrong colour looks very confident (0.45), so the gate follows it and answers “bag”. "
                    "This problem is still open."), 20)]
scenes += [(picture("Results on 587 test objects, tested once", ROOT / "results/figures/fig_accuracy_by_condition.png",
                    "Clean scans: gate 38.0%, colour only 33.6%, depth only 25.0%. The gain over a gate that reads only "
                    "confidence is small: 1.1 points."), 22)]
scenes += dark("Thank you", ["Code, results and how to run it:",
                             "github.com/AnasAlqadhi/pointclipv2-depth-color-fusion"], 7)

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    rows = []
    for i, (im, sec) in enumerate(scenes):
        im.save(tmp / f"{i:03d}.png")
        rows += [f"file '{i:03d}.png'", f"duration {sec}"]
    rows.append(f"file '{len(scenes) - 1:03d}.png'")
    (tmp / "list.txt").write_text("\n".join(rows), encoding="utf-8")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i",
                    str(tmp / "list.txt"), "-vf", "fps=10,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "20", "-threads", "4", "-movflags", "+faststart", str(OUT)], check=True)
print(OUT, OUT.stat().st_size, "bytes,", round(sum(s for _, s in scenes)), "s")
