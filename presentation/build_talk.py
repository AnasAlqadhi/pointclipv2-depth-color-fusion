"""YZM5110 practical project talk (about 3.5 minutes, 8 slides).

Style follows the research-project talk (../../talk/): maroon, gold and cream, Arial, rounded cards,
with bigger text. Story: quick review of the research project -> what is new -> how it was tested ->
results -> demo -> new real-sensor check -> take-aways.
Every number comes from report/REPORT_DRAFT.md (results/test, results/pub, demo/out).

Run:  python presentation/build_talk.py   ->  presentation/Alqadhi_YZM5110_Practical_Talk.pptx
"""
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "Alqadhi_YZM5110_Practical_Talk.pptx"
DEMO_IMG = ROOT / "demo" / "out" / "typical_then_low_light.png"

FONT = "Arial"
BG, CARD, TEXT, MUTED, LINE = "F6F2EA", "FFFFFF", "2B2521", "7A6C5D", "E0D8CC"
SOFT, TINT, ROSE = "EFE9DF", "E6F0EF", "F6E7E4"
MAROON, GOLD, TEAL, CREAM, CREAM2 = "4D1C1C", "D9A83A", "176B6B", "F6F2EA", "E8DCCB"
DEPTH, COLOUR, GREY = "2E6DB4", "D9732B", "B9AD9E"
TOTAL = 8

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def rgb(h):
    return RGBColor.from_string(h)


def para_runs(p, runs, size, color, bold):
    for r in runs:
        if isinstance(r, str):
            r = (r, {})
        t, o = r
        run = p.add_run()
        run.text = t
        f = run.font
        f.name = o.get("font", FONT)
        f.size = Pt(o.get("size", size))
        f.bold = o.get("bold", bold)
        f.italic = o.get("italic", False)
        f.color.rgb = rgb(o.get("color", color))
        if o.get("spc"):
            run._r.get_or_add_rPr().set("spc", str(o["spc"]))


def fill_tf(tf, paras, size=18, color=TEXT, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
            space_after=0, line=None):
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, pr in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if space_after:
            p.space_after = Pt(space_after)
        if line:
            p.line_spacing = line
        para_runs(p, pr if isinstance(pr, list) else [pr], size, color, bold)


def text(s, x, y, w, h, paras, **kw):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    fill_tf(tb.text_frame, paras, **kw)
    return tb


def box(s, x, y, w, h, fill=CARD, border=LINE, bw=1.0, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.14):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = min(0.5, radius / min(w, h))
    if fill:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
    else:
        sh.fill.background()
    if border:
        sh.line.color.rgb = rgb(border)
        sh.line.width = Pt(bw)
    else:
        sh.line.fill.background()
    return sh


def label_box(s, x, y, w, h, paras, fill=CARD, border=LINE, bw=1.0, size=18, color=TEXT, bold=False,
              align=PP_ALIGN.CENTER, inset=0.12, **kw):
    sh = box(s, x, y, w, h, fill, border, bw, **kw)
    tf = sh.text_frame
    fill_tf(tf, paras, size=size, color=color, bold=bold, align=align, anchor=MSO_ANCHOR.MIDDLE)
    tf.margin_left = tf.margin_right = Inches(inset)
    return sh


def circle(s, x, y, d, label, fill=GOLD, color=MAROON, size=18):
    sh = box(s, x, y, d, d, fill, None, shape=MSO_SHAPE.OVAL)
    fill_tf(sh.text_frame, label, size=size, color=color, bold=True, align=PP_ALIGN.CENTER,
            anchor=MSO_ANCHOR.MIDDLE)
    return sh


def arrow(s, x1, y1, x2, y2, color=MUTED, width=2.25):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return c


def notes(s, sec, script):
    s.notes_slide.notes_text_frame.text = f"(about {sec} seconds)\n\n{script}"


def content(k, kicker, title):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(BG)
    text(s, 0.6, 0.45, 11.0, 0.35, [[(kicker.upper(), {"spc": 200})]], size=13, color=MAROON, bold=True)
    text(s, 0.6, 0.8, 12.1, 0.8, title, size=36, bold=True)
    text(s, 0.6, 7.0, 8.0, 0.3, "Anas Alqadhi  ·  YZM5110 Multimodal Learning  ·  Practical project",
         size=11, color=MUTED)
    text(s, 11.7, 7.0, 1.05, 0.3, f"{k} / {TOTAL}", size=11, color=MUTED, align=PP_ALIGN.RIGHT)
    return s


def dark():
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(MAROON)
    return s


def banner(s, label, body, y=6.05, h=0.78, col=MAROON):
    sh = box(s, 0.6, y, 12.15, h, CARD, GOLD, 1.25)
    fill_tf(sh.text_frame, [[(label + "  ", {"bold": True, "color": col}), body]], size=19,
            anchor=MSO_ANCHOR.MIDDLE)
    sh.text_frame.margin_left = sh.text_frame.margin_right = Inches(0.25)


# ---------------------------------------------------------------- 1. title
s = dark()
text(s, 0.8, 0.8, 7.0, 0.4, [[("YZM5110  ·  PRACTICAL PROJECT", {"spc": 200})]], size=16, color=GOLD, bold=True)
text(s, 0.8, 1.55, 6.9, 2.6, "Depth or colour: which one should the robot trust?", size=44, bold=True,
     color=CREAM, anchor=MSO_ANCHOR.MIDDLE, line=0.95)
text(s, 0.8, 4.3, 6.8, 0.9, "Reliability-aware fusion for zero-shot object recognition from coloured scans",
     size=20, color=CREAM2)
for i, chip in enumerate(["Builds on PointCLIP V2", "Depth + colour", "Frozen CLIP"]):
    w = [2.75, 1.95, 1.7][i]
    x = 0.8 + sum([2.75, 1.95, 1.7][:i]) + 0.2 * i
    label_box(s, x, 5.45, w, 0.45, chip, fill=MAROON, border=GOLD, bw=1.25, size=14, color=GOLD, bold=True,
              radius=0.22, inset=0.05)
text(s, 0.8, 6.45, 5.0, 0.45, "Anas Alqadhi", size=20, bold=True, color=CREAM)
# right: two branches into one decision
label_box(s, 8.3, 1.9, 2.5, 1.15, [[("Depth", {"bold": True, "size": 24, "color": DEPTH})],
                                   [("shape", {"size": 16, "color": MUTED})]], border=DEPTH, bw=2.5)
label_box(s, 8.3, 4.45, 2.5, 1.15, [[("Colour", {"bold": True, "size": 24, "color": COLOUR})],
                                    [("appearance", {"size": 16, "color": MUTED})]], border=COLOUR, bw=2.5)
arrow(s, 10.85, 2.5, 11.45, 3.3, GOLD, 3)
arrow(s, 10.85, 5.0, 11.45, 4.25, GOLD, 3)
circle(s, 11.4, 3.07, 1.4, "?", size=54)
text(s, 10.9, 5.85, 2.4, 0.4, "trust which, now?", size=16, color=CREAM2, align=PP_ALIGN.CENTER)
notes(s, 15, "Hello, I am Anas. In my research project I studied PointCLIP V2. In this practical project I "
      "build on it. A robot scanning an object has two kinds of evidence: depth, which is the shape, and "
      "colour. The question is which one it should trust, for this object, right now.")

# ---------------------------------------------------------------- 2. quick review
s = content(2, "Quick review: my research project", "Last time: depth alone breaks easily")
box(s, 0.6, 1.85, 7.05, 3.95)
text(s, 0.95, 2.1, 6.4, 0.45, "PointCLIP V2, which I reproduced", size=21, bold=True, color=MAROON)
steps = ["Scan of the object: 3D points",
         "Ten depth pictures from virtual cameras",
         "Frozen CLIP picks the class name, with no 3D training"]
for i, st in enumerate(steps):
    y = 2.85 + i * 0.95
    circle(s, 0.95, y, 0.6, str(i + 1), size=18)
    text(s, 1.8, y, 5.6, 0.6, st, size=20, anchor=MSO_ANCHOR.MIDDLE)
box(s, 7.95, 1.85, 4.8, 3.95)
text(s, 8.15, 2.05, 4.4, 1.2, "−9.16", size=66, bold=True, color=MAROON, align=PP_ALIGN.CENTER)
text(s, 8.25, 3.35, 4.2, 0.8, "points lost just by turning the object", size=19, align=PP_ALIGN.CENTER)
text(s, 8.25, 4.3, 4.2, 0.45, "63.6% facing forward → 54.5% at 300°", size=16, color=MUTED, align=PP_ALIGN.CENTER)
text(s, 8.25, 4.8, 4.2, 0.4, "2,468 test objects (ModelNet40)", size=14, color=MUTED, align=PP_ALIGN.CENTER)
banner(s, "Lesson:", "with geometry only, there is no fallback. This project adds colour as a second modality.")
notes(s, 25, "A quick review. PointCLIP V2 turns a 3D scan into ten depth pictures and lets a frozen CLIP model "
      "pick the class name, with no 3D training. I reproduced it, then I turned the objects, and it lost up to "
      "9 points. The lesson: with geometry only, there is nothing to fall back on when the scan is bad. So this "
      "time I added a second modality.")

# ---------------------------------------------------------------- 3. what is new
s = content(3, "What I built", "New: a colour branch and a tiny gate")
label_box(s, 0.6, 3.05, 2.1, 1.5, [[("Coloured scan", {"bold": True})], [("xyz + RGB", {"size": 15, "color": MUTED})]],
          size=19)
label_box(s, 3.15, 1.95, 2.75, 1.35, [[("Depth views", {"bold": True, "color": DEPTH})],
                                     [("PointCLIP V2, 10 views", {"size": 15, "color": MUTED})]],
          border=DEPTH, bw=2.25, size=19)
label_box(s, 3.15, 4.3, 2.75, 1.35, [[("Colour views", {"bold": True, "color": COLOUR})],
                                    [("same 10 viewpoints", {"size": 15, "color": MUTED})]],
          border=COLOUR, bw=2.25, size=19)
for y in (1.95, 4.3):
    label_box(s, 6.35, y, 1.9, 1.35, [[("CLIP", {"bold": True})], [("frozen", {"size": 15, "color": MUTED})]],
              fill=SOFT, border=GREY, size=19)
label_box(s, 8.7, 2.75, 2.35, 2.1, [[("Gate", {"bold": True, "size": 22, "color": TEAL})],
                                   [("737 weights", {"size": 16})],
                                   [("reads 21 reliability signals", {"size": 15, "color": MUTED})]],
          fill=TINT, border=TEAL, bw=2.25, size=19)
label_box(s, 11.45, 3.15, 1.3, 1.3, [[("Answer", {"bold": True})]], size=18)
for x, y in ((9.55, 2.48),):
    label_box(s, x, y, 0.85, 0.36, "NEW", fill=GOLD, border=None, size=12, color=MAROON, bold=True, radius=0.18,
              inset=0.02)
label_box(s, 3.85, 4.03, 0.85, 0.36, "NEW", fill=GOLD, border=None, size=12, color=MAROON, bold=True,
          radius=0.18, inset=0.02)
arrow(s, 2.75, 3.5, 3.1, 2.75)
arrow(s, 2.75, 4.1, 3.1, 4.85)
arrow(s, 5.95, 2.62, 6.3, 2.62, DEPTH)
arrow(s, 5.95, 4.97, 6.3, 4.97, COLOUR)
arrow(s, 8.3, 2.75, 8.65, 3.3, DEPTH)
arrow(s, 8.3, 4.95, 8.65, 4.35, COLOUR)
arrow(s, 11.1, 3.8, 11.4, 3.8, TEAL)
banner(s, "Answer =", "w · depth + (1 − w) · colour, a new w per object. Only the gate is trained.", col=TEAL)
notes(s, 40, "Here is what is new. From the same coloured scan I render colour pictures from exactly the same ten "
      "viewpoints as the depth pictures, so the two are pixel-aligned. Both go into the same frozen CLIP. Then "
      "a very small gate, only 737 weights, reads 21 signals about how reliable each branch looks right now: "
      "how confident it is, whether its ten views agree, whether the two branches agree, and how bright and "
      "colourful the input is. It outputs one weight per object. CLIP is never trained; only the gate is.")

# ---------------------------------------------------------------- 4. protocol
s = content(4, "How I tested it", "A fair test: choose, freeze, then test once")
cards = [("Choose on validation", "every setting picked on a scene-grouped validation split"),
         ("Freeze", "the design written down with file hashes (FREEZE.md) before any test"),
         ("Test once", "official ScanObjectNN test split: 587 real scans")]
for i, (h, b) in enumerate(cards):
    x = 0.6 + i * 4.15
    box(s, x, 1.85, 3.85, 2.2)
    circle(s, x + 0.3, 2.1, 0.62, str(i + 1), size=20)
    text(s, x + 1.1, 2.1, 2.6, 0.62, h, size=22, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.3, 2.95, 3.3, 1.2, b, size=17, color=TEXT)
    if i < 2:
        arrow(s, x + 3.88, 2.95, x + 4.12, 2.95, GOLD, 2.5)
box(s, 0.6, 4.3, 5.95, 1.6, TINT, None)
text(s, 0.9, 4.48, 5.4, 0.4, "5 failures seen in gate training", size=19, bold=True, color=TEAL)
text(s, 0.9, 4.98, 5.4, 0.8, "camera off · low light · depth noise · sparse scan · rotation", size=17)
box(s, 6.8, 4.3, 5.95, 1.6, ROSE, None)
text(s, 7.1, 4.48, 5.4, 0.4, "4 failures never seen", size=19, bold=True, color=MAROON)
text(s, 7.1, 4.98, 5.4, 0.8, "colour shift · occlusion · background clutter · conflicting colour", size=17)
text(s, 0.6, 6.1, 12.1, 0.7, "Compared with: each branch alone, averaging, a tuned fixed weight, QMF-style "
     "weighting, a confidence-only gate, and a shuffled-input control.", size=15, color=MUTED)
notes(s, 25, "To keep the test fair, every choice was made on a validation split. Then I froze the design in "
      "writing, with file hashes, and only then ran the official test split once: 587 real scans. I tested "
      "clean scans and nine failures. Five were seen when training the gate; four were never seen, including "
      "colour that comes from a different object.")

# ---------------------------------------------------------------- 5. results
s = content(5, "Results on 587 test scans", "The gate beats every fixed rule")
box(s, 0.6, 1.8, 7.35, 5.05)
cd = CategoryChartData()
cats = ["depth only", "colour only", "average", "fixed weight", "confidence-only gate", "our gate"]
vals = [25.0, 33.6, 29.8, 27.6, 36.9, 38.0]
cd.categories = cats
cd.add_series("Clean test accuracy (%)", vals, number_format="0.0")
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.8), Inches(1.95), Inches(6.95), Inches(4.75), cd)
ch = gf.chart
ch.font.name = FONT
ch.font.size = Pt(16)
ch.font.color.rgb = rgb(TEXT)
ch.has_legend = False
ch.has_title = True
ch.chart_title.text_frame.text = "Clean scans: accuracy (%)"
tp = ch.chart_title.text_frame.paragraphs[0]
tp.runs[0].font.size = Pt(17)
tp.runs[0].font.bold = True
tp.runs[0].font.color.rgb = rgb(MUTED)
plot = ch.plots[0]
plot.gap_width = 45
plot.vary_by_categories = False
plot.has_data_labels = True
dl = plot.data_labels
dl.number_format = "0.0"
dl.number_format_is_linked = False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size = Pt(16)
dl.font.bold = True
colours = [DEPTH, COLOUR, GREY, GREY, GREY, MAROON]
for i, pt in enumerate(plot.series[0].points):
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = rgb(colours[i])
ca = ch.category_axis
ca.reverse_order = True
ca.tick_labels.font.size = Pt(16)
ca.format.line.color.rgb = rgb(LINE)
ca.has_major_gridlines = False
va = ch.value_axis
va.minimum_scale, va.maximum_scale = 0, 45
va.has_major_gridlines = False
va.visible = False
box(s, 8.25, 1.8, 4.5, 2.6)
text(s, 8.5, 1.95, 4.0, 0.85, "+5.8 to +7.5", size=40, bold=True, color=MAROON)
text(s, 8.5, 2.85, 4.0, 0.95, "points over fixed fusion rules under failures, also the 4 never seen",
     size=17)
text(s, 8.5, 3.85, 4.0, 0.4, "95% bootstrap intervals all above zero", size=14, color=MUTED)
box(s, 8.25, 4.6, 4.5, 2.25, TINT, None)
text(s, 8.5, 4.8, 4.0, 0.45, "Honest limit", size=19, bold=True, color=TEAL)
text(s, 8.5, 5.3, 4.0, 1.0, "only about 1 point above a learned gate that reads confidence alone",
     size=17)
text(s, 8.5, 6.3, 4.0, 0.4, "Cost: 41 ms per object on a laptop GPU", size=14, color=MUTED)
notes(s, 40, "On clean test scans, depth alone gets 25 percent and colour alone 33.6. Simply averaging them is "
      "worse than colour alone, and a fixed weight is worse still. The gate reaches 38 percent, the only "
      "zero-shot method above the better single branch. Under failures it beats the fixed rules by about 6 to "
      "7.5 points, also on the four failures it never saw, and all intervals are above zero. To be honest: "
      "against a learned gate that only reads confidence, the gain is only about one point. It costs about "
      "41 milliseconds per object.")

# ---------------------------------------------------------------- 6. demo
s = content(6, "Demo", "Dark camera: the gate switches to depth")
h_img = 4.95
w_img = h_img * 1086 / 837
box(s, 0.6, 1.75, w_img + 0.3, h_img + 0.2)
pic = s.shapes.add_picture(str(DEMO_IMG), Inches(0.75), Inches(1.85), height=Inches(h_img))
pic.name = "demo: table, clean and low light"
x0 = 0.6 + w_img + 0.3 + 0.3
wc = 12.75 - x0
cases = [("TYPICAL", TEAL, CARD, "Table, clean scan", "depth weight 0.03 → trusts colour → table ✓"),
         ("DEGRADED", TEAL, CARD, "Same table, dark camera", "depth weight 1.00 → trusts depth → table ✓"),
         ("FAILURE", MAROON, ROSE, "Box with another object's colour",
          "depth weight 0.00 → wrong colour → \u201cbag\u201d ✗")]
for i, (tag, col, fill, h, b) in enumerate(cases):
    y = 1.75 + i * 1.75
    box(s, x0, y, wc, 1.55, fill, LINE if fill == CARD else None)
    text(s, x0 + 0.25, y + 0.15, wc - 0.5, 0.3, [[(tag, {"spc": 150})]], size=13, bold=True, color=col)
    text(s, x0 + 0.25, y + 0.45, wc - 0.5, 0.4, h, size=19, bold=True)
    text(s, x0 + 0.25, y + 0.9, wc - 0.5, 0.6, b, size=16)
notes(s, 35, "This is the demo. The same table: on a clean scan the gate trusts colour and the answer is right. "
      "When the camera is dark, it switches fully to depth and the answer stays right. And here is the known "
      "failure: if the colour belongs to another object, the gate trusts the wrong colour and says 'bag'. "
      "The demo reproduces the gate weights of the test run exactly.")

# ---------------------------------------------------------------- 7. new sensor
s = content(7, "New after the freeze: a real phone sensor", "On a new sensor, the gate fails silently")
text(s, 0.6, 1.62, 12.1, 0.45, "DTTD-Mobile: iPhone 14 Pro LiDAR  ·  2,180 objects  ·  18 classes (chance 5.6%)",
     size=17, color=MUTED)
stats = [("7.1%", DEPTH, "depth only: near chance, yet more confident than before"),
         ("19.1%", MAROON, "frozen gate: 11 points below colour alone (30.1%), with no warning"),
         ("86%", TEAL, "of objects get the same depth answer: the collapse is visible without labels")]
for i, (big, col, b) in enumerate(stats):
    x = 0.6 + i * 4.15
    box(s, x, 2.25, 3.85, 3.1)
    text(s, x + 0.2, 2.45, 3.45, 1.15, big, size=54, bold=True, color=col, align=PP_ALIGN.CENTER)
    text(s, x + 0.3, 3.75, 3.25, 1.8, b, size=18, align=PP_ALIGN.CENTER)
banner(s, "Fix:", "a label-free check falls back to colour: 30.1%. Retrained on the new sensor: 32.0%.",
       y=5.75, h=0.85, col=TEAL)
notes(s, 40, "After the freeze I tried a real phone sensor, DTTD-Mobile, recorded with an iPhone LiDAR. Here the "
      "depth branch collapses to near chance, 7 percent, but it becomes more confident, not less. So the frozen "
      "gate keeps trusting it and ends 11 points below colour alone, with no warning. The good news: the "
      "collapse is visible without labels, because depth gives the same answer for 86 percent of objects. A "
      "label-free check that falls back to colour recovers 30 percent, and retraining the gate on the new sensor "
      "gives 32.")

# ---------------------------------------------------------------- 8. take-aways
s = dark()
text(s, 0.8, 0.8, 7.0, 0.4, [[("TAKE-AWAYS", {"spc": 200})]], size=16, color=GOLD, bold=True)
points = ["Colour helps depth, but only if the robot decides per object which one to trust.",
          "A 737-weight gate does this: 38.0% against 33.6% for the best single branch, also under unseen failures.",
          "A gate tuned on one sensor can fail silently on another, so check it without labels before trusting it."]
for i, p in enumerate(points):
    y = 1.6 + i * 1.3
    circle(s, 0.8, y, 0.7, str(i + 1), size=20)
    text(s, 1.8, y - 0.1, 10.7, 0.95, p, size=23, color=CREAM, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.8, 5.55, 11.5, 0.7, "Thank you. Questions?", size=36, bold=True, color=GOLD)
text(s, 0.8, 6.4, 11.5, 0.4, "github.com/AnasAlqadhi/pointclipv2-depth-color-fusion", size=16, color=CREAM2)
notes(s, 20, "To sum up: colour helps depth, but only if the robot decides for each object which one to trust. "
      "A tiny gate does this and stays robust under failures it never saw. And a gate tuned on one sensor can "
      "fail silently on another, so it should be checked before it is trusted. Thank you. I am happy to take "
      "questions.")

prs.core_properties.author = "Anas Alqadhi"
prs.core_properties.title = "Depth or colour: which one should the robot trust?"
prs.save(OUT)
print(OUT, OUT.stat().st_size, "bytes,", len(prs.slides), "slides")
