"""YZM5110 practical project talk (about 6 minutes, 20 slides in 4 parts), mostly pictures and charts.

Written for listeners who may have forgotten the research project. Style follows the research-project talk
(../../talk/): maroon, gold and cream, Arial, rounded cards, a question slide before each part.
Parts: 1 the problem -> 2 what I did before (research project) -> 3 what is new -> 4 was it worth it.
Numbers: report/REPORT_DRAFT.md (results/test, results/pub, demo/out); part 2 from the research-project talk
(../../talk/build/build_deck.js, checked 19 Nov 2026). Pictures: presentation/assets/ -- chair_*, fail_* from
scripts/make_talk_figures.py (VALIDATION objects, no test data); old_* copied from ../../talk/build/assets/.
Go2 photo: HotNewsRomania, CC BY 3.0, Wikimedia Commons "Unitree Go2 of Salvamont front view.jpg".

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
ASSET = HERE / "assets"

FONT = "Arial"
BG, CARD, TEXT, MUTED, LINE = "F6F2EA", "FFFFFF", "2B2521", "7A6C5D", "E0D8CC"
SOFT, TINT, ROSE = "EFE9DF", "E6F0EF", "F6E7E4"
MAROON, GOLD, TEAL, CREAM, CREAM2 = "4D1C1C", "D9A83A", "176B6B", "F6F2EA", "E8DCCB"
DEPTH, COLOUR, GREY = "2E6DB4", "D9732B", "B9AD9E"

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


PARTS = ["What problem does a robot face?", "What did I do before?", "What is new?", "Was it worth it?"]
NUMBERED = []


def content(part, kicker, title):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(BG)
    text(s, 0.6, 0.45, 11.0, 0.35, [[(kicker.upper(), {"spc": 200})]], size=13, color=MAROON, bold=True)
    text(s, 0.6, 0.8, 11.3, 0.8, title, size=36, bold=True)
    ring = box(s, 12.1, 0.42, 0.62, 0.62, BG, GOLD, 2.25, shape=MSO_SHAPE.OVAL)
    fill_tf(ring.text_frame, str(part), size=16, color=MAROON, bold=True, align=PP_ALIGN.CENTER,
            anchor=MSO_ANCHOR.MIDDLE)
    text(s, 0.6, 7.0, 8.0, 0.3, "Anas Alqadhi  ·  YZM5110 Multimodal Learning  ·  Practical project",
         size=11, color=MUTED)
    NUMBERED.append(s)
    return s


def divider(k, sec, script):
    s = dark()
    circle(s, 0.8, 0.75, 0.7, str(k), size=18)
    text(s, 1.7, 0.85, 4.0, 0.5, f"Part {k} of 4", size=18, bold=True, color=GOLD)
    text(s, 0.8, 2.4, 11.5, 2.8, PARTS[k - 1], size=54, bold=True, color=CREAM, anchor=MSO_ANCHOR.MIDDLE)
    for i in range(4):
        box(s, 0.8 + i * 0.75, 6.4, 0.55, 0.12, GOLD if i < k else MAROON, GOLD if i >= k else None, 1,
            radius=0.06)
    notes(s, sec, script)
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




def pic(s, path, x, y, w=None, h=None, name=None):
    p = s.shapes.add_picture(str(path), Inches(x), Inches(y),
                             Inches(w) if w else None, Inches(h) if h else None)
    if name:
        p.name = name
    return p


def tile(s, path, x, y, d, border=LINE, bw=1.0):
    box(s, x, y, d, d, CARD, border, bw, radius=0.08)
    pic(s, path, x + 0.05, y + 0.05, d - 0.1, d - 0.1)


def bar_chart(s, x, y, w, h, cats, vals, colours, title, vmax):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series(title, vals, number_format="0.0")
    ch = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.font.name = FONT
    ch.font.size = Pt(17)
    ch.font.color.rgb = rgb(TEXT)
    ch.has_legend = False
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    r0 = ch.chart_title.text_frame.paragraphs[0].runs[0]
    r0.font.size, r0.font.bold, r0.font.color.rgb = Pt(17), True, rgb(MUTED)
    plot = ch.plots[0]
    plot.gap_width = 45
    plot.vary_by_categories = False
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = "0.0", False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.bold = Pt(18), True
    for i, pt in enumerate(plot.series[0].points):
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(colours[i])
    ca = ch.category_axis
    ca.reverse_order = True
    ca.tick_labels.font.size = Pt(17)
    ca.format.line.color.rgb = rgb(LINE)
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale = 0, vmax
    va.has_major_gridlines = False
    va.visible = False
    return ch


def weight_bar(s, x, y, w, h, wd):
    """Depth share (blue) and colour share (orange) of the gate's decision."""
    if wd > 0.005:
        box(s, x, y, max(w * wd, 0.06), h, DEPTH, None, shape=MSO_SHAPE.RECTANGLE)
    if wd < 0.995:
        box(s, x + w * wd, y, w * (1 - wd), h, COLOUR, None, shape=MSO_SHAPE.RECTANGLE)




# ================================================================ title
s = dark()
text(s, 0.8, 0.8, 7.0, 0.4, [[("YZM5110  ·  PRACTICAL PROJECT", {"spc": 200})]], size=16, color=GOLD, bold=True)
text(s, 0.8, 1.6, 6.9, 2.6, "Depth or colour: which one should the robot trust?", size=44, bold=True,
     color=CREAM, anchor=MSO_ANCHOR.MIDDLE, line=0.95)
text(s, 0.8, 4.45, 6.6, 0.9, "Reliability-aware fusion on top of PointCLIP V2", size=22, color=CREAM2)
text(s, 0.8, 6.3, 5.0, 0.45, "Anas Alqadhi", size=22, bold=True, color=CREAM)
tile(s, ASSET / "chair_depth_v0.png", 8.35, 1.25, 2.3, DEPTH, 3)
tile(s, ASSET / "chair_colour_v0.png", 8.35, 4.15, 2.3, COLOUR, 3)
text(s, 8.35, 3.62, 2.3, 0.4, "depth", size=18, bold=True, color=CREAM, align=PP_ALIGN.CENTER)
text(s, 8.35, 6.52, 2.3, 0.4, "colour", size=18, bold=True, color=CREAM, align=PP_ALIGN.CENTER)
arrow(s, 10.75, 2.6, 11.4, 3.35, GOLD, 3)
arrow(s, 10.75, 5.1, 11.4, 4.35, GOLD, 3)
circle(s, 11.35, 3.15, 1.4, "?", size=54)
notes(s, 12, "Hello, I am Anas. This is my practical project. It continues my research project, so I will start "
      "with a short reminder of the problem and of what I did last time, and then show what is new.")

# ================================================================ part 1: the problem
divider(1, 3, "Part one: what problem does a robot face?")

s = content(1, "The problem", "A robot must name the objects it scans")
ph = 3.3
pw = ph * 960 / 729
box(s, 0.6, 1.85, pw + 0.3, ph + 0.3)
pic(s, ASSET / "old_go2-front.jpg", 0.75, 2.0, pw, ph, name="Unitree Go2 robot")
text(s, 0.6, 5.55, pw + 0.3, 0.3, "Photo: Unitree Go2, HotNewsRomania, CC BY 3.0, via Wikimedia Commons", size=10,
     color=MUTED)
x2 = 0.6 + pw + 0.3 + 0.55
box(s, x2, 1.85, 3.2, ph + 0.3)
pic(s, ASSET / "chair_scan.png", x2 + 0.3, 2.0, 2.6, 2.6, name="coloured scan")
text(s, x2, 4.7, 3.2, 0.4, "3D scan: points + colour", size=17, bold=True, align=PP_ALIGN.CENTER)
x3 = x2 + 3.2 + 0.55
label_box(s, x3, 2.85, 12.75 - x3, 1.3, [[("“chair”", {"bold": True, "size": 34, "color": MAROON})]], fill=CARD,
          border=GOLD, bw=2.5)
text(s, x3, 4.3, 12.75 - x3, 0.4, "its name", size=17, bold=True, align=PP_ALIGN.CENTER)
arrow(s, 0.6 + pw + 0.35, 3.5, x2 - 0.05, 3.5, GOLD, 3)
arrow(s, x2 + 3.25, 3.5, x3 - 0.05, 3.5, GOLD, 3)
banner(s, "Zero-shot:", "it must also name objects it was never trained on, from a list of words.", y=6.0)
notes(s, 20, "A robot like this one has a 3D sensor. It scans an object and gets a cloud of 3D points, often "
      "with a colour for each point. Then it has to say what the object is. And we want it zero-shot: it "
      "should also name objects it was never trained on, just from a list of class names.")

s = content(1, "The problem", "Its two senses break in different ways")
cols = [("clean", "clean"), ("camera_off", "camera off"), ("low_light", "low light"),
        ("depth_noise", "depth noise"), ("dropout", "sparse scan"), ("yaw", "rotation"),
        ("colour_shift", "colour shift"), ("occlusion", "occlusion"), ("clutter", "clutter"),
        ("conflict", "wrong colour")]
X0, CW, D = 1.6, 1.115, 1.03
text(s, 0.6, 2.35, 0.95, 0.4, "depth", size=16, bold=True, color=DEPTH)
text(s, 0.6, 3.48, 0.95, 0.4, "colour", size=16, bold=True, color=COLOUR)
for i, (key, lab) in enumerate(cols):
    x = X0 + i * CW
    text(s, x, 1.6, D, 0.5, lab, size=13, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM)
    tile(s, ASSET / f"fail_{key}_depth.png", x, 2.15, D)
    tile(s, ASSET / f"fail_{key}_colour.png", x, 3.28, D)  # camera_off: same object, colour removed (grey)
box(s, 0.6, 4.6, 5.95, 1.15, TINT, None)
text(s, 0.85, 4.6, 5.5, 1.15, [[("Depth breaks ", {"bold": True, "color": DEPTH}),
                                ("when the scan is noisy, sparse or partly hidden", {})]], size=18,
     anchor=MSO_ANCHOR.MIDDLE)
box(s, 6.8, 4.6, 5.95, 1.15, ROSE, None)
text(s, 7.05, 4.6, 5.5, 1.15, [[("Colour breaks ", {"bold": True, "color": COLOUR}),
                                ("when the camera is dark, tinted, or sees another object", {})]], size=18,
     anchor=MSO_ANCHOR.MIDDLE)
banner(s, "The question:", "which one should the robot trust, for this object, right now?", y=6.0)
notes(s, 25, "Here is one real object under ten conditions: its depth picture on top and its colour picture "
      "below. If the camera is off there is no colour at all. A dark or tinted camera hurts colour but not depth. A noisy or sparse scan hurts depth. And "
      "sometimes the colour belongs to a different object. So the robot has two senses that break in different "
      "ways, and the question is which one to trust right now.")

# ================================================================ part 2: before
divider(2, 3, "Part two: what did I do before, in the research project?")

s = content(2, "My research project (November)", "How PointCLIP V2 names a 3D object")
box(s, 0.6, 1.85, 2.75, 3.4)
text(s, 0.6, 2.0, 2.75, 0.4, "1  3D points", size=18, bold=True, align=PP_ALIGN.CENTER)
pic(s, ASSET / "old_chair_turn.png", 0.85, 2.45, h=2.6, name="chair point cloud")
arrow(s, 3.4, 3.55, 3.75, 3.55, GOLD, 3)
box(s, 3.8, 1.85, 4.75, 3.4)
text(s, 3.8, 2.0, 4.75, 0.4, "2  ten depth pictures", size=18, bold=True, align=PP_ALIGN.CENTER)
for v in range(10):
    pic(s, ASSET / f"chair_depth_v{v}.png", 4.0 + (v % 5) * 0.88, 2.6 + (v // 5) * 0.95, 0.85, 0.85,
        name=f"depth view {v}")
text(s, 3.8, 4.6, 4.75, 0.4, "the same object from ten sides", size=15, color=MUTED, align=PP_ALIGN.CENTER)
arrow(s, 8.6, 3.55, 8.95, 3.55, GOLD, 3)
box(s, 9.0, 1.85, 3.75, 3.4)
text(s, 9.0, 2.0, 3.75, 0.4, "3  CLIP picks a sentence", size=18, bold=True, align=PP_ALIGN.CENTER)
for i, (sent, best) in enumerate([("a depth map of a chair", True), ("a depth map of a table", False),
                                  ("a depth map of a sofa", False)]):
    label_box(s, 9.25, 2.6 + i * 0.75, 3.25, 0.6, sent + ("  ✓" if best else ""),
              fill=TEAL if best else SOFT, border=None, size=15, color=CREAM if best else MUTED, bold=best,
              radius=0.12, inset=0.1)
for i, (big, small) in enumerate([("No 3D training", "CLIP stays frozen"),
                                  ("63.61%", "my copy, vs 64.22% in the paper")]):
    x = 0.6 + i * 6.2
    box(s, x, 5.55, 5.95, 1.2, CARD, GOLD, 1.25)
    text(s, x + 0.3, 5.55, 5.4, 1.2, [[(big + "   ", {"bold": True, "size": 24, "color": MAROON}),
                                       (small, {"size": 17})]], anchor=MSO_ANCHOR.MIDDLE)
notes(s, 25, "Last time I studied PointCLIP V2. It takes the 3D points, renders ten depth pictures from virtual "
      "cameras, and asks CLIP, a model trained on photos and captions, which sentence fits best, for example "
      "'a depth map of a chair'. There is no 3D training at all. I reproduced it: 63.61 percent, against 64.22 "
      "in the paper.")

s = content(2, "My research project (November)", "Then I turned the objects: −9 points")
box(s, 0.6, 1.85, 3.9, 4.95)
pic(s, ASSET / "old_chair_turn.png", 0.95, 2.05, h=3.55, name="chair turning")
text(s, 0.8, 5.85, 3.5, 0.8, "same objects, same model, only turned", size=16, color=MUTED,
     align=PP_ALIGN.CENTER)
box(s, 4.8, 1.85, 7.95, 4.95)
text(s, 5.1, 2.0, 4.0, 0.9, "−9.16 points", size=36, bold=True, color=MAROON)
text(s, 9.0, 2.15, 3.5, 0.6, "63.6% → 54.5%", size=20, color=MUTED, align=PP_ALIGN.RIGHT)
cd = CategoryChartData()
cd.categories = ["0°", "30°", "60°", "90°", "120°", "150°", "180°", "210°", "240°", "270°", "300°", "330°"]
cd.add_series("Accuracy (%)", [63.61, 55.71, 55.47, 59.97, 54.78, 55.96, 62.52, 55.43, 55.92, 59.48, 54.46, 56.04],
              number_format="0")
ch = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(5.0), Inches(2.85), Inches(7.55), Inches(3.8), cd).chart
ch.font.name, ch.font.size = FONT, Pt(15)
ch.font.color.rgb = rgb(MUTED)
ch.has_legend = False
ser = ch.plots[0].series[0]
ser.format.line.color.rgb = rgb(MAROON)
ser.format.line.width = Pt(3.5)
ser.smooth = False
ser.marker.style = 8
ser.marker.size = 9
ser.marker.format.fill.solid()
ser.marker.format.fill.fore_color.rgb = rgb(MAROON)
ser.marker.format.line.color.rgb = rgb(MAROON)
va = ch.value_axis
va.minimum_scale, va.maximum_scale, va.major_unit = 50, 66, 4
va.tick_labels.number_format, va.tick_labels.number_format_is_linked = '0"%"', False
va.major_gridlines.format.line.color.rgb = rgb(LINE)
va.format.line.fill.background()
ch.category_axis.format.line.color.rgb = rgb(LINE)
notes(s, 20, "Then I turned every object, in steps, and changed nothing else. Accuracy fell from 63.6 to 54.5 "
      "percent: more than 9 points lost, just by turning. A cheap fix, turning each object back first, made "
      "it stable, but it was a patch, not a full answer.")

s = content(2, "My research project (November)", "What was still missing")
gaps = [("old_chair-depth.png", "Only one sense", "depth only: when the scan is bad, there is no backup"),
        ("old_scene-benchmark.png", "Clean models", "the turning test used clean computer models, not real scans"),
        (None, "Tuned on the test set", "the released prompts were tuned on test labels")]
for i, (img, h, b) in enumerate(gaps):
    x = 0.6 + i * 4.15
    box(s, x, 1.85, 3.85, 3.85)
    if img:
        pic(s, ASSET / img, x + 0.95 if i == 0 else x + 0.7, 2.0, h=2.1 if i == 0 else None,
            w=None if i == 0 else 2.45, name=h)
    else:
        circle(s, x + 1.2, 2.15, 1.45, "!", fill=GOLD, color=MAROON, size=48)
    text(s, x + 0.25, 4.25, 3.35, 0.45, h, size=21, bold=True, color=MAROON, align=PP_ALIGN.CENTER)
    text(s, x + 0.25, 4.75, 3.35, 0.9, b, size=16, align=PP_ALIGN.CENTER)
banner(s, "My last slide said:", "“Next: real robot scans, and sentences chosen without the test set.”",
       y=6.0)
notes(s, 25, "So three things were still missing. First, only one sense: depth only, so when the scan is bad "
      "there is nothing to fall back on. Second, my turning test used clean computer models, not real scans. Third, the "
      "released prompts were tuned on the test labels, so the score can be too optimistic. My last slide said "
      "the next step was real scans and choices made without the test set. That is what this project does.")

# ================================================================ part 3: what is new
divider(3, 3, "Part three: what is new in this project?")

s = content(3, "The idea", "Use both senses, and trust the reliable one")
for i, (col, fill, head, items) in enumerate([
        (DEPTH, TINT, "Depth breaks", [("depth_noise", "depth", "noisy"), ("dropout", "depth", "sparse"),
                                       ("occlusion", "depth", "hidden")]),
        (COLOUR, ROSE, "Colour breaks", [("low_light", "colour", "dark"), ("colour_shift", "colour", "tinted"),
                                         ("conflict", "colour", "wrong object")])]):
    x = 0.6 + i * 6.2
    box(s, x, 1.85, 5.95, 3.65, CARD, col, 2.5)
    text(s, x + 0.3, 2.0, 5.3, 0.5, head, size=24, bold=True, color=col)
    for j, (key, kind, lab) in enumerate(items):
        tx = x + 0.3 + j * 1.85
        tile(s, ASSET / f"fail_{key}_{kind}.png", tx, 2.65, 1.65)
        text(s, tx, 4.4, 1.65, 0.4, lab, size=17, align=PP_ALIGN.CENTER)
banner(s, "So:", "they fail on different objects. Combine them, with a new weight for every object.", y=5.8,
       h=0.95)
notes(s, 25, "The idea of this project is simple. Depth breaks when the scan is noisy, sparse or hidden. Colour "
      "breaks when the camera is dark, tinted, or sees the wrong object. In my tests they fail on different "
      "objects. So the robot should use both, and decide for every single object how much to trust each one.")

s = content(3, "What I built", "New: a colour branch and a tiny gate")
pic(s, ASSET / "chair_scan.png", 0.55, 2.55, 2.3, 2.3, name="coloured scan")
text(s, 0.55, 4.95, 2.3, 0.4, "coloured scan", size=17, bold=True, align=PP_ALIGN.CENTER)
for row, (y, col, lab, kind) in enumerate([(1.95, DEPTH, "Depth  (PointCLIP V2, as before)", "depth"),
                                           (4.45, COLOUR, "Colour  (new)", "colour")]):
    box(s, 3.15, y, 3.95, 1.4, CARD, col, 2.5)
    for j, v in enumerate((0, 4, 5)):
        pic(s, ASSET / f"chair_{kind}_v{v}.png", 3.3 + j * 1.25, y + 0.1, 1.2, 1.2)
    text(s, 3.15, y - 0.42, 4.2, 0.38, lab, size=17, bold=True, color=col)
    label_box(s, 7.45, y, 1.5, 1.4, [[("CLIP", {"bold": True})], [("frozen", {"size": 15, "color": MUTED})]],
              fill=SOFT, border=GREY, size=20)
    arrow(s, 7.12, y + 0.7, 7.42, y + 0.7, col)
arrow(s, 2.85, 3.3, 3.1, 2.75)
arrow(s, 2.85, 4.4, 3.1, 5.1)
g = circle(s, 9.4, 2.85, 2.0, "", fill=TEAL)
fill_tf(g.text_frame, [[("Gate", {"bold": True, "size": 26, "color": CREAM})],
                       [("737 weights", {"size": 15, "color": CREAM})]], align=PP_ALIGN.CENTER,
        anchor=MSO_ANCHOR.MIDDLE)
label_box(s, 9.97, 2.6, 0.85, 0.36, "NEW", fill=GOLD, border=None, size=12, color=MAROON, bold=True, radius=0.18,
          inset=0.02)
arrow(s, 8.98, 2.65, 9.55, 3.3, DEPTH)
arrow(s, 8.98, 5.15, 9.55, 4.4, COLOUR)
arrow(s, 11.42, 3.85, 11.7, 3.85, TEAL)
label_box(s, 11.72, 3.45, 1.05, 0.8, [[("chair ✓", {"bold": True})]], fill=CARD, border=TEAL, bw=2, size=17,
          inset=0.03)
text(s, 0.6, 6.2, 12.15, 0.5, "The gate reads 21 reliability signals and gives each object its own weight. "
     "Only the gate is trained.", size=16, color=MUTED, align=PP_ALIGN.CENTER)
notes(s, 35, "Here is what I built. The depth branch is PointCLIP V2, as before. New: from the same scan I render "
      "colour pictures from exactly the same viewpoints, and send them to the same frozen CLIP. Then a very "
      "small gate, only 737 weights, reads 21 signals about how reliable each branch looks right now: how "
      "confident it is, whether its views agree, whether the two branches agree, and how bright the colours "
      "are. It gives each object its own weight. Only the gate is trained.")

s = content(3, "How I tested it", "A fair test on real scans")
steps = ["Choose on validation", "Freeze the design", "Test once: 587 scans"]
for i, st in enumerate(steps):
    x = 0.6 + i * 4.2
    box(s, x, 1.85, 3.85, 0.95, CARD, GOLD, 1.5, radius=0.2)
    circle(s, x + 0.2, 2.01, 0.62, str(i + 1), size=18)
    text(s, x + 0.95, 1.85, 2.85, 0.95, st, size=19, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    if i < 2:
        arrow(s, x + 3.88, 2.32, x + 4.17, 2.32, GOLD, 2.5)
dh = 12.15 * 605 / 2200
box(s, 0.6, 3.05, 12.15, dh + 0.1)
pic(s, ROOT / "results/figures/data_examples_rgb.png", 0.6, 3.1, 12.15, dh, name="real ScanObjectNN scans")
text(s, 0.6, 3.15 + dh + 0.05, 12.15, 0.4, "Real scans with their own colours (ScanObjectNN)  ·  9 failures, "
     "4 of them never seen in training", size=16, color=MUTED, align=PP_ALIGN.CENTER)
notes(s, 20, "To fix the third gap, the test is fair. Every choice was made on a validation split, the design "
      "was frozen in writing, and only then did I run the official test split once: 587 real scanned objects, "
      "like these, with their own colours. And I tested nine failures, four of which the gate never saw.")

s = content(3, "Results on 587 test scans", "The gate beats every fixed rule")
box(s, 0.6, 1.8, 7.35, 5.05)
bar_chart(s, 0.8, 1.95, 6.95, 4.75,
          ["depth only", "colour only", "average", "fixed weight", "confidence-only gate", "our gate"],
          [25.0, 33.6, 29.8, 27.6, 36.9, 38.0], [DEPTH, COLOUR, GREY, GREY, GREY, MAROON],
          "Clean scans: accuracy (%)", 45)
box(s, 8.25, 1.8, 4.5, 2.4)
text(s, 8.5, 2.0, 4.0, 0.9, "+5.8 to +7.5", size=40, bold=True, color=MAROON)
text(s, 8.5, 3.0, 4.0, 1.0, "points over fixed rules under failures, also unseen ones", size=18)
box(s, 8.25, 4.45, 4.5, 2.4, TINT, None)
text(s, 8.5, 4.65, 4.0, 0.9, "+1.1", size=44, bold=True, color=TEAL)
text(s, 8.5, 5.65, 4.0, 1.0, "over a confidence-only gate: small", size=18)
notes(s, 30, "On clean test scans, depth alone gets 25 percent and colour alone 33.6. Simply averaging them is "
      "worse than colour alone. The gate reaches 38 percent, the only zero-shot method above the better single "
      "branch. Under failures it beats the fixed rules by about 6 to 7.5 points, also on failures it never "
      "saw. To be honest: against a learned gate that only reads confidence, the gain is small, about one "
      "point.")

s = content(3, "Demo", "Dark camera: the gate switches to depth")
h_img = 4.95
w_img = h_img * 1086 / 837
box(s, 0.6, 1.75, w_img + 0.3, h_img + 0.2)
pic(s, DEMO_IMG, 0.75, 1.85, h=h_img, name="demo: table, clean and low light")
x0 = 0.6 + w_img + 0.3 + 0.3
wc = 12.75 - x0
for i, (h, wd, res, col, fill) in enumerate([("Clean", 0.03, "table ✓", TEAL, CARD),
                                             ("Dark camera", 1.00, "table ✓", TEAL, CARD),
                                             ("Wrong colour", 0.00, "bag ✗", MAROON, ROSE)]):
    y = 1.75 + i * 1.62
    box(s, x0, y, wc, 1.45, fill, LINE if fill == CARD else None)
    text(s, x0 + 0.25, y + 0.15, 2.8, 0.45, h, size=20, bold=True)
    text(s, x0 + wc - 1.65, y + 0.15, 1.4, 0.45, res, size=20, bold=True, color=col, align=PP_ALIGN.RIGHT)
    weight_bar(s, x0 + 0.25, y + 0.8, wc - 0.5, 0.36, wd)
ly = 1.75 + 3 * 1.62 + 0.02
box(s, x0 + 0.25, ly + 0.07, 0.22, 0.22, DEPTH, None, shape=MSO_SHAPE.RECTANGLE)
text(s, x0 + 0.55, ly, 1.8, 0.36, "trust depth", size=14, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
box(s, x0 + 2.3, ly + 0.07, 0.22, 0.22, COLOUR, None, shape=MSO_SHAPE.RECTANGLE)
text(s, x0 + 2.6, ly, 1.8, 0.36, "trust colour", size=14, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
notes(s, 30, "This is the demo. The bars show how much the gate trusts depth, in blue, and colour, in orange. "
      "On a clean scan of this table it trusts colour and is right. When the camera is dark, it switches fully "
      "to depth and stays right. And the known failure: if the colour belongs to another object, it trusts the "
      "wrong colour and says 'bag'.")

s = content(3, "New after the freeze: a real phone sensor", "On a phone sensor, the gate fails silently")
text(s, 0.6, 1.62, 11.3, 0.45, "DTTD-Mobile  ·  iPhone 14 Pro LiDAR  ·  2,180 objects  ·  18 classes",
     size=17, color=MUTED)
box(s, 0.6, 2.2, 8.0, 4.65)
bar_chart(s, 0.8, 2.3, 7.6, 4.45,
          ["depth only", "colour only", "frozen gate", "label-free check", "gate retrained"],
          [7.1, 30.1, 19.1, 30.1, 32.0], [DEPTH, COLOUR, MAROON, TEAL, TEAL], "Clean phone scans: accuracy (%)", 38)
box(s, 8.9, 2.2, 3.85, 2.2)
text(s, 9.1, 2.35, 3.45, 0.9, "−11.1 points", size=36, bold=True, color=MAROON)
text(s, 9.1, 3.3, 3.45, 1.0, "frozen gate vs colour, with no warning", size=17)
box(s, 8.9, 4.65, 3.85, 2.2, TINT, None)
text(s, 9.1, 4.8, 3.45, 0.9, "86%", size=40, bold=True, color=TEAL)
text(s, 9.1, 5.75, 3.45, 1.0, "same depth answer: visible without labels", size=17)
notes(s, 30, "After the freeze I also tried a real phone sensor, an iPhone LiDAR. Here depth collapses to near "
      "chance, 7 percent, but it becomes more confident, not less. So the frozen gate keeps trusting it and "
      "ends 11 points below colour alone, with no warning. The good news: the collapse is visible without "
      "labels, because depth gives the same answer for 86 percent of objects. A label-free check recovers 30 "
      "percent, and retraining the gate on the phone data gives 32.")

# ================================================================ part 4: worth it
divider(4, 3, "Part four: was the continued work worth it?")

s = content(4, "From last time to now", "Same real scans: 25.0% → 38.0%")
box(s, 0.6, 1.8, 7.9, 5.05)
cd = CategoryChartData()
cd.categories = ["clean", "turned", "seen failures", "never-seen failures"]
cd.add_series("PointCLIP V2 alone (depth)", [25.0, 25.3, 21.6, 21.5], number_format="0.0")
cd.add_series("with my colour branch + gate", [38.0, 37.7, 29.6, 29.9], number_format="0.0")
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.8), Inches(1.95), Inches(7.5), Inches(4.75),
                        cd).chart
ch.font.name, ch.font.size = FONT, Pt(16)
ch.font.color.rgb = rgb(TEXT)
ch.has_legend = True
ch.legend.include_in_layout = False
from pptx.enum.chart import XL_LEGEND_POSITION  # noqa: E402
ch.legend.position = XL_LEGEND_POSITION.TOP
ch.legend.font.size = Pt(15)
plot = ch.plots[0]
plot.gap_width, plot.overlap = 60, -10
plot.has_data_labels = True
plot.data_labels.number_format, plot.data_labels.number_format_is_linked = "0.0", False
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
plot.data_labels.font.size, plot.data_labels.font.bold = Pt(15), True
for ser, col in zip(plot.series, (DEPTH, MAROON)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = rgb(col)
ch.category_axis.tick_labels.font.size = Pt(16)
ch.category_axis.format.line.color.rgb = rgb(LINE)
va = ch.value_axis
va.minimum_scale, va.maximum_scale = 0, 45
va.has_major_gridlines = False
va.visible = False
box(s, 8.8, 1.8, 3.95, 2.4)
text(s, 9.05, 2.0, 3.5, 0.9, "+12.9", size=48, bold=True, color=MAROON)
text(s, 9.05, 3.05, 3.5, 1.0, "points on clean real scans (95% interval 10.1 to 15.9)", size=17)
box(s, 8.8, 4.45, 3.95, 2.4, TINT, None)
text(s, 9.05, 4.65, 3.5, 0.9, "37.7%", size=44, bold=True, color=TEAL)
text(s, 9.05, 5.65, 3.5, 1.0, "when turned: last time's weak spot, now 12.4 points higher", size=17)
notes(s, 25, "So, was it worth it? On the same real scans, PointCLIP V2 alone, the method I studied last time, "
      "gets 25 percent. With my colour branch and gate: 38 percent, almost 13 points more, and the interval is "
      "well above zero. When objects are turned, my weak spot last time, it is 37.7 against 25.3. And the gain "
      "stays under failures, including ones it never saw.")

s = content(4, "From last time to now", "What changed since last time")
rows = [("Depth only", "Depth + colour, weighted per object"),
        ("Mainly clean computer models", "Real scans + a real phone sensor"),
        ("Prompts tuned on the test set", "Choices on validation, test run once"),
        ("One failure: turning", "9 failures, 4 never seen")]
text(s, 0.6, 1.75, 4.9, 0.4, "LAST TIME", size=14, bold=True, color=MAROON, align=PP_ALIGN.CENTER)
text(s, 6.3, 1.75, 5.5, 0.4, "THIS PROJECT", size=14, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
for i, (a, b) in enumerate(rows):
    y = 2.15 + i * 1.05
    label_box(s, 0.6, y, 4.9, 0.92, a, fill=ROSE, border=None, size=19, color=TEXT, radius=0.16)
    arrow(s, 5.6, y + 0.46, 6.2, y + 0.46, GOLD, 3)
    label_box(s, 6.3, y, 5.5, 0.92, [[(b, {"bold": True})]], fill=TINT, border=None, size=19, radius=0.16)
    circle(s, 12.0, y + 0.13, 0.66, "✓", fill=TEAL, color=CREAM, size=20)
text(s, 0.6, 6.7 - 0.2, 12.15, 0.4, "Still open: a gate tuned on one sensor can fail on another.", size=16,
     color=MUTED, align=PP_ALIGN.CENTER)
notes(s, 20, "Here is the whole story on one slide. Last time: depth only, mainly clean models, prompts tuned on the "
      "test set, and one failure. This project: depth and colour weighted per object, real scans and a real "
      "phone sensor, every choice on validation with one test run, and nine failures. What is still open: a "
      "gate tuned on one sensor can fail on another.")

# ================================================================ take-aways
s = dark()
text(s, 0.8, 0.8, 7.0, 0.4, [[("TAKE-AWAYS", {"spc": 200})]], size=16, color=GOLD, bold=True)
points = ["Weigh depth and colour per object",
          "25.0% → 38.0% on the same real scans",
          "New sensor? Check before you trust"]
for i, p in enumerate(points):
    y = 1.65 + i * 1.15
    circle(s, 0.8, y, 0.75, str(i + 1), size=22)
    text(s, 1.85, y, 10.5, 0.75, p, size=30, bold=True, color=CREAM, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.8, 5.35, 11.5, 0.8, "Thank you. Questions?", size=40, bold=True, color=GOLD)
text(s, 0.8, 6.3, 11.5, 0.4, "github.com/AnasAlqadhi/pointclipv2-depth-color-fusion", size=18, color=CREAM2)
notes(s, 15, "To sum up: weigh depth and colour for each object; on the same real scans this takes PointCLIP V2 "
      "from 25 to 38 percent; and with a new sensor, check the gate before you trust it. Thank you. I am happy "
      "to take questions.")

N = len(prs.slides)
for i, sl in enumerate(prs.slides, 1):
    if sl in NUMBERED:
        text(sl, 11.7, 7.0, 1.05, 0.3, f"{i} / {N}", size=11, color=MUTED, align=PP_ALIGN.RIGHT)

prs.core_properties.author = "Anas Alqadhi"
prs.core_properties.title = "Depth or colour: which one should the robot trust?"
prs.save(OUT)
print(OUT, OUT.stat().st_size, "bytes,", N, "slides")
