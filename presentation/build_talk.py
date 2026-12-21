"""YZM5110 practical project talk (about 6 minutes, 19 slides in 4 parts), mostly pictures and charts.

Written for listeners who may have forgotten the research project. Colours and font (Arial) follow the
research-project talk (../../talk/); the layout is kept plain on purpose: big text, no shadows, no boxed
banners or badges, numbers and charts placed straight on the page. A question slide opens each part.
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


def box(s, x, y, w, h, fill=CARD, border=LINE, bw=1.0, shape=MSO_SHAPE.RECTANGLE, radius=0.06):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    st = sh._element.find(qn("p:style"))  # drop the theme style: no shadow, no template look
    if st is not None:
        sh._element.remove(st)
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


def content(title):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(BG)
    text(s, 0.6, 0.45, 12.1, 0.9, title, size=40, bold=True)
    NUMBERED.append(s)
    return s


def dark():
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(MAROON)
    return s


def divider(k, sec, script):
    s = dark()
    text(s, 0.8, 0.8, 6.0, 0.5, f"Part {k} of 4", size=22, bold=True, color=GOLD)
    text(s, 0.8, 2.2, 11.7, 3.0, PARTS[k - 1], size=60, bold=True, color=CREAM, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, sec, script)
    return s


def line(s, x, y, w, color=LINE, width=1.25):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x), Inches(y), Inches(x + w), Inches(y))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)


def stat(s, x, y, w, big, small, col=MAROON, size=52):
    text(s, x, y, w, 0.95, big, size=size, bold=True, color=col)
    text(s, x, y + 1.0, w, 1.0, small, size=20)


def pic(s, path, x, y, w=None, h=None, name=None):
    p = s.shapes.add_picture(str(path), Inches(x), Inches(y),
                             Inches(w) if w else None, Inches(h) if h else None)
    if name:
        p.name = name
    return p


def framed(s, path, x, y, w, h, name=None):
    box(s, x, y, w, h, CARD, LINE, 1.0)
    pic(s, path, x + 0.08, y + 0.08, w - 0.16, h - 0.16, name=name)


def tile(s, path, x, y, d, border=LINE, bw=1.0):
    box(s, x, y, d, d, CARD, border, bw)
    pic(s, path, x + 0.05, y + 0.05, d - 0.1, d - 0.1)


def bar_chart(s, x, y, w, h, cats, vals, colours, title, vmax):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series(title, vals, number_format="0.0")
    ch = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.font.name = FONT
    ch.font.size = Pt(19)
    ch.font.color.rgb = rgb(TEXT)
    ch.has_legend = False
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    r0 = ch.chart_title.text_frame.paragraphs[0].runs[0]
    r0.font.size, r0.font.bold, r0.font.color.rgb = Pt(18), False, rgb(MUTED)
    plot = ch.plots[0]
    plot.gap_width = 40
    plot.vary_by_categories = False
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = "0.0", False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.bold = Pt(20), True
    for i, pt in enumerate(plot.series[0].points):
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(colours[i])
    ca = ch.category_axis
    ca.reverse_order = True
    ca.tick_labels.font.size = Pt(19)
    ca.format.line.color.rgb = rgb(GREY)
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale = 0, vmax
    va.has_major_gridlines = False
    va.visible = False
    return ch


def weight_bar(s, x, y, w, h, wd):
    """Depth share (blue) and colour share (orange) of the gate's decision."""
    if wd > 0.005:
        box(s, x, y, max(w * wd, 0.06), h, DEPTH, None)
    if wd < 0.995:
        box(s, x + w * wd, y, w * (1 - wd), h, COLOUR, None)


# ================================================================ title
s = dark()
text(s, 0.8, 0.8, 7.0, 0.45, "YZM5110 Multimodal Learning  ·  Practical project", size=20, color=GOLD, bold=True)
text(s, 0.8, 1.5, 7.0, 2.9, "Depth or colour: which one should the robot trust?", size=48, bold=True,
     color=CREAM, anchor=MSO_ANCHOR.MIDDLE, line=0.95)
text(s, 0.8, 4.6, 7.3, 0.9, "Reliability-aware fusion on top of PointCLIP V2", size=24, color=CREAM2)
text(s, 0.8, 6.3, 5.0, 0.5, "Anas Alqadhi", size=24, bold=True, color=CREAM)
tile(s, ASSET / "chair_depth_v0.png", 8.35, 1.2, 2.3, DEPTH, 3)
tile(s, ASSET / "chair_colour_v0.png", 8.35, 4.1, 2.3, COLOUR, 3)
text(s, 8.35, 3.57, 2.3, 0.45, "depth", size=20, bold=True, color=CREAM, align=PP_ALIGN.CENTER)
text(s, 8.35, 6.47, 2.3, 0.45, "colour", size=20, bold=True, color=CREAM, align=PP_ALIGN.CENTER)
arrow(s, 10.8, 2.6, 11.45, 3.35, GOLD, 3)
arrow(s, 10.8, 5.1, 11.45, 4.35, GOLD, 3)
text(s, 11.4, 3.0, 1.5, 1.7, "?", size=110, bold=True, color=GOLD, align=PP_ALIGN.CENTER,
     anchor=MSO_ANCHOR.MIDDLE)
notes(s, 12, "Hello, I am Anas. This is my practical project. It continues my research project, so I will start "
      "with a short reminder of the problem and of what I did last time, and then show what is new.")

# ================================================================ part 1: the problem
divider(1, 3, "Part one: what problem does a robot face?")

s = content("A robot must name the objects it scans")
ph = 3.6
pw = ph * 960 / 729
framed(s, ASSET / "old_go2-front.jpg", 0.6, 1.75, pw + 0.16, ph + 0.16, name="Unitree Go2 robot")
text(s, 0.6, 1.75 + ph + 0.25, pw + 0.2, 0.3, "Photo: Unitree Go2, HotNewsRomania, CC BY 3.0, via Wikimedia Commons",
     size=12, color=MUTED)
pic(s, ASSET / "chair_scan.png", 6.05, 1.85, 2.9, 2.9, name="coloured scan")
text(s, 5.75, 4.85, 3.5, 0.5, "3D scan: points + colour", size=20, bold=True, align=PP_ALIGN.CENTER)
text(s, 9.55, 2.65, 3.2, 1.0, "“chair”", size=54, bold=True, color=MAROON, align=PP_ALIGN.CENTER)
text(s, 9.55, 3.7, 3.2, 0.5, "its name", size=20, bold=True, align=PP_ALIGN.CENTER)
arrow(s, 5.55, 3.4, 5.95, 3.4, GOLD, 3.5)
arrow(s, 9.1, 3.3, 9.55, 3.3, GOLD, 3.5)
text(s, 0.6, 6.15, 12.15, 0.6, "It must also name objects it was never trained on: zero-shot.", size=26)
notes(s, 20, "A robot like this one has a 3D sensor. It scans an object and gets a cloud of 3D points, often "
      "with a colour for each point. Then it has to say what the object is. And we want it zero-shot: it "
      "should also name objects it was never trained on, just from a list of class names.")

s = content("Its two senses break in different ways")
cols = [("clean", "clean"), ("camera_off", "camera off"), ("low_light", "low light"),
        ("depth_noise", "depth noise"), ("dropout", "sparse"), ("yaw", "turned"),
        ("colour_shift", "tinted"), ("occlusion", "hidden"), ("clutter", "clutter"),
        ("conflict", "wrong colour")]
X0, CW, D = 1.75, 1.1, 1.02
text(s, 0.6, 2.25, 1.1, 0.5, "depth", size=20, bold=True, color=DEPTH)
text(s, 0.6, 3.37, 1.1, 0.5, "colour", size=20, bold=True, color=COLOUR)
for i, (key, lab) in enumerate(cols):
    x = X0 + i * CW
    text(s, x - 0.04, 1.4, D + 0.08, 0.6, lab, size=15, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.BOTTOM)
    tile(s, ASSET / f"fail_{key}_depth.png", x, 2.05, D)
    tile(s, ASSET / f"fail_{key}_colour.png", x, 3.17, D)
text(s, 0.6, 4.55, 5.9, 1.0, [[("Depth breaks ", {"bold": True, "color": DEPTH}),
                               "when the scan is noisy, sparse or partly hidden."]], size=22)
text(s, 6.85, 4.55, 5.9, 1.0, [[("Colour breaks ", {"bold": True, "color": COLOUR}),
                                "when the camera is dark, tinted, or sees another object."]], size=22)
text(s, 0.6, 6.05, 12.15, 0.6, "So which one should the robot trust, for this object, right now?", size=26,
     bold=True, color=MAROON)
notes(s, 25, "Here is one real object under ten conditions: its depth picture on top and its colour picture "
      "below. If the camera is off there is no colour at all. A dark or tinted camera hurts colour but not depth. "
      "A noisy or sparse scan hurts depth. And sometimes the colour belongs to a different object. So the robot "
      "has two senses that break in different ways, and the question is which one to trust right now.")

# ================================================================ part 2: before
divider(2, 3, "Part two: what did I do before, in the research project?")

s = content("How PointCLIP V2 names a 3D object")
text(s, 0.6, 1.6, 2.9, 0.5, "1. 3D points", size=22, bold=True)
pic(s, ASSET / "old_chair_turn.png", 0.75, 2.2, h=2.7, name="chair point cloud")
arrow(s, 3.35, 3.55, 3.75, 3.55, GOLD, 3.5)
text(s, 3.95, 1.6, 4.6, 0.5, "2. Ten depth pictures", size=22, bold=True)
for v in range(10):
    pic(s, ASSET / f"chair_depth_v{v}.png", 3.95 + (v % 5) * 0.9, 2.25 + (v // 5) * 0.97, 0.86, 0.86,
        name=f"depth view {v}")
text(s, 3.95, 4.3, 4.5, 0.4, "one object, seen from ten sides", size=16, color=MUTED)
arrow(s, 8.55, 3.55, 8.95, 3.55, GOLD, 3.5)
text(s, 9.15, 1.6, 3.6, 0.5, "3. CLIP picks a sentence", size=22, bold=True)
for i, (sent, best) in enumerate([("a depth map of a chair  ✓", True), ("a depth map of a table", False),
                                  ("a depth map of a sofa", False)]):
    if best:
        label_box(s, 9.15, 2.3, 3.6, 0.62, sent, fill=TEAL, border=None, size=17, color=CREAM, bold=True,
                  align=PP_ALIGN.LEFT, inset=0.15)
    else:
        text(s, 9.3, 2.35 + i * 0.7, 3.4, 0.6, sent, size=17, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
line(s, 0.6, 5.25, 12.15)
stat(s, 0.6, 5.4, 5.5, "No 3D training", "CLIP was trained on photos and stays frozen.", size=34)
stat(s, 6.85, 5.4, 5.9, "63.61%", "my copy  ·  64.22% in the paper", size=34)
notes(s, 25, "Last time I studied PointCLIP V2. It takes the 3D points, renders ten depth pictures from virtual "
      "cameras, and asks CLIP, a model trained on photos and captions, which sentence fits best, for example "
      "'a depth map of a chair'. There is no 3D training at all. I reproduced it: 63.61 percent, against 64.22 "
      "in the paper.")

s = content("Then I turned the objects: −9 points")
pic(s, ASSET / "old_chair_turn.png", 0.6, 1.75, h=3.9, name="chair turning")
text(s, 0.6, 5.85, 3.6, 0.8, "same objects, same model, only turned", size=18, color=MUTED)
text(s, 4.9, 1.55, 4.2, 1.0, "−9.16 points", size=44, bold=True, color=MAROON)
text(s, 9.1, 1.75, 3.65, 0.7, "63.6% → 54.5%", size=24, color=MUTED, align=PP_ALIGN.RIGHT)
cd = CategoryChartData()
cd.categories = ["0°", "30°", "60°", "90°", "120°", "150°", "180°", "210°", "240°", "270°", "300°", "330°"]
cd.add_series("Accuracy (%)", [63.61, 55.71, 55.47, 59.97, 54.78, 55.96, 62.52, 55.43, 55.92, 59.48, 54.46, 56.04],
              number_format="0")
ch = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(4.75), Inches(2.6), Inches(8.0), Inches(4.2), cd).chart
ch.font.name, ch.font.size = FONT, Pt(17)
ch.font.color.rgb = rgb(MUTED)
ch.has_legend = False
ch.has_title = False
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
ch.category_axis.format.line.color.rgb = rgb(GREY)
notes(s, 20, "Then I turned every object, in steps, and changed nothing else. Accuracy fell from 63.6 to 54.5 "
      "percent: more than 9 points lost, just by turning. A cheap fix, turning each object back first, made "
      "it stable, but it was a patch, not a full answer.")

s = content("What was still missing")
cols3 = [("Only one sense", "Depth only: when the scan is bad, there is nothing to fall back on."),
         ("Clean models", "The turning test used clean computer models, not real scans."),
         ("Tuned on the test set", "The released sentences were tuned on test labels. With plain ones: 32.50%.")]
for i, (h, b) in enumerate(cols3):
    x = 0.6 + i * 4.2
    if i == 0:
        pic(s, ASSET / "old_chair-depth.png", x + 1.1, 1.65, h=2.4, name=h)
    elif i == 1:
        pic(s, ASSET / "old_scene-benchmark.png", x + 0.75, 1.6, w=2.5, name=h)
    else:
        text(s, x, 2.2, 3.9, 1.3, "32.50%", size=60, bold=True, color=GOLD, align=PP_ALIGN.CENTER)
    text(s, x, 4.3, 3.9, 0.55, h, size=26, bold=True, color=MAROON, align=PP_ALIGN.CENTER)
    text(s, x + 0.1, 4.9, 3.7, 1.1, b, size=19, align=PP_ALIGN.CENTER)
text(s, 0.6, 6.25, 12.15, 0.6, "My last slide said: “Next: real robot scans, and sentences chosen without the "
     "test set.”", size=22, color=MUTED)
notes(s, 25, "So three things were still missing. First, only one sense: depth only, so when the scan is bad "
      "there is nothing to fall back on. Second, my turning test used clean computer models, not real scans. "
      "Third, the released sentences were tuned on the test labels; with plain sentences my copy scored only "
      "32.5 percent. My last slide said the next step was real scans and choices made without the test set. "
      "That is what this project does.")

# ================================================================ part 3: what is new
divider(3, 3, "Part three: what is new in this project?")

s = content("Use both senses, trust the one that works")
for i, (col, head, items) in enumerate([
        (DEPTH, "Depth breaks", [("depth_noise", "depth", "noisy"), ("dropout", "depth", "sparse"),
                                 ("occlusion", "depth", "hidden")]),
        (COLOUR, "Colour breaks", [("low_light", "colour", "dark"), ("colour_shift", "colour", "tinted"),
                                   ("conflict", "colour", "wrong object")])]):
    x = 0.6 + i * 6.35
    text(s, x, 1.6, 5.8, 0.6, head, size=28, bold=True, color=col)
    for j, (key, kind, lab) in enumerate(items):
        tx = x + j * 1.95
        tile(s, ASSET / f"fail_{key}_{kind}.png", tx, 2.35, 1.75, col, 2)
        text(s, tx, 4.2, 1.75, 0.5, lab, size=20, align=PP_ALIGN.CENTER)
text(s, 0.6, 5.35, 12.15, 1.2, "They fail on different objects. So the robot should use both, and choose a "
     "new weight for every single object.", size=26, bold=True, color=MAROON)
notes(s, 25, "The idea of this project is simple. Depth breaks when the scan is noisy, sparse or hidden. Colour "
      "breaks when the camera is dark, tinted, or sees the wrong object. In my tests they fail on different "
      "objects. So the robot should use both, and decide for every single object how much to trust each one.")

s = content("What I built: a colour branch and a small gate")
pic(s, ASSET / "chair_scan.png", 0.5, 2.55, 2.3, 2.3, name="coloured scan")
text(s, 0.4, 4.95, 2.5, 0.5, "coloured scan", size=19, bold=True, align=PP_ALIGN.CENTER)
for row, (y, col, lab, kind) in enumerate([(2.0, DEPTH, "Depth: PointCLIP V2, as before", "depth"),
                                           (4.5, COLOUR, "Colour: new", "colour")]):
    box(s, 3.15, y, 3.95, 1.4, CARD, col, 2.5)
    for j, v in enumerate((0, 4, 5)):
        pic(s, ASSET / f"chair_{kind}_v{v}.png", 3.3 + j * 1.25, y + 0.1, 1.2, 1.2)
    text(s, 3.15, y - 0.5, 4.6, 0.45, lab, size=19, bold=True, color=col)
    label_box(s, 7.45, y, 1.5, 1.4, [[("CLIP", {"bold": True})], [("frozen", {"size": 16, "color": MUTED})]],
              fill=SOFT, border=None, size=22)
    arrow(s, 7.12, y + 0.7, 7.42, y + 0.7, col)
arrow(s, 2.85, 3.3, 3.1, 2.75)
arrow(s, 2.85, 4.4, 3.1, 5.1)
g = box(s, 9.4, 2.85, 2.0, 2.0, TEAL, None, shape=MSO_SHAPE.OVAL)
fill_tf(g.text_frame, [[("Gate", {"bold": True, "size": 28, "color": CREAM})],
                       [("737 weights", {"size": 17, "color": CREAM})]], align=PP_ALIGN.CENTER,
        anchor=MSO_ANCHOR.MIDDLE)
arrow(s, 8.98, 2.7, 9.55, 3.3, DEPTH)
arrow(s, 8.98, 5.2, 9.55, 4.4, COLOUR)
arrow(s, 11.42, 3.85, 11.72, 3.85, TEAL)
text(s, 11.75, 3.55, 1.1, 0.6, "chair", size=22, bold=True, color=TEAL)
text(s, 0.6, 6.2, 12.15, 0.6, "The gate reads 21 reliability signals and gives each object its own weight. "
     "Only the gate is trained.", size=19, color=MUTED)
notes(s, 35, "Here is what I built. The depth branch is PointCLIP V2, as before. New: from the same scan I render "
      "colour pictures from exactly the same viewpoints, and send them to the same frozen CLIP. Then a very "
      "small gate, only 737 weights, reads 21 signals about how reliable each branch looks right now: how "
      "confident it is, whether its views agree, whether the two branches agree, and how bright the colours "
      "are. It gives each object its own weight. Only the gate is trained.")

s = content("A fair test on real scans")
for i, (x, w, st) in enumerate([(0.6, 3.8, "Choose on validation"), (4.85, 3.4, "Freeze the design"),
                                 (8.7, 4.05, "Test once: 587 scans")]):
    text(s, x, 1.6, w, 0.7, [[(f"{i + 1}  ", {"color": GOLD, "size": 30}), st]], size=22, bold=True,
         anchor=MSO_ANCHOR.MIDDLE)
    if i < 2:
        arrow(s, x + w - 0.05, 1.95, x + w + 0.2, 1.95, GOLD, 3)
dh = 12.15 * 605 / 2200
framed(s, ROOT / "results/figures/data_examples_rgb.png", 0.6, 2.6, 12.15, dh + 0.16, name="real scans")
text(s, 0.6, 2.85 + dh, 12.15, 0.5, "Real scans with their own colours (ScanObjectNN)  ·  9 failures, "
     "4 of them never seen in training", size=19, color=MUTED)
notes(s, 20, "To fix the third gap, the test is fair. Every choice was made on a validation split, the design "
      "was frozen in writing, and only then did I run the official test split once: 587 real scanned objects, "
      "like these, with their own colours. And I tested nine failures, four of which the gate never saw.")

s = content("The gate beats every fixed rule")
bar_chart(s, 0.4, 1.5, 7.7, 5.3,
          ["depth only", "colour only", "average", "fixed weight", "confidence-only gate", "our gate"],
          [25.0, 33.6, 29.8, 27.6, 36.9, 38.0], [DEPTH, COLOUR, GREY, GREY, GREY, MAROON],
          "Accuracy on 587 clean test scans (%)", 45)
stat(s, 8.6, 1.9, 4.15, "+5.8 to +7.5", "points over the fixed rules under failures, also unseen ones", size=42)
line(s, 8.6, 4.25, 4.15)
stat(s, 8.6, 4.5, 4.15, "+1.1", "over a gate that reads only confidence: small", col=TEAL)
notes(s, 30, "On clean test scans, depth alone gets 25 percent and colour alone 33.6. Simply averaging them is "
      "worse than colour alone. The gate reaches 38 percent, the only zero-shot method above the better single "
      "branch. Under failures it beats the fixed rules by about 6 to 7.5 points, also on failures it never "
      "saw. To be honest: against a learned gate that only reads confidence, the gain is small, about one "
      "point.")

s = content("Demo: in the dark, the gate switches to depth")
h_img = 5.0
w_img = h_img * 1086 / 837
framed(s, DEMO_IMG, 0.6, 1.65, w_img + 0.16, h_img + 0.16, name="demo: table, clean and low light")
x0 = 0.6 + w_img + 0.16 + 0.45
wc = 12.75 - x0
for i, (h, wd, res, col) in enumerate([("Clean", 0.03, "table ✓", TEAL), ("Dark camera", 1.00, "table ✓", TEAL),
                                       ("Wrong colour", 0.00, "bag ✗", MAROON)]):
    y = 1.7 + i * 1.6
    text(s, x0, y, 2.9, 0.5, h, size=22, bold=True)
    text(s, x0 + wc - 1.8, y, 1.8, 0.5, res, size=22, bold=True, color=col, align=PP_ALIGN.RIGHT)
    weight_bar(s, x0, y + 0.65, wc, 0.38, wd)
ly = 1.7 + 3 * 1.6 + 0.05
box(s, x0, ly + 0.09, 0.24, 0.24, DEPTH, None)
text(s, x0 + 0.33, ly, 1.9, 0.42, "trust depth", size=16, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
box(s, x0 + 2.1, ly + 0.09, 0.24, 0.24, COLOUR, None)
text(s, x0 + 2.43, ly, 1.9, 0.42, "trust colour", size=16, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
notes(s, 30, "This is the demo. The bars show how much the gate trusts depth, in blue, and colour, in orange. "
      "On a clean scan of this table it trusts colour and is right. When the camera is dark, it switches fully "
      "to depth and stays right. And the known failure: if the colour belongs to another object, it trusts the "
      "wrong colour and says 'bag'.")

s = content("On a phone sensor, the gate fails silently")
text(s, 0.6, 1.35, 12.1, 0.5, "After the freeze: DTTD-Mobile  ·  iPhone 14 Pro LiDAR  ·  2,180 objects  ·  "
     "18 classes", size=19, color=MUTED)
bar_chart(s, 0.4, 2.0, 8.2, 4.85,
          ["depth only", "colour only", "frozen gate", "label-free check", "gate retrained"],
          [7.1, 30.1, 19.1, 30.1, 32.0], [DEPTH, COLOUR, MAROON, TEAL, TEAL], "Accuracy on clean phone scans (%)",
          38)
stat(s, 9.0, 2.2, 3.75, "−11.1 points", "frozen gate vs colour alone, with no warning", size=42)
line(s, 9.0, 4.4, 3.75)
stat(s, 9.0, 4.6, 3.75, "86%", "of objects get the same depth answer: visible without labels", col=TEAL)
notes(s, 30, "After the freeze I also tried a real phone sensor, an iPhone LiDAR. Here depth collapses to near "
      "chance, 7 percent, but it becomes more confident, not less. So the frozen gate keeps trusting it and "
      "ends 11 points below colour alone, with no warning. The good news: the collapse is visible without "
      "labels, because depth gives the same answer for 86 percent of objects. A label-free check recovers 30 "
      "percent, and retraining the gate on the phone data gives 32.")

# ================================================================ part 4: worth it
divider(4, 3, "Part four: was the continued work worth it?")

s = content("Same real scans: 25.0% → 38.0%")
cd = CategoryChartData()
cd.categories = ["clean", "turned", "seen failures", "never-seen failures"]
cd.add_series("PointCLIP V2 alone (depth)", [25.0, 25.3, 21.6, 21.5], number_format="0.0")
cd.add_series("with my colour branch + gate", [38.0, 37.7, 29.6, 29.9], number_format="0.0")
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.4), Inches(1.5), Inches(8.2), Inches(5.35),
                        cd).chart
ch.font.name, ch.font.size = FONT, Pt(18)
ch.font.color.rgb = rgb(TEXT)
ch.has_legend = True
ch.legend.include_in_layout = False
from pptx.enum.chart import XL_LEGEND_POSITION  # noqa: E402
ch.legend.position = XL_LEGEND_POSITION.TOP
ch.legend.font.size = Pt(17)
plot = ch.plots[0]
plot.gap_width, plot.overlap = 60, -10
plot.has_data_labels = True
plot.data_labels.number_format, plot.data_labels.number_format_is_linked = "0.0", False
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
plot.data_labels.font.size, plot.data_labels.font.bold = Pt(17), True
for ser, col in zip(plot.series, (DEPTH, MAROON)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = rgb(col)
ch.category_axis.tick_labels.font.size = Pt(18)
ch.category_axis.format.line.color.rgb = rgb(GREY)
va = ch.value_axis
va.minimum_scale, va.maximum_scale = 0, 45
va.has_major_gridlines = False
va.visible = False
stat(s, 9.0, 1.9, 3.75, "+12.9", "points on clean real scans (95% interval 10.1 to 15.9)", size=56)
line(s, 9.0, 4.25, 3.75)
stat(s, 9.0, 4.5, 3.75, "37.7%", "when turned, last time's weak spot: 12.4 points higher", col=TEAL)
notes(s, 25, "So, was it worth it? On the same real scans, PointCLIP V2 alone, the method I studied last time, "
      "gets 25 percent. With my colour branch and gate: 38 percent, almost 13 points more, and the interval is "
      "well above zero. When objects are turned, my weak spot last time, it is 37.7 against 25.3. And the gain "
      "stays under failures, including ones it never saw.")

s = content("What changed since last time")
rows = [("Depth only", "Depth + colour, weighted per object"),
        ("Mainly clean computer models", "Real scans + a real phone sensor"),
        ("Sentences tuned on the test set", "Choices on validation, test run once"),
        ("One failure: turning", "9 failures, 4 never seen")]
text(s, 0.6, 1.55, 5.0, 0.5, "Last time", size=20, bold=True, color=MUTED)
text(s, 6.6, 1.55, 6.0, 0.5, "This project", size=20, bold=True, color=TEAL)
for i, (a, b) in enumerate(rows):
    y = 2.15 + i * 1.0
    line(s, 0.6, y, 12.15)
    text(s, 0.6, y, 5.0, 1.0, a, size=24, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    arrow(s, 5.75, y + 0.5, 6.35, y + 0.5, GOLD, 3)
    text(s, 6.6, y, 6.15, 1.0, b, size=24, bold=True, anchor=MSO_ANCHOR.MIDDLE)
line(s, 0.6, 6.15, 12.15)
text(s, 0.6, 6.3, 12.15, 0.5, "Still open: a gate tuned on one sensor can fail on another.", size=20,
     color=MAROON)
notes(s, 20, "Here is the whole story on one slide. Last time: depth only, mainly clean models, sentences tuned "
      "on the test set, and one failure. This project: depth and colour weighted per object, real scans and a "
      "real phone sensor, every choice on validation with one test run, and nine failures. What is still "
      "open: a gate tuned on one sensor can fail on another.")

# ================================================================ take-aways
s = dark()
text(s, 0.8, 0.8, 7.0, 0.5, "To take away", size=22, color=GOLD, bold=True)
for i, p_ in enumerate(["Weigh depth and colour for each object.",
                        "25.0% → 38.0% on the same real scans.",
                        "New sensor? Check before you trust."]):
    y = 1.6 + i * 1.15
    text(s, 0.8, y, 0.8, 0.9, str(i + 1), size=40, bold=True, color=GOLD, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 1.6, y, 11.0, 0.9, p_, size=34, bold=True, color=CREAM, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.8, 5.3, 11.5, 0.9, "Thank you. Questions?", size=46, bold=True, color=GOLD)
text(s, 0.8, 6.35, 11.5, 0.5, "github.com/AnasAlqadhi/pointclipv2-depth-color-fusion", size=20, color=CREAM2)
notes(s, 15, "To sum up: weigh depth and colour for each object; on the same real scans this takes PointCLIP V2 "
      "from 25 to 38 percent; and with a new sensor, check the gate before you trust it. Thank you. I am happy "
      "to take questions.")

N = len(prs.slides)
for i, sl in enumerate(prs.slides, 1):
    if sl in NUMBERED:
        text(sl, 11.7, 7.0, 1.05, 0.3, f"{i} / {N}", size=12, color=MUTED, align=PP_ALIGN.RIGHT)

prs.core_properties.author = "Anas Alqadhi"
prs.core_properties.title = "Depth or colour: which one should the robot trust?"
prs.save(OUT)
print(OUT, OUT.stat().st_size, "bytes,", N, "slides")
