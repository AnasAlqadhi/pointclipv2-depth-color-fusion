"""Build the IEEE Access version of the report: paper_source.md -> .docx in the IEEE Access Word template -> .pdf.

The template's styles, header, footers and numbering are reused; its body is replaced completely.

  python report/ieee_access/build_ieee_access.py --make-base PATH_TO_ACCESS_TEMPLATE.docx   (once)
  python report/ieee_access/build_ieee_access.py                                           (build)

--make-base writes access_base.docx next to this script: the template with its body, pictures, bibliography
data, document variables and metadata removed, so only styles and layout remain. The build then needs only that
file. PDF export uses Microsoft Word through PowerShell (Windows).

Source markup (paper_source.md):
  @key: value          front matter (title, author, affil, corr, funding, abstract, index;
                       optional: top1, top2 = the two small lines above the title, footer = footer text,
                       stem = output file name, logo = no to drop the journal logo from the header)
  # / ##               section / subsection headings (APPENDIX, ACKNOWLEDGMENT, REFERENCES are unnumbered)
  blank line           new paragraph; a line starting "1) " also starts one
  *x*  **x**           italic, bold;  ^{x} _{x} superscript, subscript;  $..$ inline math;  [@a; @b] citations
  !eq (n) | ...        display equation (single letters italic, \\up{..} upright)
  !table [wide] | cap  then rows "| a | b |" (first row = header)
  !figure path | cm | caption [| wide]
  !ack TITLE           then paragraph lines;  !refs then "key | text";  !bio NAME | text
References are numbered in order of first citation, as IEEE requires.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE / "access_base.docx"
SRC = HERE / "paper_source.md"
OUT_DIR = ROOT / "submission"
STEM = "Alqadhi_YZM5110_Practical_IEEEAccess_DRAFT"

COL_W, FULL_W = 4820, 10040          # twips: one column / full text width (from the template's section settings)
SECT_2COL = ('<w:sectPr>{ftr}<w:type w:val="continuous"/><w:pgSz w:w="11520" w:h="15660" w:code="1"/>'
             '<w:pgMar w:top="1300" w:right="740" w:bottom="1040" w:left="740" w:header="360" w:footer="640" '
             'w:gutter="0"/><w:cols w:num="2" w:space="400"/><w:docGrid w:linePitch="360"/></w:sectPr>')
SECT_1COL = ('<w:sectPr><w:type w:val="continuous"/><w:pgSz w:w="11520" w:h="15660" w:code="1"/>'
             '<w:pgMar w:top="1300" w:right="740" w:bottom="1040" w:left="740" w:header="360" w:footer="640" '
             'w:gutter="0"/><w:cols w:space="400"/><w:docGrid w:linePitch="360"/></w:sectPr>')
UNNUMBERED = {"APPENDIX", "ACKNOWLEDGMENT", "REFERENCES"}
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]


# ----------------------------------------------------------------------------------------------- base template
def make_base(template: Path) -> None:
    zin = zipfile.ZipFile(template)
    doc = zin.read("word/document.xml").decode("utf8")
    body_start = doc.index("<w:body>") + len("<w:body>")
    paras = re.findall(r"<w:p[ >].*?</w:p>", doc[body_start:], flags=re.S)
    # keep the front-matter paragraph formats (0..13) as a skeleton, emptied of text
    keep = [re.sub(r"<w:r[ >].*?</w:r>|<w:proofErr[^>]*/>|<w:bookmark[^>]*/>", "", p, flags=re.S) for p in paras[:14]]
    last_sect = re.findall(r"<w:sectPr[^>]*>.*?</w:sectPr>", doc, flags=re.S)[-1]
    new_doc = doc[:body_start] + "".join(keep) + last_sect + "</w:body></w:document>"
    rels = zin.read("word/_rels/document.xml.rels").decode("utf8")
    rels = re.sub(r'<Relationship [^>]*(relationships/image|relationships/customXml)"[^>]*/>', "", rels)
    ctypes = zin.read("[Content_Types].xml").decode("utf8")
    ctypes = re.sub(r'<Override PartName="/customXml/[^"]*"[^>]*/>', "", ctypes)
    for ext, mime in (("png", "image/png"), ("jpeg", "image/jpeg"), ("jpg", "image/jpeg")):
        if f'Extension="{ext}"' not in ctypes:
            ctypes = ctypes.replace("<Default ", f'<Default Extension="{ext}" ContentType="{mime}"/><Default ', 1)
    settings = zin.read("word/settings.xml").decode("utf8")
    settings = re.sub(r"<w:docVars>.*?</w:docVars>|<w:attachedTemplate[^>]*/>|<w:rsids>.*?</w:rsids>", "",
                      settings, flags=re.S)
    core = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<cp:coreProperties '
            'xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>IEEE Access base</dc:title>'
            '<dc:creator>Anas Alqadhi</dc:creator><cp:lastModifiedBy>Anas Alqadhi</cp:lastModifiedBy>'
            '<cp:revision>1</cp:revision></cp:coreProperties>')
    app = re.sub(r"<(Company|Manager|Template)>.*?</\1>", "", zin.read("docProps/app.xml").decode("utf8"))
    header_media = set(re.findall(r'Target="(media/[^"]+)"', zin.read("word/_rels/header1.xml.rels").decode("utf8")))
    with zipfile.ZipFile(BASE, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            n = item.filename
            if n.startswith("customXml/") or (n.startswith("word/media/") and n[5:] not in header_media):
                continue
            data = {"word/document.xml": new_doc, "word/_rels/document.xml.rels": rels, "[Content_Types].xml": ctypes,
                    "word/settings.xml": settings, "docProps/core.xml": core, "docProps/app.xml": app}.get(n)
            zout.writestr(item, data.encode("utf8") if data is not None else zin.read(n))
    zb = zipfile.ZipFile(BASE)
    for part in zb.namelist():
        if part.endswith(".xml") and part != "word/styles.xml":
            txt = "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", zb.read(part).decode("utf8", "replace")))
            if txt.strip():
                print(f"text left in {part}: {txt[:100]!r}")
    print("base written:", BASE)


# ----------------------------------------------------------------------------------------------- inline text
def run(text: str, b=False, i=False, sup=False, sub=False, sz=None, upright=False, style=None) -> str:
    if not text:
        return ""
    pr = ""
    if style:
        pr += f'<w:rStyle w:val="{style}"/>'
    if b:
        pr += "<w:b/>"
    if i:
        pr += "<w:i/>"
    elif upright:
        pr += '<w:i w:val="0"/>'
    if sz:
        pr += f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
    if sup:
        pr += '<w:vertAlign w:val="superscript"/>'
    elif sub:
        pr += '<w:vertAlign w:val="subscript"/>'
    pr = f"<w:rPr>{pr}</w:rPr>" if pr else ""
    return f'<w:r>{pr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


UPRIGHT_LETTERS = set("ΣΠΔ")


def math_runs(s: str, sz=None, sup=False, sub=False, base_italic=True) -> str:
    """Single letters italic, words (cos, log, exp) and numbers upright; \\up{..} forced upright."""
    out = ""
    for tok in re.split(r"(\\up\{[^}]*\}|_\{[^}]*\}|\^\{[^}]*\})", s):
        if not tok:
            continue
        if tok.startswith("\\up{"):
            out += run(tok[4:-1], upright=True, sz=sz, sup=sup, sub=sub)
        elif tok.startswith("_{"):
            out += math_runs(tok[2:-1], sz=sz, sub=True)
        elif tok.startswith("^{"):
            out += math_runs(tok[2:-1], sz=sz, sup=True)
        else:
            for part in re.split(r"([^\W\d_]+)", tok):
                if not part:
                    continue
                ital = base_italic and len(part) == 1 and part.isalpha() and part not in UPRIGHT_LETTERS
                out += run(part, i=ital, upright=not ital, sz=sz, sup=sup, sub=sub)
    return out


class Cites:
    def __init__(self, order: list[str]):
        self.num = {k: n + 1 for n, k in enumerate(order)}

    def fmt(self, keys: list[str]) -> str:
        ns = sorted(self.num[k] for k in keys)
        groups, out = [], []
        for n in ns:
            if groups and n == groups[-1][-1] + 1:
                groups[-1].append(n)
            else:
                groups.append([n])
        for g in groups:
            out.append(f"[{g[0]}]–[{g[-1]}]" if len(g) >= 3 else ", ".join(f"[{x}]" for x in g))
        return ", ".join(out)


INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|\^\{[^}]*\}|_\{[^}]*\}|\$[^$]+\$|\[@[^\]]+\])")


def inline(s: str, cites: Cites, sz=None, b=False) -> str:
    out = ""
    for tok in INLINE.split(s):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            out += inline(tok[2:-2], cites, sz=sz, b=True)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            out += run(tok[1:-1], i=True, b=b, sz=sz)
        elif tok.startswith("^{"):
            out += run(tok[2:-1], sup=True, b=b, sz=sz)
        elif tok.startswith("_{"):
            out += run(tok[2:-1], sub=True, b=b, sz=sz)
        elif tok.startswith("$"):
            out += math_runs(tok[1:-1], sz=sz)
        elif tok.startswith("[@"):
            keys = [k.strip().lstrip("@") for k in tok[1:-1].split(";")]
            out += run(cites.fmt(keys), b=b, sz=sz)
        else:
            out += run(tok, b=b, sz=sz)
    return out


def para(style: str, runs: str, extra_ppr: str = "") -> str:
    return f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{extra_ppr}</w:pPr>{runs}</w:p>'


# ----------------------------------------------------------------------------------------------- blocks
class Builder:
    def __init__(self, cites: Cites):
        self.cites = cites
        self.body: list[str] = []
        self.n_h1 = 0
        self.h2_num = None
        self.num_defs: list[int] = []
        self.n_tab = 0
        self.n_fig = 0
        self.images: list[tuple[str, Path]] = []
        self.first_body_sect = True

    # sections for full-width items: end the 2-column section, then the 1-column one
    def _end_2col(self):
        ftr = '<w:footerReference w:type="default" r:id="rId10"/>' if self.first_body_sect else ""
        self.first_body_sect = False
        self.body.append(f'<w:p><w:pPr><w:spacing w:before="0" w:after="0"/>{SECT_2COL.format(ftr=ftr)}</w:pPr></w:p>')

    def _end_1col(self):
        self.body.append(f'<w:p><w:pPr><w:spacing w:before="0" w:after="0"/>{SECT_1COL}</w:pPr></w:p>')

    def h1(self, text: str):
        if text in UNNUMBERED:
            style = "H1" if text == "REFERENCES" else "H1ListSpace"
            ppr = '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="0"/></w:numPr>' if style != "H1" else ""
            self.body.append(para(style, run(text), ppr))
        else:
            style = "H1ListNoSpace" if self.n_h1 == 0 else "H1ListSpace"
            self.n_h1 += 1
            self.body.append(para(style, run(text)))
        self.h2_num = None

    def h2(self, text: str):
        if self.h2_num is None:
            self.h2_num = 900 + len(self.num_defs)
            self.num_defs.append(self.h2_num)
        ppr = f'<w:keepNext/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="{self.h2_num}"/></w:numPr>'
        self.body.append(para("H2First", run(text), ppr))

    def p(self, text: str):
        prev = self.body[-1][:120] if self.body else ""
        after_heading = any(f'w:val="{s}' in prev for s in ("H1", "H2", "Equation"))
        self.body.append(para("PARA", inline(text, self.cites), "" if after_heading else '<w:ind w:firstLine="200"/>'))

    def eq(self, num: str, text: str):
        ppr = ('<w:tabs><w:tab w:val="clear" w:pos="4584"/><w:tab w:val="right" w:pos="4810"/></w:tabs>'
               '<w:ind w:left="240"/>')
        self.body.append(para("Equation", math_runs(text) + "<w:r><w:tab/></w:r>" + run(num, upright=True), ppr))

    def table(self, caption: str, rows: list[list[str]], wide: bool):
        self.n_tab += 1
        width = FULL_W - 200 if wide else COL_W - 40
        if wide:
            self._end_2col()
        self.body.append(para("TableTitle", run(f"TABLE {ROMAN[self.n_tab - 1]}"), '<w:keepNext/>'))
        self.body.append(para("TableTitle", inline(caption, self.cites), '<w:keepNext/><w:spacing w:after="60"/>'))
        ncol = len(rows[0])

        def clean(t):
            return re.sub(r"[*@]|\[@[^\]]*\]", "", t)
        split_iv = not wide   # narrow tables: put "+1.2 [+0.3, +2.1]" on two lines
        weights = []
        for c in range(ncol):
            cells = [clean(r[c]) for r in rows]
            if split_iv:
                cells = [x for t in cells for x in re.split(r" (?=\[)", t)]
            longest_word = max(len(w) for t in cells for w in (t.split() or [""]))
            share = 0.8 if c == 0 else 0.55
            weights.append(max(longest_word + 2.5, share * min(max(len(t) for t in cells), 46), 5))
        if ncol > 6:     # many numeric columns: give the first column more room
            weights[0] = max(weights[0], 16)
        tot = sum(weights)
        cols = [int(width * w / tot) for w in weights]
        cols[-1] += width - sum(cols)
        grid = "".join(f'<w:gridCol w:w="{c}"/>' for c in cols)
        sz = 14 if ncol > 6 else 15
        trs = []
        for ri, r in enumerate(rows):
            tcs = []
            for ci, cell in enumerate(r):
                borders = '<w:tcBorders><w:bottom w:val="single" w:sz="4" w:space="0" w:color="auto"/></w:tcBorders>' \
                    if ri == 0 else ""
                jc = "left" if ci == 0 else "center"
                m = re.match(r"^(\S+) (\[.*\])$", cell) if split_iv and ci > 0 else None
                content = (inline(m.group(1), self.cites, sz=sz) + "<w:r><w:br/></w:r>" + inline(m.group(2), self.cites, sz=sz)
                           if m else inline(cell, self.cites, sz=sz))
                tcs.append(f'<w:tc><w:tcPr><w:tcW w:w="{cols[ci]}" w:type="dxa"/>{borders}<w:vAlign w:val="center"/>'
                           f'</w:tcPr><w:p><w:pPr><w:spacing w:before="10" w:after="10"/><w:jc w:val="{jc}"/></w:pPr>'
                           f'{content}</w:p></w:tc>')
            trpr = '<w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>' if ri == 0 else '<w:trPr><w:cantSplit/></w:trPr>'
            trs.append(f"<w:tr>{trpr}{''.join(tcs)}</w:tr>")
        tbl = (f'<w:tbl><w:tblPr><w:tblW w:w="{width}" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>'
               '<w:top w:val="single" w:sz="8" w:space="0" w:color="auto"/>'
               '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="auto"/></w:tblBorders>'
               '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="50" w:type="dxa"/>'
               '<w:right w:w="50" w:type="dxa"/></w:tblCellMar><w:tblLook w:val="0000"/></w:tblPr>'
               f'<w:tblGrid>{grid}</w:tblGrid>{"".join(trs)}</w:tbl>')
        self.body.append(tbl)
        self.body.append('<w:p><w:pPr><w:spacing w:before="0" w:after="60"/></w:pPr></w:p>')
        if wide:
            self._end_1col()

    def figure(self, path: Path, width_cm: float, caption: str, wide: bool):
        self.n_fig += 1
        rid = f"rId{1000 + self.n_fig}"
        self.images.append((rid, path))
        w_px, h_px = Image.open(path).size
        cx = int(width_cm * 360000)
        cy = int(cx * h_px / w_px)
        max_cy = int((21.5 if wide else 11.0) * 360000)
        if cy > max_cy:
            cx, cy = int(cx * max_cy / cy), max_cy
        n = self.n_fig
        drawing = (
            f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
            f'<wp:effectExtent l="0" t="0" r="0" b="0"/><wp:docPr id="{100 + n}" name="Figure {n}"/>'
            '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'noChangeAspect="1"/></wp:cNvGraphicFramePr><a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:nvPicPr><pic:cNvPr id="{n}" name="figure{n}{path.suffix}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
            '</wp:inline></w:drawing></w:r>')
        if wide:
            self._end_2col()
        self.body.append(f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="0"/><w:jc w:val="center"/></w:pPr>{drawing}</w:p>')
        cap = run(f"FIGURE {n}. ", b=True) + inline(caption, self.cites).replace("<w:rPr>", "<w:rPr><w:b w:val=\"0\"/>", ) \
            .replace('<w:r><w:t', '<w:r><w:rPr><w:b w:val="0"/></w:rPr><w:t')
        self.body.append(para("FigCaption", cap, '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="0"/></w:numPr>'
                                                 '<w:spacing w:after="160"/><w:jc w:val="both"/>'))
        if wide:
            self._end_1col()


# ----------------------------------------------------------------------------------------------- parse source
def parse(src: str):
    front, blocks = {}, []
    lines = src.splitlines()
    i = 0
    buf: list[str] = []

    def flush():
        if buf:
            blocks.append(("p", " ".join(x.strip() for x in buf)))
            buf.clear()

    mode = None
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if s.startswith("@") and ":" in s and not blocks and not buf:
            k, v = s[1:].split(":", 1)
            front[k.strip()] = v.strip()
        elif mode == "refs" and not s.startswith("!bio"):
            if s:
                k, v = s.split("|", 1)
                blocks.append(("ref", k.strip(), v.strip()))
        elif s.startswith("# "):
            flush(); blocks.append(("h1", s[2:].strip()))
        elif s.startswith("## "):
            flush(); blocks.append(("h2", s[3:].strip()))
        elif s.startswith("!eq "):
            flush(); num, txt = s[4:].split("|", 1); blocks.append(("eq", num.strip(), txt.strip()))
        elif s.startswith("!table"):
            flush()
            head, cap = s[6:].split("|", 1)
            rows = []
            i += 1
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split(" | ")])
                i += 1
            blocks.append(("table", cap.strip(), rows, "wide" in head))
            continue
        elif s.startswith("!figure"):
            flush()
            parts = [x.strip() for x in s[7:].split("|")]
            blocks.append(("figure", parts[0], float(parts[1]), parts[2], len(parts) > 3 and parts[3] == "wide"))
        elif s.startswith("!ack"):
            flush(); blocks.append(("h1", s[4:].strip()))
        elif s.startswith("!refs"):
            flush(); blocks.append(("h1", "REFERENCES")); mode = "refs"
        elif s.startswith("!bio"):
            flush(); name, txt = s[4:].split("|", 1); blocks.append(("bio", name.strip(), txt.strip()))
        elif not s:
            flush()
        elif re.match(r"\d+\) ", s):
            flush(); buf.append(s)
        else:
            buf.append(s)
        i += 1
    flush()
    return front, blocks


def cite_order(blocks) -> list[str]:
    order: list[str] = []
    for b in blocks:
        texts = []
        if b[0] == "p":
            texts = [b[1]]
        elif b[0] == "table":
            texts = [b[1]] + [c for r in b[2] for c in r]
        elif b[0] == "figure":
            texts = [b[3]]
        for t in texts:
            for grp in re.findall(r"\[@([^\]]+)\]", t):
                for k in grp.split(";"):
                    k = k.strip().lstrip("@")
                    if k not in order:
                        order.append(k)
    return order


# ----------------------------------------------------------------------------------------------- assemble
def build() -> tuple[Path, str]:
    if not BASE.exists():
        sys.exit("access_base.docx missing: run once with --make-base PATH_TO_TEMPLATE.docx")
    front, blocks = parse(SRC.read_text(encoding="utf8"))
    order = cite_order(blocks)
    refs = {b[1]: b[2] for b in blocks if b[0] == "ref"}
    missing = [k for k in order if k not in refs]
    unused = [k for k in refs if k not in order]
    if missing:
        sys.exit(f"cited but no reference entry: {missing}")
    if unused:
        print("WARNING: references never cited (left out):", unused)
    cites = Cites(order)
    words = len(re.sub(r"[*^{}_$]", "", front["abstract"]).split())
    print(f"abstract: {words} words (IEEE Access: at most 250)")

    zin = zipfile.ZipFile(BASE)
    doc = zin.read("word/document.xml").decode("utf8")
    bstart = doc.index("<w:body>") + len("<w:body>")
    skel = re.findall(r"<w:p[ >].*?</w:p>", doc[bstart:], flags=re.S)
    final_sect = re.findall(r"<w:sectPr[^>]*>.*?</w:sectPr>", doc[bstart:], flags=re.S)[-1]
    final_sect = re.sub(r'(<w:footerReference w:type="default" r:id=")rId\d+"', r'\1rId10"', final_sect)

    def with_runs(p: str, runs: str) -> str:
        return p.replace("</w:p>", runs + "</w:p>") if "</w:pPr>" in p else p.replace("</w:p>", runs + "</w:p>")

    fm = []
    stem = front.get("stem", STEM)
    top1 = front.get("top1", "Date of publication xxxx 00, 0000, date of current version xxxx 00, 0000.")
    top2 = front.get("top2", "Digital Object Identifier 10.1109/ACCESS.2026.Doi Number")
    fm.append(with_runs(skel[0], run(top1)) if top1 else skel[0])
    fm.append(with_runs(skel[1], run(top2)) if top2 else skel[1])
    fm.append(with_runs(skel[2], run(front["title"])))
    fm.append(with_runs(skel[3], inline(front["author"], cites)))
    fm.append(skel[4])
    fm.append(with_runs(skel[5], inline(front["affil"], cites, sz=14)))
    fm.append(skel[8])
    fm.append(with_runs(skel[9], run(front["corr"])))
    fm.append(with_runs(skel[10], inline(front["funding"], cites, sz=16)))
    fm.append(skel[11])
    fm.append(with_runs(skel[12], run("ABSTRACT", style="H5CharChar") + run(" ") + inline(front["abstract"], cites)))
    fm.append(with_runs(skel[13], run("INDEX TERMS", style="H5CharChar") + run(" ") + run(front["index"] + ".")))

    bld = Builder(cites)
    in_refs = False
    for b in blocks:
        kind = b[0]
        if kind == "h1":
            bld.h1(b[1])
            in_refs = b[1] == "REFERENCES"
            if in_refs:
                for n, k in enumerate(order, 1):
                    bld.body.append(para("EndNoteBibliography",
                                         run(f"[{n}]") + "<w:r><w:tab/></w:r>" + inline(refs[k], cites),
                                         '<w:ind w:left="400" w:hanging="400"/><w:jc w:val="both"/>'))
        elif kind == "h2":
            bld.h2(b[1])
        elif kind == "p":
            bld.p(b[1])
        elif kind == "eq":
            bld.eq(b[1], b[2])
        elif kind == "table":
            bld.table(b[1], b[2], b[3])
        elif kind == "figure":
            bld.figure((HERE / b[1]).resolve(), b[2], b[3], b[4])
        elif kind == "bio":
            bld.body.append(para("AUBiosNoSpace", run(b[1] + " ", b=True) + inline(b[2], cites),
                                 '<w:spacing w:before="240"/>'))
        # "ref" blocks are emitted with the REFERENCES heading, in citation order

    new_doc = doc[:bstart] + "".join(fm) + "".join(bld.body) + final_sect + "</w:body></w:document>"

    num = zin.read("word/numbering.xml").decode("utf8")
    proto = re.search(r'<w:num w:numId="14">(.*?)</w:num>', num, flags=re.S).group(1)
    proto = proto.replace("<w:lvlOverride w:ilvl=\"0\">", '<w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/>', 1)
    num = num.replace("</w:numbering>", "".join(f'<w:num w:numId="{n}">{proto}</w:num>' for n in bld.num_defs)
                      + "</w:numbering>")
    rels = zin.read("word/_rels/document.xml.rels").decode("utf8")
    rels = rels.replace("</Relationships>", "".join(
        f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
        f'Target="media/fig_{rid}{p.suffix.lower()}"/>' for rid, p in bld.images) + "</Relationships>")
    core = zin.read("docProps/core.xml").decode("utf8").replace("IEEE Access base", escape(front["title"]))

    OUT_DIR.mkdir(exist_ok=True)
    raw = OUT_DIR / f"{stem}_raw.docx"
    # the template's footers hold typed page numbers; replace them with PAGE fields
    footers = {}
    for n in zin.namelist():
        if re.match(r"word/footer\d+\.xml$", n):
            x = zin.read(n).decode("utf8")
            footers[n] = re.sub(r"<w:r(?: [^>]*)?>(<w:rPr>(?:(?!</w:r>).)*?</w:rPr>)?<w:t(?: [^>]*)?>\d+</w:t></w:r>",
                                lambda m: "".join(f'<w:r>{m.group(1) or ""}{part}</w:r>' for part in (
                                    '<w:fldChar w:fldCharType="begin"/>', '<w:instrText xml:space="preserve"> PAGE </w:instrText>',
                                    '<w:fldChar w:fldCharType="separate"/>', '<w:t>1</w:t>', '<w:fldChar w:fldCharType="end"/>')),
                                x, flags=re.S)
            if "footer" in front:
                footers[n] = footers[n].replace("VOLUME XX, 2017", escape(front["footer"]))
        if re.match(r"word/header\d+\.xml$", n) and front.get("logo", "yes") == "no":
            footers[n] = re.sub(r"<w:drawing>.*?</w:drawing>", "", zin.read(n).decode("utf8"), flags=re.S)
    with zipfile.ZipFile(raw, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            n = item.filename
            data = {"word/document.xml": new_doc, "word/numbering.xml": num, "word/_rels/document.xml.rels": rels,
                    "docProps/core.xml": core, **footers}.get(n)
            zout.writestr(item, data.encode("utf8") if data is not None else zin.read(n))
        for rid, p in bld.images:
            zout.write(p, f"word/media/fig_{rid}{p.suffix.lower()}")
    print(f"{len(order)} references, {bld.n_tab} tables, {bld.n_fig} figures -> {raw.name}")
    return raw, stem


def export_with_word(raw: Path, stem: str = STEM) -> None:
    docx = OUT_DIR / f"{stem}.docx"
    pdf = OUT_DIR / f"{stem}.pdf"
    ps = (f"$w = New-Object -ComObject Word.Application; $w.Visible = $false; "
          f"$d = $w.Documents.Open('{raw}'); $d.Repaginate(); "
          f"$d.SaveAs2('{docx}', 16); $d.SaveAs2('{pdf}', 17); $n = $d.ComputeStatistics(2); $d.Close(0); $w.Quit(); "
          f"Write-Output \"pages: $n\"")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip())
    raw.unlink(missing_ok=True)
    print("written:", docx, pdf, sep="\n  ")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-base", type=Path)
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args()
    if a.make_base:
        make_base(a.make_base)
    else:
        out, stem = build()
        if not a.no_pdf:
            export_with_word(out, stem)
