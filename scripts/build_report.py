"""Build the report PDF from report/REPORT_DRAFT.md (T43). No extra packages: a small Markdown-to-HTML converter
for the subset the report uses, then Microsoft Edge (or Chrome) headless print-to-PDF.

Include directives in the Markdown pull result files in at build time, so no number is copied by hand:
  <!-- include: ../results/test/table.md -->                       whole file (its headings are demoted)
  <!-- include-section: ../results/failures/analysis.md | ## X -->  one '## ' section of a file
Front matter keys: title, author, course, repository, status (a 'status' line prints a DRAFT banner).

Outputs report/build/report.html and submission/Alqadhi_YZM5110_Practical[_DRAFT].pdf
Usage (from practical/): ../project/.venv/Scripts/python.exe scripts/build_report.py [--final]
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import html
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "report/REPORT_DRAFT.md"
BROWSERS = [Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
            Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
            Path("/usr/bin/google-chrome"), Path("/usr/bin/chromium")]

CSS = """
@page { size: A4; margin: 21mm 18mm 19mm 18mm;
        @top-left { content: "Reliability-aware fusion of depth and colour"; font: 7.8pt 'Segoe UI', Calibri, sans-serif;
                    color: #7a8496; vertical-align: bottom; padding-bottom: 3mm; }
        @top-right { content: "A. Alqadhi · YZM5110 Practical Project"; font: 7.8pt 'Segoe UI', Calibri, sans-serif;
                     color: #7a8496; vertical-align: bottom; padding-bottom: 3mm; }
        @bottom-right { content: "Page " counter(page) " of " counter(pages); font: 7.8pt 'Segoe UI', Calibri, sans-serif;
                        color: #7a8496; }
        @bottom-left { content: "Fall 2026"; font: 7.8pt 'Segoe UI', Calibri, sans-serif; color: #7a8496; } }
@page :first { @top-left { content: none; } @top-right { content: none; } }
:root { --navy: #14325c; --accent: #1f6fb2; --rule: #c9d4e3; --soft: #f3f6fa; --ink: #1d1d1f; }
body { font-family: Cambria, 'Times New Roman', serif; font-size: 10.4pt; line-height: 1.45; color: var(--ink);
       font-variant-numeric: lining-nums; }
a { color: var(--accent); text-decoration: none; }
.cover { border-top: 4pt solid var(--navy); padding-top: 9pt; margin-bottom: 12pt; }
.kicker { font: 600 8.4pt 'Segoe UI', Calibri, sans-serif; letter-spacing: 0.08em; text-transform: uppercase;
          color: var(--accent); margin-bottom: 7pt; }
h1.title { font-family: 'Segoe UI', Calibri, sans-serif; font-weight: 700; font-size: 20.5pt; line-height: 1.18;
           margin: 0 0 9pt 0; color: var(--navy); }
.facts { border-collapse: collapse; font: 9.2pt 'Segoe UI', Calibri, sans-serif; width: auto; min-width: 0; margin: 0;
         break-inside: avoid; }
.facts td { border: none; padding: 1.2pt 14pt 1.2pt 0; vertical-align: top; }
.facts td:first-child { color: #6b7280; text-transform: uppercase; font-size: 7.6pt; letter-spacing: 0.06em;
                        padding-top: 2.4pt; white-space: nowrap; }
.banner { border: 1.5px solid #c0392b; color: #c0392b; padding: 5pt 8pt; margin: 10pt 0; font-size: 9pt; }
h2 { font-family: 'Segoe UI', Calibri, sans-serif; font-weight: 700; font-size: 13.6pt; color: var(--navy);
     margin: 18pt 0 6pt 0; padding-bottom: 3pt; border-bottom: 1.2pt solid var(--navy); break-after: avoid; }
h3 { font-family: 'Segoe UI', Calibri, sans-serif; font-weight: 600; font-size: 11.2pt; color: var(--accent);
     margin: 13pt 0 4pt 0; break-after: avoid; }
h4 { font-family: 'Segoe UI', Calibri, sans-serif; font-weight: 600; font-size: 9.4pt; color: var(--navy);
     margin: 10pt 0 3pt 0; break-after: avoid; }
p { margin: 0 0 6pt 0; text-align: justify; hyphens: auto; orphans: 3; widows: 3; }
p > strong:first-child { color: var(--navy); }
ul, ol { margin: 0 0 7pt 0; padding-left: 16pt; }
li { margin: 2pt 0; text-align: left; }
li::marker { color: var(--accent); }
code { font-family: Consolas, 'Courier New', monospace; font-size: 8.7pt; background: #eef2f7; color: #2b3a52;
       padding: 0 1pt; border-radius: 2pt; }
section.abstract { background: var(--soft); border-left: 3pt solid var(--accent); padding: 4pt 12pt 6pt 12pt;
                   margin: 6pt 0 12pt 0; font-size: 9.9pt; }
section.abstract h2 { border: none; margin: 4pt 0 4pt 0; padding: 0; font-size: 11.5pt; text-transform: uppercase;
                      letter-spacing: 0.06em; color: var(--accent); }
nav.toc { margin: 0 0 14pt 0; padding: 6pt 0 2pt 0; border-top: 0.6pt solid var(--rule); border-bottom: 0.6pt solid var(--rule);
          font: 9pt 'Segoe UI', Calibri, sans-serif; break-inside: avoid; }
nav.toc .h { font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; font-size: 8pt; color: var(--accent);
             margin-bottom: 3pt; }
nav.toc ol { columns: 2; column-gap: 18pt; list-style: none; padding: 0; margin: 0 0 4pt 0; }
nav.toc li { margin: 1.2pt 0; break-inside: avoid; }
nav.toc a { color: var(--ink); }
table { border-collapse: collapse; margin: 3pt 0 11pt 0; font: 8.7pt Calibri, 'Segoe UI', sans-serif;
        font-variant-numeric: lining-nums tabular-nums; width: 100%; break-inside: avoid; }
thead th { background: var(--navy); color: #fff; font-weight: 600; border: none; }
th, td { padding: 2.6pt 5pt; text-align: left; vertical-align: top; border-bottom: 0.5pt solid #dde3ec; }
tbody tr:nth-child(even) td { background: #f6f8fb; }
tbody tr:last-child td { border-bottom: 1.2pt solid var(--navy); }
tr.hl td { background: #e4eefa !important; }
td.num, th.num { text-align: center; white-space: nowrap; }
.appendix td.num, .appendix th.num { text-align: right; }
.facts tr td { background: none !important; border: none !important; }
p.tcap { font: 600 9.2pt 'Segoe UI', Calibri, sans-serif; color: var(--navy); margin: 10pt 0 3pt 0; text-align: left;
         break-after: avoid; }
p.tcap strong { color: var(--navy); }
figure { margin: 10pt 0 12pt 0; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; max-height: 112mm; }
figcaption { font-size: 8.8pt; color: #4b5563; margin: 4pt auto 0 auto; max-width: 88%; text-align: center; }
figcaption .flabel { font-weight: 700; color: var(--navy); }
blockquote { margin: 6pt 0; padding-left: 8pt; border-left: 2pt solid var(--rule); color: #444; }
.refs p { text-align: left; margin-bottom: 3pt; padding-left: 22pt; text-indent: -22pt; font-size: 9pt; }
.appendix { break-before: page; }
.appendix table { font-size: 7.7pt; }
.appendix th, .appendix td { padding: 2pt 3.5pt; }
.appendix td:first-child { white-space: nowrap; }
"""


def inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![*\w])\*([^*\n]+)\*(?![*\w])", r"<em>\1</em>", s)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', s)
    return s


def expand_includes(text: str, base: Path) -> str:
    def whole(m):
        f = (base / m.group(1).strip()).resolve()
        body = f.read_text(encoding="utf-8")
        body = re.sub(r"^## ", "#### ", body, flags=re.M)
        return f"\n{body}\n"

    def section(m):
        f, head = (x.strip() for x in m.group(1).split("|", 1))
        body = (base / f).resolve().read_text(encoding="utf-8")
        i = body.index(head)
        j = body.find("\n## ", i + len(head))
        part = body[i:j if j > 0 else None].split("\n", 1)[1]
        return f"\n{part}\n"
    text = re.sub(r"<!--\s*include-section:\s*(.+?)\s*-->", section, text)
    return re.sub(r"<!--\s*include:\s*(.+?)\s*-->", whole, text)


def is_num(cell: str) -> bool:
    cell = cell.replace("**", "")
    return bool(re.fullmatch(r"[\s+\-−0-9.,%±\[\]]+", cell)) and any(ch.isdigit() for ch in cell)


def table_html(rows: list[str]) -> str:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = cells[0], cells[2:]
    numcol = [i > 0 and all(is_num(r[i]) for r in body if i < len(r)) for i in range(len(head))]
    cls = lambda i: ' class="num"' if i < len(numcol) and numcol[i] else ""  # noqa: E731
    out = ["<table><thead><tr>"] + [f"<th{cls(i)}>{inline(c)}</th>" for i, c in enumerate(head)]
    out.append("</tr></thead><tbody>")
    for r in body:
        hl = ' class="hl"' if r and r[0].startswith("**") else ""
        out.append(f"<tr{hl}>" + "".join(f"<td{cls(i)}>{inline(c)}</td>" for i, c in enumerate(r)) + "</tr>")
    return "".join(out) + "</tbody></table>"


def md_to_html(md: str, img_base: Path) -> str:
    lines = md.split("\n")
    out, para, i = [], [], 0
    list_stack: list[tuple[str, int]] = []  # (tag, indent)

    def flush_para():
        if para:
            out.append(f"<p>{inline(' '.join(x.strip() for x in para))}</p>")
            para.clear()

    def close_lists(to_indent=-1):
        while list_stack and list_stack[-1][1] > to_indent:
            out.append(f"</li></{list_stack.pop()[0]}>")

    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s:
            flush_para(); i += 1
            continue
        if s.startswith("|"):
            flush_para(); close_lists()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i]); i += 1
            out.append(table_html(rows))
            continue
        m = re.match(r"^(#{1,4})\s+(.*)", s)
        if m and not line.startswith(" "):
            flush_para(); close_lists()
            lvl = len(m.group(1))
            out.append(f"<h{lvl}>{inline(m.group(2))}</h{lvl}>")
            i += 1
            continue
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)", s)
        if m:
            flush_para(); close_lists()
            f = (img_base / m.group(2)).resolve()
            src = "data:image/png;base64," + base64.b64encode(f.read_bytes()).decode()  # self-contained HTML
            out.append(f'<figure><img src="{src}"><figcaption>{inline(m.group(1))}</figcaption></figure>')
            i += 1
            continue
        if s.startswith(">"):
            flush_para(); close_lists()
            q = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q.append(lines[i].strip()[1:].strip()); i += 1
            out.append(f"<blockquote>{inline(' '.join(q))}</blockquote>")
            continue
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", line)
        if m:
            flush_para()
            ind, tag = len(m.group(1)), ("ul" if m.group(2) in "-*" else "ol")
            if list_stack and ind > list_stack[-1][1]:
                out.append(f"<{tag}>"); list_stack.append((tag, ind))
            else:
                close_lists(ind)
                if list_stack and list_stack[-1][1] == ind:
                    out.append("</li>")
                else:
                    out.append(f"<{tag}>"); list_stack.append((tag, ind))
            item = [m.group(3)]
            i += 1
            while i < len(lines) and lines[i].strip() and not re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]) \
                    and not lines[i].strip().startswith(("|", "![", "#")) and lines[i].startswith(" "):
                item.append(lines[i].strip()); i += 1
            out.append(f"<li>{inline(' '.join(item))}")
            continue
        if list_stack and line.startswith(" "):
            out.append(f"<br>{inline(s)}"); i += 1
            continue
        close_lists()
        para.append(line); i += 1
    flush_para(); close_lists()
    return "\n".join(out)


def style_body(body: str) -> str:
    """Layout only (no text changes): abstract box, contents list, table and figure captions, heading anchors."""
    heads = []

    def anchor(m):
        n = len(heads); heads.append(re.sub(r"<[^>]+>", "", m.group(1)))
        return f'<h2 id="s{n}">{m.group(1)}</h2>'
    body = re.sub(r"<h2>(.*?)</h2>", anchor, body)
    # abstract in a shaded box
    k = body.find('<h2 id="s0">Abstract</h2>')
    if k >= 0:
        e = body.find("<h2 ", k + 5)
        items = "".join(f'<li><a href="#s{n}">{html.escape(h)}</a></li>' for n, h in enumerate(heads) if n > 0)
        toc = f'<nav class="toc"><div class="h">Contents</div><ol>{items}</ol></nav>'
        body = body[:k] + '<section class="abstract">' + body[k:e] + "</section>" + toc + body[e:]
    body = re.sub(r"<p><strong>(Table \d+\.[^<]*)</strong>", r'<p class="tcap"><strong>\1</strong>', body)
    body = re.sub(r"<figcaption>(Figure \d+\.)", r'<figcaption><span class="flabel">\1</span>', body)
    return body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="name the PDF without _DRAFT (only when Anas approves)")
    a = ap.parse_args()
    text = SRC.read_text(encoding="utf-8")
    meta = {}
    if text.startswith("---"):
        fm, text = text[3:].split("\n---", 1)
        for ln in fm.strip().splitlines():
            k, v = ln.split(":", 1)
            meta[k.strip()] = v.strip().strip('"')
    text = expand_includes(text, SRC.parent)
    # split appendix and references for styling
    body = md_to_html(text, SRC.parent)
    body = body.replace("<h2>References</h2>", '<h2>References</h2><div class="refs">', 1)
    if '<div class="refs">' in body:
        k = body.index('<div class="refs">')
        nxt = body.find("<h2>", k)
        body = body[:nxt] + "</div>" + body[nxt:] if nxt > 0 else body + "</div>"
    body = re.sub(r"(<h2>Appendix A\..*)", r'<div class="appendix">\1', body, flags=re.S)
    if '<div class="appendix">' in body:
        body += "</div>"
    repo = meta.get("repository", "")
    url, _, rest = repo.partition(" ")  # link only the URL, not a trailing "(tag ...)"
    repo_html = (f'<a href="{html.escape(url)}">{html.escape(url)}</a> {html.escape(rest)}'.rstrip()
                 if url.startswith("http") else html.escape(repo))
    banner = f'<div class="banner">{html.escape(meta["status"])}</div>' if meta.get("status") and not a.final else ""
    body = style_body(body)
    course = meta.get("course", "")
    date = dt.date.today().strftime("%d %B %Y").lstrip("0")
    head = (f'<header class="cover"><div class="kicker">{html.escape(course)}</div>'
            f'<h1 class="title">{html.escape(meta.get("title", ""))}</h1>'
            f'<table class="facts"><tr><td>Author</td><td><strong>{html.escape(meta.get("author", ""))}</strong></td></tr>'
            f'<tr><td>Repository</td><td>{repo_html}</td></tr>'
            f'<tr><td>Date</td><td>{date}</td></tr></table></header>{banner}')
    page = f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(meta.get("title", ""))}</title>' \
           f"<style>{CSS}</style></head><body>{head}{body}</body></html>"
    bdir = ROOT / "report/build"; bdir.mkdir(parents=True, exist_ok=True)
    hp = bdir / "report.html"
    hp.write_text(page, encoding="utf-8")
    odir = ROOT / "submission"; odir.mkdir(exist_ok=True)
    pdf = odir / ("Alqadhi_YZM5110_Practical.pdf" if a.final else "Alqadhi_YZM5110_Practical_DRAFT.pdf")
    exe = next((b for b in BROWSERS if b.exists()), None) or shutil.which("msedge") or shutil.which("chrome")
    if not exe:
        raise SystemExit(f"no Edge/Chrome found; open {hp} in a browser and print to PDF")
    pdf.unlink(missing_ok=True)  # so an old PDF is never mistaken for a new one
    prof = Path(tempfile.mkdtemp(prefix="report_pdf_"))  # own profile: do not hand the job to an open browser
    tmp_pdf = Path(tempfile.mkdtemp(prefix="report_out_")) / pdf.name
    try:
        r = subprocess.run([str(exe), "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={prof}",
                            "--no-pdf-header-footer", "--allow-file-access-from-files", f"--print-to-pdf={tmp_pdf}", hp.as_uri()],
                           capture_output=True, text=True, timeout=180)
        if tmp_pdf.exists():  # the browser writes to its temp folder; copy the result out
            shutil.copyfile(tmp_pdf, pdf)
    finally:
        shutil.rmtree(prof, ignore_errors=True)
    if not pdf.exists():
        raise SystemExit(f"PDF not written. Browser said:\n{r.stderr[-2000:]}")
    print(pdf, pdf.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
