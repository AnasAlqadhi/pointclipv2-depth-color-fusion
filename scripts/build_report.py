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
@page { size: A4; margin: 20mm 18mm 20mm 18mm;
        @bottom-center { content: counter(page); font: 9pt Georgia, serif; color: #666; } }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 10.3pt; line-height: 1.42; color: #1f1f1f; }
h1.title { font-size: 19pt; line-height: 1.2; margin: 0 0 6pt 0; color: #10294d; }
.meta { font-size: 10pt; color: #333; margin-bottom: 2pt; }
.meta a { color: #1757ac; }
.banner { border: 1.5px solid #c0392b; color: #c0392b; padding: 5pt 8pt; margin: 10pt 0; font-size: 9pt; }
h2 { font-size: 13.5pt; color: #10294d; margin: 16pt 0 5pt 0; border-bottom: 0.6pt solid #c9d3e0; padding-bottom: 2pt;
     break-after: avoid; }
h3 { font-size: 11.3pt; color: #10294d; margin: 11pt 0 4pt 0; break-after: avoid; }
h4 { font-size: 10.3pt; margin: 9pt 0 3pt 0; break-after: avoid; }
p { margin: 0 0 6pt 0; text-align: justify; hyphens: auto; }
ul, ol { margin: 0 0 6pt 0; padding-left: 17pt; }
li { margin: 1.5pt 0; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 8.8pt; background: #f3f4f6; padding: 0 2pt; }
table { border-collapse: collapse; margin: 4pt 0 9pt 0; font-size: 8.3pt; width: auto; min-width: 60%; max-width: 100%; break-inside: avoid; }
th, td { border-bottom: 0.5pt solid #d5d9df; padding: 2.2pt 4pt; text-align: left; vertical-align: top; }
th { border-bottom: 1pt solid #555; font-weight: bold; }
td.num, th.num { text-align: right; white-space: nowrap; }
figure { margin: 8pt 0 10pt 0; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; max-height: 118mm; }
figcaption { font-size: 8.6pt; color: #444; margin-top: 3pt; text-align: left; }
blockquote { margin: 6pt 0; padding-left: 8pt; border-left: 2pt solid #c9d3e0; color: #444; }
.appendix table { font-size: 7.4pt; }
.refs p { text-align: left; margin-bottom: 2.5pt; padding-left: 18pt; text-indent: -18pt; font-size: 9.2pt; }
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
    return bool(re.fullmatch(r"[\s+\-−0-9.,%±\[\]]+", cell)) and any(ch.isdigit() for ch in cell)


def table_html(rows: list[str]) -> str:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = cells[0], cells[2:]
    numcol = [i > 0 and all(is_num(r[i]) for r in body if i < len(r)) for i in range(len(head))]
    cls = lambda i: ' class="num"' if i < len(numcol) and numcol[i] else ""  # noqa: E731
    out = ["<table><thead><tr>"] + [f"<th{cls(i)}>{inline(c)}</th>" for i, c in enumerate(head)]
    out.append("</tr></thead><tbody>")
    for r in body:
        out.append("<tr>" + "".join(f"<td{cls(i)}>{inline(c)}</td>" for i, c in enumerate(r)) + "</tr>")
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
    head = (f'<h1 class="title">{html.escape(meta.get("title", ""))}</h1>'
            f'<div class="meta"><strong>{html.escape(meta.get("author", ""))}</strong> · {html.escape(meta.get("course", ""))}</div>'
            f'<div class="meta">Repository: {repo_html}</div>'
            f'<div class="meta">Built {dt.date.today().isoformat()}</div>{banner}')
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
