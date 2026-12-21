"""Check that every number in paper_source.md appears in a saved result or project file.

Prints each number that is not found anywhere in results/, results/pub/, pub/ANALYSIS_NOTES.md, the course
report draft, DATA.md or FREEZE.md, with its sentence, so each one can be checked by hand. Numbers that are
plain counts written in words, section numbers, years and reference details are skipped.
Usage (from practical/): ../project/.venv/Scripts/python.exe report/ieee_access/check_numbers.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
src = (ROOT / "report/ieee_access/paper_source.md").read_text(encoding="utf8")
src = src.split("!refs")[0]                               # reference entries hold page numbers, not results
files = [*ROOT.glob("results/**/*.md"), *ROOT.glob("results/**/*.json"), ROOT / "pub/ANALYSIS_NOTES.md",
         ROOT / "report/REPORT_DRAFT.md", ROOT / "DATA.md", ROOT / "FREEZE.md", ROOT / "pub/convert_dttd.py",
         ROOT / "pub/openshape_wrapper.py", ROOT / "WORK_LOG.md"]
files = [f for f in files if f.exists() and "superseded" not in str(f) and "codecheck" not in f.name]
corpus = "\n".join(f.read_text(encoding="utf8", errors="replace") for f in files)
corpus_nums = set(re.findall(r"\d[\d,]*\.?\d*", corpus.replace("−", "-")))
corpus_nums |= {n.replace(",", "") for n in corpus_nums}
# json stores fractions (0.3807...) where the paper writes percentages (38.1)
for m in re.findall(r"0\.\d{3,}", corpus):
    v = float(m) * 100
    corpus_nums |= {f"{v:.1f}", f"{v:.0f}"}

missing = {}
for sent in re.split(r"(?<=[.;:])\s+|\n", src):
    for n in re.findall(r"(?<![\w.])\d[\d,]*\.?\d*", sent.replace("−", "-")):
        n = n.rstrip(".,")
        if n in corpus_nums or n.replace(",", "") in corpus_nums or len(n.replace(",", "")) <= 1:
            continue
        missing.setdefault(n, sent.strip()[:140])
print(f"{len(missing)} numbers not found in the result files (check each by hand):")
for n, s in missing.items():
    print(f"  {n:>8}  | {s}")
