"""American-spelling copy of the architecture diagram for the IEEE Access version (IEEE uses American English).

Runs scripts/make_diagram.py with its labels changed (colour -> color, coloured -> colored, grey -> gray) and
writes report/ieee_access/figures/architecture_us.png. The course figure is not touched.
Usage (from practical/): ../project/.venv/Scripts/python.exe report/ieee_access/make_us_diagram.py
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE.parents[1] / "scripts/make_diagram.py").read_text(encoding="utf8")
for a, b in (("coloured", "colored"), ("colour", "color"), ("grey", "gray")):
    src = src.replace(f'"{a}', f'"{b}').replace(f" {a}", f" {b}").replace(f"({a}", f"({b}")
src = src.replace('out = ROOT / "report/figures"', 'out = ROOT / "report/ieee_access/figures"')
src = src.replace('"architecture.png"', '"architecture_us.png"')
exec(compile(src, "make_diagram_us", "exec"), {"__file__": str(HERE.parents[1] / "scripts/make_diagram.py")})
