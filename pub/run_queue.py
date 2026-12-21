"""One command for all prepared publication-track jobs, in order. Safe to re-run: finished steps are skipped,
and each job stops cleanly (exit 3) if free RAM drops below its limit; re-run later to continue.

Usage (from practical/):   ../project/.venv/Scripts/python.exe pub/run_queue.py
                           ... pub/run_queue.py --only smoke_b32      (one step)
                           ... pub/run_queue.py --list                (show steps and whether done)
Log: logs/pub_queue.log
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
R = ROOT / "results/pub"


def swap_flag(model: str) -> list[str]:
    f = R / f"smoke_{model}.json"
    return [] if not f.exists() or json.loads(f.read_text())["use_y_swap"] else ["--no-y-swap"]


def val_done(model: str) -> bool:
    return any(R.glob(f"openshape_{model}*_val.json"))


STEPS = [  # name, command builder, done check, time ESTIMATE (not measured yet)
    ("smoke_b32", lambda: [PY, "pub/smoke_openshape.py", "b32", "128"], lambda: (R / "smoke_b32.json").exists(), "~2 min"),
    ("val_b32", lambda: [PY, "pub/run_openshape_val.py", "--model", "b32"] + swap_flag("b32"), lambda: val_done("b32"), "~10-30 min"),
    ("smoke_g14", lambda: [PY, "pub/smoke_openshape.py", "g14", "128"], lambda: (R / "smoke_g14.json").exists(), "~3 min"),
    ("val_g14", lambda: [PY, "pub/run_openshape_val.py", "--model", "g14"] + swap_flag("g14"), lambda: val_done("g14"), "~20-60 min"),
    ("dttd_convert", lambda: [PY, "pub/convert_dttd.py"], lambda: (ROOT / "data/processed/dttd2_objects.h5").exists(), "~20-40 min"),
    ("dttd_ours", lambda: [PY, "pub/run_dttd_gate.py", "--save-x"], lambda: (R / "dttd_ours_x_all.json").exists(), "~25 min"),
    ("dttd_openshape_b32", lambda: [PY, "pub/run_openshape_val.py", "--model", "b32", "--split", "dttd_all"] + swap_flag("b32"),
     lambda: any(R.glob("openshape_b32*_dttd_all.json")), "~5 min"),
    ("dttd_gate_cv", lambda: [PY, "pub/dttd_gate_cv.py"], lambda: (R / "dttd_gate_cv.json").exists(), "~5 min"),
    ("shift_analysis", lambda: [PY, "pub/analyse_shift.py", "--x"], lambda: (R / "shift_analysis.json").exists(), "~2 min"),
    # 12 Dec follow-ups (measured: 5.7 min, 17.5 min, 1.5 min)
    ("gate_seeds", lambda: [PY, "pub/export_gate_seeds.py"], lambda: (ROOT / "models/gate_seed4.npz").exists(), "~6 min"),
    ("dttd_extra_tests", lambda: [PY, "pub/dttd_extra_tests.py"], lambda: (R / "dttd_extra_tests.json").exists(), "~2 min"),
    # 17 Dec: OpenShape on the TRAINING split (to fit OpenShape + colour fusion), then the fusion and label-free checks
    ("train_b32", lambda: [PY, "pub/run_openshape_val.py", "--model", "b32", "--split", "train"] + swap_flag("b32"),
     lambda: any(R.glob("openshape_b32*_train.json")), "~10 min"),
    ("train_g14", lambda: [PY, "pub/run_openshape_val.py", "--model", "g14", "--split", "train"] + swap_flag("g14"),
     lambda: (R / "openshape_g14_train.json").exists(), "~16 min"),
    ("os_colour_fusion", lambda: [PY, "pub/openshape_colour_fusion.py"], lambda: (R / "openshape_colour_fusion.json").exists(), "~10 min"),
    ("label_free", lambda: [PY, "pub/label_free_check.py"], lambda: (R / "label_free_check.json").exists(), "~5 min"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--wait", action="store_true",
                    help="if a job stops for low RAM, wait and resume the same step (from its cache) when RAM is back")
    ap.add_argument("--resume-gb", type=float, default=2.0, help="free RAM needed before resuming (with --wait)")
    ap.add_argument("--max-wait-h", type=float, default=12.0)
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from pub import guard
    guard.low_priority()  # child jobs inherit below-normal priority
    log = ROOT / "logs/pub_queue.log"
    log.parent.mkdir(exist_ok=True)
    for name, cmd, done, eta in STEPS:
        if args.list:
            print(f"{name:14s} {'DONE' if done() else 'todo'}  (time: {eta}, an estimate, not measured)")
            continue
        if args.only and name not in args.only:
            continue
        if done() and not args.only:
            print(f"[queue] {name}: done, skip")
            continue
        if name == "dttd_convert" and not (ROOT / "pub/convert_dttd.py").exists():
            print("[queue] dttd_convert: converter not written yet, skip")
            continue
        t_wait = time.time()
        while True:
            c = cmd()
            print(f"[queue] {name} ({eta}): {' '.join(c[1:])}", flush=True)
            t0 = time.time()
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M')} {name}: {' '.join(c[1:])}\n")
                f.flush()
                r = subprocess.run(c, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                                   env={**os.environ, "PUB_MIN_FREE_GB": str(args.resume_gb)} if args.wait else None)
            print(f"[queue] {name}: exit {r.returncode} after {(time.time() - t0) / 60:.1f} min (details in logs/pub_queue.log)", flush=True)
            if r.returncode != 3 or not args.wait:
                break
            if time.time() - t_wait > args.max_wait_h * 3600:
                print(f"[queue] waited {args.max_wait_h} h for RAM; giving up", flush=True)
                return
            print(f"[queue] {time.strftime('%H:%M')} low RAM ({guard.free_gb():.1f} GB free): waiting, will resume "
                  f"{name} from its cache when {args.resume_gb} GB is free", flush=True)
            while guard.free_gb() < args.resume_gb:
                time.sleep(120)
        if r.returncode == 3:
            print("[queue] stopped: not enough free RAM. Free memory and run the same command again.")
            return
        if r.returncode != 0:
            print("[queue] stopped on error; see the end of logs/pub_queue.log")
            return
    if not args.list:
        print("[queue] finished. Results: results/pub/")


if __name__ == "__main__":
    main()
