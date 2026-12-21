# Publication track: RUNBOOK (read this first in any new chat)

The course submission is finished on Claude's side and **frozen**; nothing here changes it. This folder is the
publication track (`docs/PUBLICATION_TRACK.md`, tasks P5–P6 in `TASKS.md`). Prepared on 11 Dec 2026.

## Start here (after Anas has freed memory)
From `practical/` in PowerShell:

```powershell
..\project\.venv\Scripts\python.exe pub\run_queue.py --list
```

```powershell
..\project\.venv\Scripts\python.exe pub\run_queue.py
```

- **`--wait` (recommended when Anas is using the laptop):** if a job stops for low RAM, the queue waits, checks
  every 2 min and resumes the same step from its cache when 2 GB is free (`--resume-gb`, gives up after 12 h).
  Nothing restarts from zero: finished steps are skipped and finished conditions are cached.
- `--list` shows each step and whether it is done. The second command runs every unfinished step in order.
- Each job first checks free RAM (needs 2.5 GB; `PUB_MIN_FREE_GB=1.6` lowers it when Anas says go) and runs at
  below-normal priority; while running it only stops if free RAM drops below 0.5 GB. If RAM is short it stops
  cleanly ("exit 3"); free memory and run the same command again. Finished work is cached and skipped.
- Full output: `logs/pub_queue.log`. Results: `results/pub/`.
- Say when a run starts (practical/CLAUDE.md). After it ends: WORK_LOG row with the measured numbers and times,
  tick TASKS P5/P6, update STATUS, row in `../AI_USE.md`.

## The steps
| Step | What it does | Output |
|---|---|---|
| `smoke_b32` | OpenShape ViT-B/32-RGB on 128 **validation** objects; tries y/z swap on/off, colour on/off | `results/pub/smoke_b32.json` (`use_y_swap` chosen on validation) |
| `val_b32` | OpenShape B/32 on all 464 validation objects under all 22 conditions (same as our method) | `results/pub/openshape_b32_val.{json,md}`; features in `data/cache/openshape_b32/val/` |
| `smoke_g14` | same smoke test for the big ViT-bigG/14-RGB model (OpenShape's main model) | `results/pub/smoke_g14.json` |
| `val_g14` | big model on all validation conditions | `results/pub/openshape_g14_val.{json,md}` |
| `dttd_convert` | DTTD-Mobile RGB-D frames (every 30th, all 101 scenes) → coloured object point clouds, 18 object classes | `data/processed/dttd2_objects.h5` |
| `dttd_ours` | our depth + colour branches and the FROZEN gate (`models/gate_seed0.npz`) on all DTTD objects, 21 conditions (no clutter) | `results/pub/dttd_ours_all.{json,md}` |
| `dttd_openshape_b32` | OpenShape B/32 on the same DTTD objects and conditions (g14 impossible: its text features exist only for ScanObjectNN classes) | `results/pub/openshape_b32_noswap_dttd_all.{json,md}` |

Follow-up tests (12 Dec, not in the queue; CPU, from saved features):
| Command (from `practical/`) | What it does | Output |
|---|---|---|
| `../project/.venv/Scripts/python.exe pub/export_gate_seeds.py` | frozen gates for seeds 1–4, trained exactly like seed 0 on the ScanObjectNN **training** split (checks that seed 0 reproduces `models/gate_seed0.npz`); 5.7 min, needs the CLIP text model | `models/gate_seed{1..4}.npz` |
| `../project/.venv/Scripts/python.exe pub/dttd_gate_cv.py` | (re-run 12 Dec) also saves per-object results | `data/cache/dttd_ours_x/cv_preds.npz` |
| `../project/.venv/Scripts/python.exe pub/dttd_extra_tests.py` | 5 frozen seeds on DTTD; few-label recalibration (1/5/10 per class); scene-bootstrap intervals; 1.5 min | `results/pub/dttd_extra_tests.{json,md}` |

17 Dec, added to `run_queue.py` (all 4 ran in one queue, 22.6 min, no stops):
| Step | What it does | Output |
|---|---|---|
| `train_b32`, `train_g14` | OpenShape on the ScanObjectNN **training** split, all 22 conditions (4.0 and 13.5 min, GPU) | `data/cache/openshape_*/train/`, `results/pub/openshape_*_train.{json,md}` |
| `os_colour_fusion` | OpenShape + our colour branch with a gate: fitted on train, judged on val; transferred to DTTD; and 5-fold on DTTD (4.8 min) | `results/pub/openshape_colour_fusion.{json,md}` |
| `label_free` | label-free failure check and zero-label rule (0.3 min) | `results/pub/label_free_check.{json,md}` |
Both new scripts have `--code-check` (fits on validation, writes `*_codecheck` files; for testing code only, never results).

Times in `run_queue.py` are guesses until the first run measures them; write the measured ones into WORK_LOG.

## Fixed choices (decided before any OpenShape result)
- Same 2,048 points per object as our pipeline (`data.load`, seed 0), same corruption code, same partner
  objects for `conflict`. OpenShape samples 10,000 points from them with replacement (its input size).
- Missing colour = 0.4 grey (OpenShape's own convention). Conflict = nearest-point colour transfer from the
  partner object after both are centred and scaled to the unit ball.
- Text side: B/32 uses OpenAI CLIP ViT-B/32 on the plain class names; g14 uses OpenShape's own pre-computed
  OpenCLIP bigG features of the class names (from `meta_data.zip`), so the 10 GB bigG model is not needed.
- y/z swap: OpenShape's ScanObjectNN loader swaps y and z; the smoke test checks this on validation only.
- **Test split: refused.** Using test for the paper needs a new written freeze (AGENTS.md).

## What is where
| Item | Location | Licence |
|---|---|---|
| OpenShape inference code | `third_party/openshape-demo-support` (commit 70dbc29) | MIT |
| OpenShape training code (for reference) | `third_party/OpenShape_code` (commit abe5aa4) | Apache-2.0 |
| Weights, text features, CLIP B/32 | `third_party/hf_cache` (1.6 GB; loaded offline) | MIT (B/32); g14 not stated |
| DTTD-Mobile (iPhone RGB-D) | `data/external/dttd2/DTTD-Mobile.zip` (13.96 GB) | MIT |
| Wrapper, guard, runner, tests | `pub/` | ours |
All of `third_party/`, `data/`, `logs/` are gitignored. dgl is not installed: `pub/openshape_wrapper.py`
replaces its farthest-point sampler with PyTorch code (checked against a plain implementation in `pub/test_pub.py`).

## Checks that already pass (CPU only, no model loaded)
```powershell
..\project\.venv\Scripts\python.exe -m pytest -q pub\test_pub.py -p no:cacheprovider
```
6 passed (11 Dec).

## DTTD notes (checked 11 Dec on 400 frames, scratch output deleted)
- Zip: 13.96 GB, 47,668 frames, 101 scenes, 18 objects (cans, boxes, markers, fruit, snacks). Official lists cover
  29,859 frames (train 28,620, test 1,239); the rest is stored as `official_list = none`.
- 400 frames → 890 objects, all 18 classes present. Edge clean-up (mask erosion 8 px + 0.20 m depth window) was
  needed: without it an apple spanned 2.3 m in depth. After it: apple ~6–7 cm, cans 6–9 cm, cereal box ~27 cm.
- Known limit: thin markers still show 15–20 cm depth extent (background bleed at 1–2 cm wide objects).
- The gate was trained only on ScanObjectNN, so DTTD is a pure transfer test (new sensor, new classes).
- Scripts: `pub/dttd_data.py` (loader, same sampling rule as `src/data.py`), `pub/run_dttd_gate.py`
  (our method + frozen gate; same computation as `demo/demo.py` Pipeline, batched), `--split dttd_all` in
  `pub/run_openshape_val.py`. Nothing is fitted on DTTD.

## Waiting on Anas
- Free memory (≥ 2.5 GB free), then start the queue (or ask any chat to).
- OmniObject3D: create an OpenXLab account himself (Claude does not create accounts); then Claude downloads
  only the needed subset.
- Decide whether to pursue a paper and which venue (`docs/PUBLICATION_TRACK.md` §4).
