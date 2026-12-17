# SETUP: install, data, and the exact commands that produce every result

Everything below was run on one machine. Times are from that machine.
- **Machine:** Windows 11, NVIDIA RTX 5070 Laptop GPU (8 GB), 15 GB RAM.
- **Software:** Python 3.12.10, PyTorch 2.11.0 + CUDA 12.8.
- **Commands:** run from this folder. On Linux/macOS replace `.venv/Scripts/python.exe` with `.venv/bin/python`.

## 1. Install (about 10 minutes)
```
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe -m pip install -r requirements.txt
git clone https://github.com/yangyangyang127/PointCLIP_V2 third_party/PointCLIP_V2
git -C third_party/PointCLIP_V2 checkout 17df8a269c14cb1601b596b3bc19274964fbd0d9
```
- **PointCLIP V2:** the depth projection and the CLIP loader come unchanged from this upstream commit. The code
  looks for it in `$POINTCLIP_V2_DIR`, then `third_party/`, then `../project/third_party/` (the author's laptop).
  `torch_scatter` is not needed: `src/render.py` installs a small replacement.
- **CLIP ViT-B/16 weights:** about 335 MB, downloaded once by the upstream CLIP loader on first use (OpenAI's
  official address).

## 2. Smallest runnable example (no licensed data needed; about 1 minute)
```
.venv/Scripts/python.exe scripts/make_example_scan.py
.venv/Scripts/python.exe demo/demo.py --npz demo/example_table.npz
```
- **What it runs:** the full pipeline on a synthetic coloured table: render, CLIP, signals, the frozen gate
  (`models/gate_seed0.npz`), and the fused answer.
- **Output:** `demo/out/example_table.png`.
- **Expected answer:** the system calls this synthetic table a *chair*. The example only shows that the code
  runs; it is not evidence of accuracy.
- **Your own scan:** any `.npz` with `xyz` [P,3] and `rgb` [P,3] in 0..1, with y pointing up.

## 3. Data (ScanObjectNN raw objects, licensed)
1. **Register:** complete the ScanObjectNN Terms of Use form linked from github.com/hkust-vgd/scanobjectnn to
   receive the download address. This repository does not include or grant access to the data.
2. **Download:** save `object_dataset.zip` (10.35 GB) to `data/raw/`. Check
   MD5 = `6598920ed6dcc7078cc25a6bca226bc3`.
3. **Split and label files:** from that GitHub repo, commit `533e7e3bdca5a53825807136e5b9edd13f1cf34b`, folder
   `training_data/`, copy `main_split.txt`, `object_labels.txt` and `shape_names_ext.txt` to `data/meta/`.
   See `DATA.md` for every file, format and check.

Disk needed: 10.35 GB for the archive, 0.6 GB for the converted file, and about 1 GB of cached CLIP features.

## 4. Reproduce every result, in order
| step | command | time here | output |
|---|---|---|---|
| convert raw → one HDF5 file | `scripts/convert_raw.py` | 3 min | `data/processed/scanobjectnn_rgb.h5` |
| data checks + example figure | `scripts/check_data.py` | 1 min | `results/data_check.json` |
| validation split (by scene, seed 0) | `scripts/make_val_split.py` | seconds | `splits/train_val_split.*` (committed) |
| encode train and validation | `scripts/encode.py --split train --all` then `--split val --all` | 26 min | `data/cache/{train,val}/` |
| all methods on validation + selection | `scripts/run_val.py` | 24 min | `results/val/summary.json`, `table.md`, `selection.json` |
| significance + held-out classes | `scripts/val_extra.py` | 10 min | `results/val/extra.*` |
| closed-set track (heads + gate) | `scripts/run_val_heads.py` | 17 min | `results/val/heads_*` |
| gate variants on held-out classes | `scripts/val_p2_variants.py` | 3 min | `results/val/p2_variants.json` |
| **freeze** (written, approved) | `FREEZE.md` | — | unlocks the test split |
| encode test | `scripts/encode.py --split test --all` | 6 min | `data/cache/test/` |
| **the test run (once)** | `scripts/run_test.py` | 6 min | `results/test/table.md`, `stats.md`, `summary.json` |
| post-freeze analysis + figures | `scripts/analyse_test.py` | 4 min | `results/failures/`, `results/figures/fig_*`, `results/resources.json` |
| export frozen gate + demo cases | `scripts/export_gate.py` | 4 min | `models/gate_seed0.npz`, `demo/cases.json` |
| architecture diagram | `scripts/make_diagram.py` | seconds | `report/figures/architecture.png` |
| demo | `demo/demo.py --case typical_then_low_light` (also `colour_rescues_depth`, `conflict_failure`) | 1 min | `demo/out/*.png` |
| tests | `.venv/Scripts/python.exe -m pytest -q` | 15 s | 30 tests (3 need a GPU) |

- **Where settings live:** each script's top docstring states its settings. Fixed choices are in `DECISIONS.md`
  (D6, D7) and `src/corruptions.py`; selected hyperparameters are in `results/val/selection.json`.
- **Seeds:**
  - Point sampling: seed 0 per object.
  - Corruptions: seed 0, plus the object index.
  - Validation split: seed 0.
  - Learned parts: seeds 0–4.
  - Shuffled control: seed 123.
  - Bootstrap: seed 0.
- **Resources:**
  - Encoding uses at most 1.8 GB of GPU memory and takes 41 ms per object for 20 images.
  - Validation scripts need about 3 GB of free RAM.
  - The gate itself runs on the CPU in microseconds.

## 5. Reproducibility limits (honest list)
- **The test split was evaluated once,** after `FREEZE.md`. Re-running `run_test.py` gives the same numbers on
  the same machine, but they are no longer a fresh test.
- **GPU arithmetic:** float16 CLIP features and cuDNN kernels can change the last digits on other GPUs or driver
  versions; in rare cases this changes a prediction.
- **Changes after the freeze** (recorded in `WORK_LOG.md`; neither changes any result):
  - `src/gate.py`: `save_gate` and `load_gate` were added.
  - `src/render.py`: the upstream path lookup was extended (§1).
  - The demo reproduces the gate weights of the test run exactly (e.g. 0.03 and 1.00 for case 1). For this
    reason the hashes in `FREEZE.md` for these two files refer to the earlier versions.
- **Data:** the h5 release of ScanObjectNN lacks 12 objects that the raw release has (`DATA.md`). Numbers here
  are on the raw release (587 test objects), not comparable one-to-one with papers that use the h5 files.
- **Scene overlap:** 524 of the 587 test objects share a scene with training objects; the 63-object subset
  from unseen scenes is reported separately (decision D5).
