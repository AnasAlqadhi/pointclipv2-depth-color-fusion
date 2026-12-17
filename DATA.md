# DATA: provenance, checksums, format, splits

No dataset file is ever committed to git (`data/` is gitignored).

## ScanObjectNN raw objects (main dataset)
- **Licence / access:** Anas completed the official ScanObjectNN Terms of Use registration on 14 Nov 2026
  (`https://forms.gle/ZZRnnmaUdwfRucoy7`) and received the official archive address. Another user must register
  themselves; this repository does not grant access.
- **Source:** `https://hkust-vgd.ust.hk/scanobjectnn/raw/object_dataset.zip` (the `http://` address redirects there).
- **Size:** 10,347,060,333 bytes (10.35 GB). It unpacks to 24.5 GB, but we never unpack all of it.
- **Official MD5:** `6598920ed6dcc7078cc25a6bca226bc3` (from the official `raw/check.txt`, saved as `data/raw/check.txt`).
- **Downloaded to:** `data/raw/object_dataset.zip`. Started 10 Dec 2026, approved by Anas. MD5 check: see `WORK_LOG.md`.
- **Contents** (read from the zip's central directory on 10 Dec 2026): 8,705 `.bin` entries, all deflate-compressed.
  Each object has a main file `object_dataset/<class>/<scene>_<id>.bin` (9.80 GB compressed in total), plus
  `_indices.bin` (0.50 GB) and `_part.bin` (0.05 GB). One stray `*_bug.bin` (6 KB) exists.
- **Per-point format** (official README, github.com/hkust-vgd/scanobjectnn): the file is float32. The first float
  is the number of points m, then m × 11 floats: `x y z nx ny nz r g b instance_label semantic_label`.
- **What the main file holds:** the object with its surrounding background (the OBJ_BG-style variant). The
  instance label lets us separate the object from the background (object-only).

## Official split and label files
Fetched from github.com/hkust-vgd/scanobjectnn, folder `training_data/`, commit
`533e7e3bdca5a53825807136e5b9edd13f1cf34b` (saved in `data/meta/SOURCE_COMMIT.txt`).
| File | What |
|---|---|
| `data/meta/main_split.txt` | `<scene>_<id>.bin <label> [t]`; `t` marks test. 2,902 objects: 587 test, 2,315 train |
| `data/meta/object_labels.txt` | `scene object_id class instance_label` (2,902 rows) |
| `data/meta/shape_names_ext.txt` | class names; label integer = line order from 0 |
| `data/meta/README.md` | the official FAQ: label order confirmed; mask −1 = background |

Class ids: bag 0, bin 1, box 2, cabinet 3, chair 4, desk 5, display 6, door 7, shelf 8, table 9, bed 10,
pillow 11, sink 12, sofa 13, toilet 14.

**Download check:** finished 10 Dec 2026 14:39, 10,347,060,333 bytes, MD5 `6598920ed6dcc7078cc25a6bca226bc3`,
an exact match with the official `check.txt`.

**587 vs 581 test objects (checked 10 Dec):** the raw split has 2,902 objects (587 test / 2,315 train). The h5
release used in the research project has 2,890 (581 / 2,309). By class, the h5 test file lacks 1 bag and 5 box,
and the h5 train file lacks 5 box and 1 table. So the h5 release dropped 12 objects; which exact objects, and why,
is not documented in the official FAQ. Consequence: numbers in this project are on the raw 587-object test set and
are **not directly comparable** to the research project's OBJ_BG / OBJ_ONLY numbers (581 objects, 2,048 points).

**Scene overlap in the official split (checked 10 Dec):** 524 of the 587 test objects come from scenes that also
have training objects; only 63 test objects come from scenes with no training objects. The frozen zero-shot
branches never train, but the gate does, so this must be stated as a limitation. A scene-disjoint test subset
(63 objects) could be reported as an extra check (decision for Anas, see DECISIONS.md).
**Decided (D5):** it is reported. The list is `splits/test_scene_disjoint.txt` (63 objects, fixed 10 Dec from the split
files only). It covers 13 of 15 classes (no bag, no desk; several classes have only 1–3 objects), so it is a
rough check with wide intervals, not a per-class result.

## Validation split (made 10 Dec, `scripts/make_val_split.py`)
From the 2,315 training objects, grouped by scene so that no scene appears in both train and validation.
Rule fixed in advance: first seed (from 0) giving every class at least 5 validation objects, with scenes added
until at least 20% of the training objects are in validation. Result: seed 0; 1,851 train objects (470 scenes),
464 validation objects (116 scenes); smallest validation class: bag 13. Files: `splits/train_val_split.txt`
(one row per training object) and `splits/train_val_split.json` (per-class counts). Committed to git (object
names only, no data).

## Converted file (`data/processed/scanobjectnn_rgb.h5`, made 10 Dec by `scripts/convert_raw.py`)
621 MB, gzip, one chunk per object. Read straight from the zip, so the CRC32 of every entry was checked too.
Rows follow `data/meta/main_split.txt` order. Datasets:
`obj_xyz` (float32), `obj_rgb` (uint8 0–255), `obj_normal` (float16), `obj_count`: object-only points;
`bg_xyz`, `bg_rgb`, `bg_mask` (True = object point), `bg_count`: object + background points;
`label`, `is_test`, `file`, `scene`, `class_names`. Each set is randomly subsampled (seed 0) to at most 8,192
points; rows are zero-padded past `*_count`. Coordinates are the raw scan coordinates (not normalised).

Measured on 10 Dec (`results/data_check.json`, `data/processed/scanobjectnn_rgb.summary.json`):
- 2,902 objects converted, 0 problems (no missing file, no class mismatch, no size error).
- Points per raw file: min 2,091, median 83,374, max 2,735,037. Object points: min 1,221, median 45,572.
  266 objects have fewer than 8,192 object points (all kept); 12 have fewer than 2,048; none fewer than 1,024.
- All coordinates finite. RGB range 0–255; mean colour over objects (R, G, B) = (105.7, 94.4, 83.2); median
  within-object colour std 39.7; median 18% of an object's points are near-grey.
- Object share of the object+background set: median 66%, min 2.7%, max 100%.
- The 464 validation objects are all present and none are test objects.
- Visual check: `results/figures/data_examples_rgb.png` (8 training objects, two projections each).

## Already on disk from the research project (not re-downloaded)
`../project/data/scanobjectnn/` (h5, xyz only, byte-verified against the official `h5_files.zip` on 14 Nov 2026)
and `../project/data/modelnet40_ply_hdf5_2048/`. They have no colour, so they are reference only.
