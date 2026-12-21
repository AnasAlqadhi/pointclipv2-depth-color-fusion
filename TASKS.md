# TASKS: every step to the 23 December submission

Status: ✅ done · ⏳ in progress · ⬜ not started · ⛔ blocked
Owner: **C** = Claude (or another model) · **A** = Anas himself · **AG** = could be delegated to Antigravity with a brief
Tick a task only when its output exists and has been checked. Put notes or blockers in the Notes column.

## Phase 0: setup and data (10–11 Dec)
| # | Task | Owner | Status | Output | Notes |
|---|---|---|---|---|---|
| T01 | Choose direction | A | ✅ | `DECISIONS.md` D1 | Option 1, depth + colour, 10 Dec |
| T02 | Project folder, brief, plan, tracking files | C | ✅ | `README.md`, `PLAN.md`, `BRIEF.md`, `STATUS.md`, this file | |
| T03 | Download official `object_dataset.zip` (10.35 GB) | C | ✅ | `data/raw/object_dataset.zip` | finished 14:39, 10,347,060,333 bytes |
| T04 | Verify MD5 against official `check.txt` (`6598920ed6dcc7078cc25a6bca226bc3`) | C | ✅ | row in `WORK_LOG.md` | exact match |
| T05 | Fetch official split and label files (pinned commit) | C | ✅ | `data/meta/` | commit 533e7e3b |
| T06 | Converter: read main `.bin` files from the zip; keep xyz, rgb, normals, instance/semantic labels; object-only mask; save compact files | C | ✅ | `scripts/convert_raw.py`, `data/processed/scanobjectnn_rgb.h5` (621 MB) | 2,902/2,902 converted, 0 problems, 180 s; seed 0; max 8,192 points per set |
| T07 | Data checks: 2,902 objects, 15 classes, split counts (train 2,315 / test 587), colour range, object-mask sanity, render a few examples | C | ✅ | `scripts/check_data.py`, `results/data_check.json`, `results/figures/data_examples_rgb.png` | all checks pass; 587 vs 581 explained in DATA.md; up axis looks like +Y (confirm in T17) |
| T08b | Fix the list of 63 scene-disjoint test objects (D5) from the split files only | C | ✅ | `splits/test_scene_disjoint.txt` | made 10 Dec before any model output |
| T08 | Validation split from training objects, grouped by scene (no scene in both) | C | ✅ | `splits/train_val_split.txt`, `.json`; `scripts/make_val_split.py` | seed 0; 1,851 train / 464 val objects; 470 / 116 scenes; every class ≥ 13 val objects |
| T09 | Git repo (local) + first commit | C | ⏳ | `.git` | repo initialised and files staged 10 Dec; first commit waits for Anas's OK |
| T10 | Public GitHub repository | A + C | ✅ | URL in `README.md` | public 21 Dec: https://github.com/AnasAlqadhi/pointclipv2-depth-color-fusion |

## Phase 1: problem and novelty (10–13 Dec)
| # | Task | Owner | Status | Output | Notes |
|---|---|---|---|---|---|
| T11 | User, intended use, measurable success criteria, fixed **before** any test run | A (C drafts) | ⏳ | `PLAN.md` §1 → report §1 | draft exists; Anas rewrites |
| T12 | Search the closest alternatives: papers, tools, tutorials (PointCLIP / V2, CLIP2Point, ULIP / ULIP-2, OpenShape, Uni3D, RGB-D fusion, quality-aware / missing-modality fusion) | C | ✅ | `docs/LITERATURE.md` | draft 10 Dec, marked AI-compiled; ⚠ items still to verify in full text |
| T13 | Comparison table: can do / falls short / how we differ | C | ✅ | `docs/LITERATURE.md` → report §2 | draft table + draft novelty statement; key finding: QMF (ICML 2023) is the closest fusion idea, so a QMF-style energy weighting is a baseline |
| T14 | Read the 3–4 core papers (list in `docs/LITERATURE.md`) | A | ⬜ | Anas's own notes | |
| T15 | Novelty statement, 4 questions from the brief, in his own words | A | ⬜ | report §2 | |
| T16 | Check the course slides for topics we should connect to (fusion, missing modality, CLIP) | C / AG | ✅ | note in `docs/LITERATURE.md` | slides weeks 1–6 checked; links in report §5 (W1 p57, W3 pp8–26, W4 pp10–33, W5 pp23–24) |

## Phase 2: baselines (12–14 Dec)
| # | Task | Owner | Status | Output | Notes |
|---|---|---|---|---|---|
| T17 | Port the depth branch (PointCLIP V2 projector + frozen CLIP ViT-B/16) from `../project/src` | C | ✅ | `src/render.py` (depth), `src/encoder.py` + tests | upstream projection imported unchanged from the pinned checkout |
| T18 | Colour branch: project coloured points to the same views; frozen CLIP | C | ✅ | `src/render.py` (colour) + `tests/test_render.py` | pixel-aligned with depth; checked by eye: `results/figures/render_examples_val.png` |
| T19 | Feature cache: encode every object once per branch (val + test), so later steps are cheap | C | ✅ | `scripts/encode.py` → `data/cache/{train,val}/` | train + val, 20 conditions each, 770 MB; test waits for FREEZE.md |
| T20 | Prompt choice on validation only | C | ✅ | D7 | templates fixed a priori (D7); a template comparison on validation is optional |
| T21 | Depth only, colour only (validation) | C | ✅ | `scripts/run_val.py` → `results/val/` | `results/val/table.md`: depth 30.4 / colour 32.1 on clean val |
| T22 | Simple fusion: equal-weight average; one fixed weight tuned on validation; QMF-style energy weighting (no training) | C | ✅ | same | average 32.3, fixed 0.65 → 34.9, QMF-style energy 30.4 (collapses to depth) on clean val |
| T23 | Learned-fusion control: linear probe on concatenated features (learns, but no reliability signals) | C | ✅ | same | closed-set probe 79.6 clean val, but 33.3 under conflict |

## Phase 3: the contribution (15–17 Dec)
| # | Task | Owner | Status | Output | Notes |
|---|---|---|---|---|---|
| T24 | Corruption generators: colour missing, low light, colour shift, depth noise, point dropout, partial cut (occlusion), random yaw, conflict (colour from another object) | C | ✅ | `src/corruptions.py` + tests | seen/unseen fixed in D6 before training |
| T25 | Reliability signals per branch: max prob, margin, entropy, view agreement, pose agreement | C | ✅ | `src/gate.py` (signals) + tests | 4 groups: conf, views, cross, colour |
| T26 | Reliability gate (logistic / small MLP) trained on training split with corruptions; tuned on validation; 5 seeds | C | ✅ | `src/gate.py`, `scripts/run_val.py` | zero-shot gate selected on val (MLP h32, L2 1e-4); closed-set heads+gate tried: no gain (`results/val/heads_table.md`) |
| T27 | Pose gating: align with the bounding box only when views disagree | C | ⛔ | `src/pose_gate.py` | dropped: not part of the frozen design (FREEZE.md); listed as future work |
| T28 | **Freeze the design** (write it in `DECISIONS.md` before the test run) | A + C | ✅ | `DECISIONS.md` | FREEZE.md written 10 Dec after Anas's OK (D8), with file hashes |

## Phase 4: evaluation on the test split (18–20 Dec)
| # | Task | Owner | Status | Output | Notes |
|---|---|---|---|---|---|
| T29 | Clean test: all systems, on the official 587 and on the 63 scene-disjoint objects (D5) | C | ✅ | `results/test_clean.json` | `results/test/table.md` (587 + 63), run once 10 Dec |
| T30 | Unimodal comparison (what colour adds, what depth adds) | C | ✅ | table | in `results/test/table.md` |
| T31 | Ablation: gate without each signal group; without pose gating | C | ✅ | table | ablations in `results/test/table.md`: each group removed changes clean/seen/unseen means by ≤0.5 pp |
| T32 | Missing / corrupted / conflicting inputs, seen and unseen types, several severities | C | ✅ | `results/test_corruptions.json` | seen + unseen conditions, 3 levels |
| T33 | Resources: latency per object, GPU memory, image encodings, gate cost | C | ✅ | `results/resources.json` | `results/resources.json` |
| T34 | Repeats and statistics: 5 gate seeds, paired bootstrap intervals | C | ✅ | in tables | `results/test/stats.md`: 5 seeds, paired bootstrap over objects |
| T35 | Failure analysis: confusion pairs, renders of failed objects, why | C | ✅ | `results/failures/` | `results/failures/analysis.md`, `results/figures/fig_failure_examples.png` |
| T36 | Scripts that regenerate every table and figure | C | ✅ | `scripts/make_tables.py`, `scripts/make_figures.py` | tables: `run_val.py`, `run_test.py`; figures: `analyse_test.py`, `make_diagram.py` |

## Phase 5: deliverables (21–23 Dec)
| # | Task | Owner | Status | Output | Notes |
|---|---|---|---|---|---|
| T37 | Demo: one typical object, then one degraded/failing case, showing each branch's weight | C | ✅ | `demo/` | `demo/demo.py`, 3 cases in `demo/out/`; no-data example `demo/example_table.npz` |
| T38 | Demo recording (fallback video) | A | ⬜ | video file | guide ready: `demo/RECORDING_GUIDE.md` (3-min script, commands, where to save) |
| T39 | Architecture diagram + data-flow diagram | C | ✅ | `report/figures/` | `report/figures/architecture.png` (data flow included) |
| T40 | Report draft, brief structure §1–§7, AI-use section | C drafts, A owns | ⏳ | `report/` | complete draft in `report/REPORT_DRAFT.md`; 21 Dec: full IEEE Access version in `report/ieee_access/` (all sections drafted by Claude at Anas's request); waits for Anas's read-through and edits |
| T41 | Repository: SETUP (versions, data access), exact commands, configs, seeds, small runnable example, resource needs, reproducibility limits | C | ✅ | `SETUP.md`, `README.md` | `SETUP.md`, `requirements.txt`, README updated |
| T42 | Push public + tag `practical-v1`; repo URL on report page 1 | A + C | ✅ | tag | pushed + tagged 21 Dec (tag → 6d33675) after Anas's \"Yes, push it\" |
| T43 | Build `Alqadhi_YZM5110_Practical.pdf` | C | ✅ | `submission/` | final `submission/Alqadhi_YZM5110_Practical.pdf` built 21 Dec (11 pages) from `report/ieee_access/` |
| T44 | Read the whole report, check numbers, rehearse the demo | A | ⬜ | | |
| T45 | Upload report + repo link to the course system | A | ⬜ | | by 23 Dec |

## Publication track (Anas, 10 Dec: keep publishability in mind). Details: `docs/PUBLICATION_TRACK.md`
| # | Task | Owner | Status | Output | Notes |
|---|---|---|---|---|---|
| P1 | Shuffled-signal control + oracle weight upper bound | C | ✅ | in `run_val.py` / test tables | shuffled control 25.7/25.5 (gate really uses the signals); oracle 39.7/40.2 |
| P2 | Held-out-classes test of the class-agnostic gate | C | ✅ | extra table | gate on unseen classes 13.6 vs average 13.4: advantage mostly does not transfer (`results/val/extra.md`) |
| P3 | Significance: paired bootstrap / McNemar vs each baseline | C | ✅ | in tables | gate vs QMF-like +0.6 to +1.3 pp, intervals above 0 (optimistic); vs fixed +6.3 to +6.8 pp |
| P4 | Real degraded scans from our robots (normal vs dim light) | A + C | ⬜ | new data | after the course; needs lab time |
| P5 | Second dataset (OmniObject3D or DTTD) | A + C | ✅ DTTD | `results/pub/dttd_ours_all.md`, `openshape_b32_noswap_dttd_all.md` | DTTD v1 gone (404); DTTD v2 = 14 GB, no low light → Anas decides; OmniObject3D needs Anas's OpenXLab account |
| P6 | Colour-point foundation model (ULIP-2 / OpenShape) under the same corruptions | C | ✅ OpenShape | `results/pub/openshape_*_val.md` | OpenShape code + weights downloaded 11 Dec; smoke test waits for free RAM; then validation runs |
| P7 | Follow-up tests on DTTD: all 5 frozen seeds, few-label recalibration, scene-bootstrap intervals | C | ✅ 12 Dec | `results/pub/dttd_extra_tests.md` | F3, F6 in `pub/ANALYSIS_NOTES.md` |
| P8 | OpenShape + colour fusion with the gate; label-free failure check | C | ✅ 17 Dec | `results/pub/openshape_colour_fusion.md`, `label_free_check.md` | F7, F8; paper angle decided (DECISIONS D10) |
| P7 | Compare with MVF-PointCLIP and AUAF | C | ⬜ | | after the course; read both first |
| P8 | Re-run the novelty search before writing a paper | C | ⬜ | | |

