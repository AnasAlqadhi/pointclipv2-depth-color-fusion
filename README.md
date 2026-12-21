# YZM5110 Practical Project: START HERE

**Course:** YZM5110 Multimodal Learning, Fall 2026 · **Student:** Anas Alqadhi · **Weight:** 30%, individual
**Due: Wednesday 23 December 2026 (Week 12).** Report PDF + public repository (pinned tag) + demo with a recording.
**Repository:** https://github.com/AnasAlqadhi/pointclipv2-depth-color-fusion (tag `practical-v1`) · **Final report:** `submission/Alqadhi_YZM5110_Practical.pdf` (source and builder in `report/ieee_access/`).

**Topic (chosen by Anas, 10 Dec 2026):** reliability-aware fusion of depth (geometry), colour (appearance) and
language for zero-shot object recognition on a robot, on real coloured scans (ScanObjectNN raw objects). It
builds on the research project in `../project/` (PointCLIP V2 pose robustness).

## Any chat (Claude, Antigravity, Codex, anyone): read in this order
1. **`STATUS.md`**: where we are right now (✅ done · ⏳ in progress · 👉 Anas's step). Read this first.
2. **`TASKS.md`**: every step to the submission, with owner, status and output file. Work from here.
3. `PLAN.md`: the design: user, modalities, contribution, experiments, schedule.
4. `BRIEF.md`: the course brief, word for word as pasted. When in doubt, the brief wins.
5. `AGENTS.md`: the rules for every model in this folder. They are not optional.
6. `DATA.md`: where every dataset file came from, its checksum, format and splits.
7. `DECISIONS.md`: what was decided, when, by whom and why.
8. `WORK_LOG.md`: append-only diary of every working session and run.
9. `docs/PUBLICATION_TRACK.md`: what would make this publishable (Anas wants this kept in mind).

When you finish a working session: update `STATUS.md`, tick `TASKS.md`, add a row to `WORK_LOG.md`, and add a
row to `../AI_USE.md` (the course requires AI use to be disclosed).

## Folder map
| Path | What | In git? |
|---|---|---|
| `README.md`, `STATUS.md`, `TASKS.md`, `PLAN.md`, `BRIEF.md`, `AGENTS.md`, `DATA.md`, `DECISIONS.md`, `WORK_LOG.md` | project management | yes |
| `data/raw/` | `object_dataset.zip` (10.35 GB, official) and `check.txt` (official MD5 list) | **no** (licensed) |
| `data/meta/` | official split and label files from the ScanObjectNN GitHub repo, pinned commit | **no** (dataset files) |
| `data/processed/` | compact converted objects (xyz + rgb + labels), made by `scripts/convert_raw.py` | **no** |
| `scripts/` | one script per step or experiment | yes |
| `src/` | the system: loader, colour projection, CLIP wrapper, corruptions, reliability gate | yes |
| `models/gate_seed0.npz` | the frozen gate (737 weights) used by the demo | yes |
| `results/` | saved tables, predictions, figures | small files yes |
| `report/` | report draft, figures, final report source (`report/ieee_access/`) | yes |
| `pub/`, `results/pub/` | post-freeze study (DTTD-Mobile, OpenShape, label-free check): code and saved results, report Section VII | yes (no data) |
| `submission/` | final report PDF + editable .docx | yes (drafts no) |
| `demo/` | `demo.py` (one scan end to end), cases, output pictures, synthetic example scan | yes |
| `SETUP.md` | install, data access, every command in order, seeds, limits | yes |
| `FREEZE.md` | the frozen design, approved by Anas before the single test run | yes |

## Run it
See `SETUP.md`. Quick check without the dataset: `scripts/make_example_scan.py` then
`demo/demo.py --npz demo/example_table.npz`.

## Environment
- Dev laptop (Windows 11, RTX 5070 8 GB). Reuses the research project's Python: `../project/.venv`
  (Python 3.12, PyTorch 2.11 cu128; `torch.cuda.is_available()` was True on 10 Dec 2026).
- Anas teaches on this laptop: keep jobs light, at low priority, and check free RAM first (15 GB total).
