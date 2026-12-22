# STATUS: where we are

**Last updated:** 22 Dec 2026 · **Days left:** 1 (due Wed 23 Dec 2026) · **Phase:** 4 (test done) → 5 · **Plan: 80% done**

## Publication track (after the course work, does not affect the report)
- 12 Dec: all prepared runs finished (`results/pub/`, details in WORK_LOG 12 Dec).
  - ScanObjectNN validation: OpenShape beats our gate everywhere (B/32 seen/unseen 42.6/41.9, bigG 47.4/47.8;
    ours 33.1/33.3).
  - DTTD (real iPhone frames only, 2,180 objects, 18 new classes; clean): colour 30.1 beats OpenShape B/32 23.1;
    the frozen gate does NOT transfer (19.1; all 5 seeds 17.1 ± 1.6): it keeps trusting near-chance depth (7.1).
  - Same gate retrained on DTTD scenes: 32.0, +1.9 pp over colour [+0.3, +3.7]. With 1 label per class a
    one-number fix already falls back to colour (30.1); 10 per class only ties colour. Details: `pub/ANALYSIS_NOTES.md`.
- 17 Dec: OpenShape + our colour with the gate: the ScanObjectNN gate transfers to the phone data (clean 31.9
    vs colour 30.1 vs our depth-view gate 19.1); trained on DTTD it beats colour everywhere (+2.2 / +2.6 / +1.9,
    significant). Label-free: on DTTD depth predicts one class for 86% of objects, so the collapse is visible
    without labels. Details: `pub/ANALYSIS_NOTES.md` F7, F8.
- Decided 17 Dec (DECISIONS D9–D12, delegated by Anas): diagnostic paper angle; paper files stay out of the
  course commit/tag; no bigG download; DTTD may appear only in report §8 as post-freeze future work.
- 👉 Still Anas's: OmniObject3D account (second dataset) if aiming beyond a workshop/SIU paper.

## ✅ Done
- Phase 0: data downloaded and MD5-checked, 2,902 objects converted with colour, data checks, validation split (1,851 / 464), unseen-room test list (63, D5).
- Depth branch (upstream PointCLIP V2 projection, unchanged) and colour branch (ours, pixel-aligned with depth) built and tested (29 tests pass). Example renders: `results/figures/render_examples_val.png`.
- Corruptions written (dark camera, colour shift, depth noise, sparse scan, occlusion, rotation, clutter, conflict, no camera); seen/unseen fixed in advance (D6).
- Gate, reliability signals and all baselines written (`src/gate.py`, `scripts/run_val.py`).
- Literature draft + comparison table + draft novelty statement: `docs/LITERATURE.md` (AI-compiled; read the 4 core papers listed there).
- First validation numbers (clean, zero-shot): depth 30.4%, colour 32.1%, simple averaging 36.4%.

## 📊 TEST results (run once after the freeze, 10 Dec; `results/test/table.md`, `stats.md`)
- Official 587 objects: gate 38.0% clean, 29.6% seen failures, 29.9% unseen failures.
- vs simple averaging: +8.2 / +6.3 / +5.8 points, all significant. Beats every static baseline.
- vs QMF-like confidence gate: +1.1 / +0.7 / +0.2, small; significant only for seen failures.
- Shuffled-signal control: gain disappears, so the gate really uses reliability.
- 63 objects from unseen rooms: same direction (gate 40.3% clean).
- Success criteria 1 and 2 met; criterion 3 (latency, memory) to report.
- Failure: conflicting colour, gate 21.9 vs depth only 25.0.
- Closed-set learned probe: 77.3% clean, but needs labels for every class; 35.8% under conflict.

## 🔍 Post-freeze analysis (`results/failures/analysis.md`, 4 figures in `results/figures/fig_*.png`)
- The gate acts as a per-object switch (weights near 0 or 1); it moves to depth as light falls (0.58 → 0.80).
- 344/587 clean objects are wrong in BOTH branches: the zero-shot prompts are the main limit (cabinet, display, sink never recognised).
- Conflict is missed: branches already disagree on 60% of clean scans, so disagreement is not a warning sign.
- Cost: 41 ms/object for 20 images, 1.8 GB GPU; the gate is 737 parameters and nearly free.
- Report §6–§7 drafted with these numbers.

## 🎬 Demo and repository (10 Dec)
- `demo/demo.py`: one scan end to end; 3 cases in `demo/out/` (dark camera → gate switches to depth; camera off; conflict failure).
- Architecture diagram `report/figures/architecture.png`; `SETUP.md` with every command; no-data example.
- Post-freeze code changes (gate save/load, upstream path) logged; results unchanged (demo reproduces test weights).

## 📄 FINAL course paper (21 Dec) ← read this first
- `submission/Alqadhi_YZM5110_Practical.pdf` (14 pages, course format like the 18 Nov research report, brief
  structure §1–§8), built with `scripts/build_report.py --final` from `report/REPORT_DRAFT.md`. New: §6.6 phone-sensor
  study, short AI note, future work. The journal-style version stays in `report/ieee_access/` (D14).
- ✅ Tag `practical-v1` = d60ba07 (course-format PDF, restyled, 13 pages), pushed 21 Dec (approved by Anas).
- ✅ Pushed public 21 Dec (approved by Anas): https://github.com/AnasAlqadhi/pointclipv2-depth-color-fusion, tag `practical-v1` now = commit d60ba07. The link on page 1 works.
- After the course: Q2 journal plan in `docs/PUBLICATION_TRACK.md` §7 (not IEEE Access).

## 📄 IEEE Access version (21 Dec, superseded by the final paper above)
- Anas asked for the whole paper rewritten to the course brief + IEEE Access rules. Done as a draft:
  `submission/Alqadhi_YZM5110_Practical_IEEEAccess_DRAFT.pdf` (11 pages, IEEE Access Word template).
- Source `report/ieee_access/paper_source.md`; rebuild with `report/ieee_access/build_ieee_access.py`.
- The DTTD/OpenShape study is now its own post-freeze Section VII (D13, replaces D12). Frozen results unchanged.
- 👉 Anas's list: `report/ieee_access/CHECKLIST_FOR_ANAS.md` (read/edit text, placeholders, references, push, demo, upload).

## 📄 Report (11 Dec)
- `report/REPORT_DRAFT.md` complete: abstract, §1–§8, references, appendices (tables pulled from `results/`).
- `scripts/build_report.py` → `submission/Alqadhi_YZM5110_Practical_DRAFT.pdf` (13 pages, DRAFT banner).
- Placeholders left: Anas's §1, §2 novelty, §8; repo URL (after the push); demo recording.

## ⏳ Running now
- Nothing.

## 👉 Anas's steps (all at the end, as Anas asked on 11 Dec)
1. ✅ First local commit made 17 Dec (`eb0f357`, course files only; decided by Claude as delegated, D9).
2. Read QMF (and the other core papers in `docs/LITERATURE.md`).
3. Read and edit the IEEE Access draft (21 Dec; Claude drafted all sections at your request); fill the placeholders; check references.
4. ✅ Public push + tag `practical-v1` done 21 Dec.
5. ⏳ Record the demo: speak over `submission/Alqadhi_YZM5110_Practical_Demo_Silent.mp4` (see `demo/RECORDING_GUIDE.md`). The GPU is stopped again; `demo.py --cpu` works without it.
6. Read the final report PDF `submission/Alqadhi_YZM5110_Practical.pdf` (built, tag `practical-v1`).
7. Upload the PDF + demo recording + repo link by 23 Dec.
8. Rehearse the talk: `presentation/Alqadhi_YZM5110_Practical_Talk.pptx` + `TALK_SCRIPT.md` (19 slides, about 6 min).

## Next for Claude
Course work: nothing left until Anas's steps above (then: push + tag, final PDF). Paper track: waiting on
Anas's decision and the OmniObject3D account.

## ⚠️ GPU stopped again (22 Dec: code 43, no CUDA); a full Restart fixed it on 17 Dec
- After a full Restart (boot type 0x0) the NVIDIA GPU works again (it had been stopped by Windows, code 43,
  since 12 Dec). All 30 course tests pass, including the 3 GPU ones; pub tests 6 pass. The 3 demo cases run
  (first call ≈0.8 s, then ≈40–60 ms) and give byte-identical outputs to the saved ones. Ready to record.
- Tip: use Start → Power → Restart if the GPU error returns; hibernation and Shut down keep it.
- Paper-track files (`pub/`, `results/pub/`, `models/gate_seed1-4.npz`) are not staged. 👉 Anas decides whether
  they go into the course repo or stay out of the `practical-v1` tag.

## Risks to watch
- Zero-shot accuracy is low on real scans (≈30%); the story is relative gains and robustness, not a high score.
- QMF (ICML 2023) is close to our idea; our difference must be shown by the ablation (signals beyond confidence).
- Free RAM is low (~3 GB) while other programs run; batches kept small.
