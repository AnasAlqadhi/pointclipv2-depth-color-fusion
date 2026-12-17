# FREEZE PROPOSAL (draft, 10 Dec 2026): needs Anas's OK

When Anas approves, this file is copied to `FREEZE.md`. That unlocks `scripts/encode.py --split test`. After that,
nothing below may change because of a test result. Anything run later is labelled "post-freeze analysis".

## Main system (zero-shot / open-vocabulary track)
- Inputs: object-only scan, 2,048 points (per-object seed 0), up axis +Y.
- Depth branch: unchanged PointCLIP V2 projection (upstream 17df8a26), 10 views, frozen CLIP ViT-B/16, prompt
  "a depth map of a {}.", uniform view weights, temperature 3.12 (fitted on training objects).
- Colour branch: our pixel-aligned colour projection, same 10 views, CLIP normalisation, prompt "a photo of a {}.",
  temperature 3.94.
- Reliability gate: MLP (hidden 32, L2 1e-4, Adam lr 3e-3, 60 epochs, batch 256), all four signal groups, trained
  on training objects under the SEEN conditions; w = 1 when the camera is known to be off. 5 seeds (0–4).
- Why this variant: best mean validation accuracy over SEEN conditions (the rule fixed before the run,
  `results/val/selection.json`).

## Baselines and controls (all frozen as selected on validation)
depth only · colour only · average (w = 0.5) · fixed weight w = 0.65 · QMF-style energy weighting (no training) ·
learned confidence-only gate (QMF-like) · gate ablations (without conf / views / cross / colour) · shuffled-signal
control · per-object oracle (upper bound) · closed-set concatenation probe (L2 1e-5) · closed-set track (heads +
gate, heads average, heads fixed weight).

## Test conditions
clean; SEEN: no camera, low light 1–3, depth noise 1–3, sparse scan 1–3, rotation 1–3; UNSEEN: colour shift 1–3,
occlusion 1–3, clutter, conflict. Levels and seeds exactly as in `src/corruptions.py` and `scripts/run_val.py`.

## Test sets
Official test split (587 objects) as the main result; the 63 objects from unseen scenes as the D5 check
(`splits/test_scene_disjoint.txt`). Held-out-classes analysis (train classes 0–7 → test classes 8–14) reported.

## Metrics and statistics
Top-1 and macro accuracy; mean over levels; seen mean, unseen mean. 5 seeds for learned parts (mean ± std).
Paired bootstrap (10,000 resamples, seed 0) over objects for gate vs each baseline, per condition group.
Resources: latency per object (render + encode + gate), GPU peak memory, image encodings per object.

## Success criteria (from report §1) and how they will be judged
1. Clean: gate > better single branch and > average. Judged on the 587-object test, paired interval above 0.
2. Unseen failures: gate > static fusion (average and fixed weight), and not more than 5 points below the better
   single branch in any unseen condition group. (Validation already shows a failure on conflict; it will be
   reported whatever the test says.)
3. Latency and memory reported; no threshold (no robot target was set in advance).

## Already known from validation (will be reported as validation, not test)
Gate +6.5 pp over fixed weight; +0.6 to +1.3 pp over QMF-like; weak transfer to unseen classes; no benefit in the
closed-set track; fails on conflicting colour.
