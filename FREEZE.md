# FREEZE (approved by Anas, 10 Dec 2026)

Approved in chat with the words "Approve freeze". Content below is FREEZE_PROPOSAL.md as approved, unchanged.
SHA-256 of the approved proposal: e4bbf3e32aaafb209168ad955be9774e87dff170c12df6b8418acc76d2ae0315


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
7c0bdaa3e81dd6e37775aba1510dace3d58b2fee7df783e36263bdfaaa96d39c *results/val/selection.json
ab0c496f1e52554c55e32223fe3a2870e0351587d1b846f7edbb1152fa7cf58d *scripts/run_test.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 *src/__init__.py
bd38f9dbcb9bc0cded7f557c343e1aa694e7b40833712ff765d7cea2e46d4021 *src/corruptions.py
cf32cab09306d5b5278a9e80ce383223e977e53a78c5c107d8f4d7a2a1aa10fa *src/data.py
db76f4a1ca1fa07d25513660077bd93bf82dae407f21ce018a5829752df94408 *src/encoder.py
05739fa2c8441bb67e3dc71f97273ebfca162c991f9e6f205ee18c9636ecc6c9 *src/fusion.py
2d9f297671f950272c808c0c662fa68cd92604fd39035b18fa32b92dea08cd6b *src/gate.py
ecaecbc2f24f5880aa065bdc784a2786bc2ba60df839897fbe178dba98b6badd *src/render.py
7d8fbab17525c139aa984cc572547bce2a2ea6bf3b90f4686ed9c4eb9b0df668 *scripts/run_val.py
49c0c86b22b2a7a6861e24eb5a73e4140af68cc30c85bd1bdca7c7ee414ec9ac *scripts/encode.py
