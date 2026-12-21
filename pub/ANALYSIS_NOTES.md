# Publication track: analysis notes (draft by Claude, 12 Dec 2026)

> 12 Dec, 10:10: all DTTD numbers are now on **real iPhone frames only** (2,180 objects, 100 scenes). An earlier
> version mixed in 1,406 synthetic objects (converter bug, WORK_LOG 12 Dec); those results are kept in
> `results/pub/superseded_with_synthetic/` and are not used here.

Every number here is measured and logged in `WORK_LOG.md`; the tables are in `results/pub/`.
The course report is frozen and does not use any of this. Interpretation is a first draft for Anas to check;
the paper angle is his decision.

## 1. What was run
| Run | Data | Output (`results/pub/`) |
|---|---|---|
| OpenShape PointBERT B/32-RGB and bigG/14-RGB, zero-shot, 22 conditions | ScanObjectNN validation (464) | `openshape_b32_noswap_val.md`, `openshape_g14_val.md` |
| Our depth + colour branches with the frozen gate, 21 conditions | DTTD-Mobile real, 2,180 objects, 18 classes | `dttd_ours_x_all.md` |
| OpenShape B/32 on the same DTTD objects | DTTD-Mobile real | `openshape_b32_noswap_dttd_all.md` |
| Branch confidence vs accuracy; gate inputs vs training range | ScanObjectNN val vs DTTD | `shift_analysis.md` |
| Same gate retrained on DTTD (scene-disjoint 5-fold, 5 seeds) | DTTD-Mobile real | `dttd_gate_cv.md` |
| All 5 frozen gate seeds; few-label recalibration; scene-bootstrap intervals | DTTD-Mobile real | `dttd_extra_tests.md` |
| OpenShape + our colour branch with the same kind of gate (fitted on ScanObjectNN train; and on DTTD, 5-fold) | ScanObjectNN val; DTTD real | `openshape_colour_fusion.md` |
| Label-free check: can a broken branch be spotted from its own predictions? | ScanObjectNN val; DTTD real | `label_free_check.md` |

## 2. Findings
**F1. On ScanObjectNN, a 3D foundation model beats our whole zero-shot pipeline.**
Validation means, seen / unseen conditions: OpenShape B/32 42.6 / 41.9, bigG 47.4 / 47.8; our frozen gate
33.1 / 33.3. OpenShape also loses less when colour comes from another object (−8.8 and −4.8 pp vs −15.0 pp).
Caveat: OpenShape is pre-trained on large 3D datasets; our method uses only 2D CLIP and a 737-parameter gate.

**F2. On real phone scans of new objects, our CLIP colour branch beats OpenShape B/32.**
DTTD real, means without camera-off, seen / unseen: our colour branch 23.8 / 22.5, OpenShape B/32 18.0 / 17.7
(chance 5.6). Clean: 30.1 vs 23.1. True in every condition except conflict.
Caveat: only OpenShape's smallest model can run on DTTD (bigG text features exist only for ScanObjectNN classes).

**F3. The frozen gate does not transfer to the new sensor.**
DTTD real, clean: frozen gate 19.1, colour 30.1, depth 7.1 (near chance), oracle 35.0. Seen / unseen means:
gate 14.3 / 12.7 vs colour 23.8 / 22.5. The gate gives depth a mean weight of 0.67 and moves further towards
depth when depth is corrupted (depth noise levels 1–3: 0.76, 0.80, 0.84): the wrong direction.
Not a seed accident: all 5 frozen gates (seeds 1–4 trained exactly like seed 0, on ScanObjectNN training data)
fail the same way, clean 17.1 ± 1.6 (range 14.2–19.1), depth weight 0.72 ± 0.03. Seed 0 is the best of the five.
5-seed mean − colour, clean: −13.1 pp, 95% CI [−16.9, −9.2] (scene bootstrap).

**F4. Why: the depth branch becomes more confident while becoming almost useless.** (`shift_analysis.md`)
| clean | ScanObjectNN val | DTTD real |
|---|---|---|
| depth accuracy | 30.4 | 7.1 |
| depth mean max-probability | 0.24 | 0.32 |
| depth confidence separates right from wrong (AUROC; 0.5 = none) | 0.79 | 0.68 |
| colour more confident than depth | 67% | 40% |
The gate's inputs on DTTD stay inside its training range (depth inputs: 0% beyond 3 standard deviations), so
nothing looks unusual to it; only the cross-branch disagreement (JS) is often out of range (30%). Consistent with
the known result that model confidence is unreliable under distribution shift (Ovadia et al., NeurIPS 2019; to be
read and cited by Anas).

**F5. Trained on the new sensor, the same gate works, and beats both branches (small but significant).**
Scene-disjoint 5-fold on DTTD real (`dttd_gate_cv.md`): clean 32.0 vs colour 30.1, +1.9 pp, 95% CI
[+0.3, +3.7] (10,000 scene resamples); seen / unseen means 24.9 / 23.3 vs colour 23.8 / 22.5. It puts only
0.13 weight on depth. A confidence-only gate trained the same way equals colour exactly (30.1 / 23.8 / 22.5),
so the small gain comes from the view-agreement, cross-branch and colour-statistics inputs.
With scene-bootstrap intervals: seen mean +1.1 [+0.1, +2.3] (significant), unseen mean +0.7 [−0.1, +1.7] (not).
The oracle is still 3.0 pp above it on clean [+2.1, +4.0], so per-object weighting has more to give.

**F6. A few labels on the new sensor only find "switch depth off"; the small gain needs many labels.**
(`dttd_extra_tests.md`; labelled objects from the training scenes of the same 5 folds, 10 random draws)
| labels per class | constant weight | frozen gate + 1 bias | gate retrained on these labels |
|---|---|---|---|
| 1 (≈18 objects) | 30.1 | 30.1 | 28.8 |
| 5 (≈90) | 30.1 | 30.1 | 29.8 |
| 10 (≈180) | 30.1 | 30.1 | 30.4 |
| all training scenes (≈1,740) | | | 32.0 (F5) |
Clean accuracy; colour only is 30.1. Both one-number fixes choose "colour only" in every draw (weight 0; bias
around −40, i.e. the gate switched off), so even 1 label per class removes the whole failure of F3 (+11 pp).
A gate retrained on 10 labels per class only ties colour (+0.2 [−1.0, +1.6]); beating colour needs the full
training scenes. So: detecting the failure is cheap; real fusion gains on this sensor are small and data-hungry.

**F7. With OpenShape as the 3D branch, the gate trained on ScanObjectNN DOES transfer to the phone.**
(`openshape_colour_fusion.md`; gate = same design, 18 inputs, fitted on the ScanObjectNN training split; 5 seeds)
| clean | OpenShape only | colour only | equal weights | gate | oracle |
|---|---|---|---|---|---|
| ScanObjectNN val, B/32 | 49.1 | 32.1 | 50.0 | 51.4 | 60.1 |
| ScanObjectNN val, bigG | 55.2 | 32.1 | 55.8 | 56.6 | 67.0 |
| DTTD real, B/32, gate from ScanObjectNN as is | 23.1 | 30.1 | 31.1 | **31.9** | 43.3 |
| DTTD real, B/32, gate trained on DTTD (5-fold) | 23.1 | 30.1 | 31.1 | **32.4** | 43.3 |
- ScanObjectNN: the gate adds a little to OpenShape (B/32 clean +2.2 [+0.8, +3.8], seen +1.0 [+0.2, +1.9];
  bigG clean +1.5 [+0.3, +2.8], seen +0.6 [+0.1, +1.2]; object bootstrap). Colour adds little to a strong 3D model.
- DTTD, transferred gate: 31.9 vs our depth-view frozen gate 19.1. It shifts its weight towards colour on its own
  (OpenShape weight 0.80 on ScanObjectNN, 0.50 on DTTD). vs OpenShape alone +8.8 [+6.0, +11.6]; vs colour alone
  +1.7 [−1.0, +4.8] (not significant). Seen / unseen means 24.7 / 23.4 vs colour 23.8 / 22.5.
- DTTD, gate trained on DTTD: beats colour everywhere, clean +2.2 [+0.3, +4.3], seen +2.6 [+1.4, +3.9], unseen
  +1.9 [+0.9, +3.1] (scene bootstrap). The best result on DTTD so far.
- Plain equal weights are also strong on DTTD (31.1 / 24.3 / 23.7): OpenShape and colour make different mistakes.
So the F3 failure is caused by our depth-view branch collapsing on the phone data, not by the gate idea.

**F8. The depth failure is visible WITHOUT labels: depth predicts almost one class for everything.**
(`label_free_check.md`) Spread = entropy of the predicted-class histogram / log K (1 = all classes used).
| clean | accuracy | mean max-prob. | spread | most-predicted class share |
|---|---|---|---|---|
| ScanObjectNN val, depth | 30.4 | 0.24 | 0.62 | 26% |
| DTTD real, depth | 7.1 | 0.32 | **0.15** | **86%** |
| DTTD real, colour | 30.1 | 0.33 | 0.66 | 41% |
| DTTD real, OpenShape B/32 | 23.1 | 0.45 | 0.86 | 17% |
- Over all 149 (data × branch × condition) points, spread follows accuracy better than confidence does
  (Spearman +0.66 vs +0.56 for mean max-probability).
- Rule "a branch is broken if spread < τ", τ = 0.51 chosen on ScanObjectNN validation only (from just 4 broken
  cases there, so τ is rough), applied unchanged to DTTD: 23 of 28 broken branch-conditions flagged, 3 of 34
  working ones flagged by mistake. Depth is flagged in all 21 DTTD conditions.
- Zero-label fusion (pre-set rule: one branch flagged → use the other; otherwise the frozen gate): clean 30.1,
  seen 21.0, unseen 22.5, vs frozen gate 19.1 / 14.3 / 12.7. It loses under low light, where both branches are
  flagged and it falls back to the frozen gate. A variant written after seeing this (both flagged → keep the less
  collapsed branch) gives 30.1 / 23.6 / 22.5; it is post-hoc and must be reported as such.
- Caveat: spread depends on how many classes the data contain and how balanced they are.

## 3. What it adds up to (draft)
1. A reliability gate trained on one sensor fails silently on another when one of its branches collapses: the
   collapsed branch looks confident and its inputs stay in range (F3, F4).
2. The collapse is easy to detect: from unlabelled predictions (F8) or with one label per class (F6).
3. The gate idea itself transfers when the branches stay healthy: with OpenShape as the 3D branch, the
   ScanObjectNN gate works on the phone data (F7). Trained on the phone data, gating beats both branches (F5, F7).
This is a clear, testable claim with real-sensor evidence and intervals.

## 4. Tests
Done 12 Dec: all 5 frozen seeds (F3), few-label recalibration (F6), scene-bootstrap intervals (F3–F6,
`dttd_extra_tests.md`). OpenShape B/32 − colour, clean −7.1 [−11.4, −2.6], seen −5.7 [−9.3, −2.1], unseen −4.8
[−8.0, −1.6] (F2 holds with intervals).
Done 17 Dec: OpenShape on the ScanObjectNN training split (B/32 4.0 min, bigG 13.5 min), OpenShape + colour
fusion (F7, 4.8 min), label-free check (F8, 0.3 min).
Still open: a second real dataset (OmniObject3D needs Anas's OpenXLab account). Not done on purpose: bigG on
DTTD (10 GB text model; DECISIONS D11).

## 5. Paper angle (decided 17 Dec, DECISIONS D10)
**Diagnostic:** "Reliability gating for zero-shot multi-view recognition fails silently under sensor shift when
a branch collapses; the collapse is detectable without labels; with healthy branches the gate transfers."
Evidence F3–F8. Workshop or SIU level now; a second real dataset would make it a full conference paper.
Secondary result: CLIP colour views beat OpenShape B/32 on real phone scans (F2), and the two fuse well (F7).
