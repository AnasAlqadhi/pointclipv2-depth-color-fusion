---
title: "Reliability-aware fusion of depth and colour for zero-shot robot object recognition from coloured scans"
author: "Anas Alqadhi"
course: "YZM5110 Multimodal Learning · Practical Project · Fall 2026"
repository: "https://github.com/AnasAlqadhi/pointclipv2-depth-color-fusion (tag practical-v1)"
---

## Abstract
A robot that names objects from an RGB-D scan has two kinds of evidence: geometry and colour. It does not know
which one is reliable at the moment. A dark camera, a noisy or sparse scan, an occluded object, or colour that
belongs to another object each hurt one modality but not the other.

**What we built.**
- Starting point: PointCLIP V2, which recognises 3D objects zero-shot by projecting geometry into depth images
  for a frozen CLIP model.
- Colour branch: we add a colour branch rendered from the same scan and the same viewpoints, pixel-aligned with
  the depth images.
- Gate: a 737-parameter reliability gate reads 21 class-agnostic signals (confidence, agreement across views,
  agreement between branches, colour statistics). For each object it decides how much to trust depth versus
  colour. CLIP stays frozen.

**Protocol.** All choices were made on a scene-grouped validation split. The design was then frozen, and the
official ScanObjectNN test split (587 real scanned objects) was evaluated once.

**Results.**
- **Clean scans:** the gate reaches 38.0% zero-shot accuracy, against 25.0% for depth only, 33.6% for colour
  only and 29.8% for averaging the two.
- **Failures:** across ten kinds of failure, including four never seen in training, it beats every fixed fusion
  rule by 6–8 points (paired bootstrap intervals above zero).

**Limits.**
- It is only about 1 point better than a learned confidence-only gate in the style of QMF; that difference is
  significant only for seen failures.
- It does not transfer to unseen classes.
- It adds nothing on top of trained per-branch heads.
- It fails when the colour comes from another object.

**Post-freeze check on a real phone sensor** (DTTD-Mobile, 2,180 objects; §6.6). The frozen gate fails silently:
the depth branch collapses to near chance while staying confident, and the gate ends 11.1 points below colour
alone. The collapse is visible without labels, and the gate design works again when the 3D branch is healthy.

The system costs 41 ms per object on a laptop GPU.

## 1. Problem, intended use and measurable success criteria
**Intended use.**
- **User:** a mobile robot with an RGB-D sensor in homes or offices.
- **Task:** name indoor objects (chair, table, sofa, bin, ...) from a scan of the object: a point cloud with a
  measured colour for every point.
- **What the robot has:** the scan, the list of class names, and whether its camera is switched on.
- **What it does not have:** labelled examples for every class it may meet, or knowledge of which input is
  currently reliable.

**Why reliability matters.** In use, the evidence is often unreliable:
- the camera image is dark or tinted;
- the depth is noisy, sparse or partly hidden;
- the object is turned or surrounded by background;
- the colour belongs to another object (a calibration or association error).

**Success criteria.** Fixed in writing before the test run (`FREEZE.md`):
1. **Clean scans:** the fused system is more accurate than the better single modality and than averaging the two.
2. **Failures never seen in training:** it stays more accurate than static fusion, and is never more than
   5 points below the better single branch in any group of unseen failures.
3. **Cost:** latency per object and GPU memory are measured and reported.

## 2. Closest alternatives and novelty statement
Table 1 compares the closest alternatives.

**Table 1. Closest alternatives.**

| work | what it does | where it falls short for this setting | how this work differs |
|---|---|---|---|
| PointCLIP [1], PointCLIP V2 [2] | zero-shot 3D recognition: project geometry to depth images, classify with frozen CLIP | geometry only, so a bad scan has no fallback; V2's released prompts and view weights were tuned on test labels (our earlier course project) | adds a pixel-aligned colour branch and per-object reliability weighting; every choice on validation |
| CLIP2Point [3] | pre-trains an image–depth alignment to narrow the depth-vs-photo gap | geometry only; extra pre-training | keeps CLIP frozen; uses the scan's measured colour for the photo-like view |
| DiffCLIP [4] | generates photo-like images from depth with a diffusion model, then applies CLIP | colour is generated, not measured; heavy inference | uses the sensor's measured colour with cheap rendering; latency measured |
| ULIP-2 [5], OpenShape [6], Uni3D [7] | large 3D encoders aligned to CLIP; coloured points as one input | colour is a fixed input channel; per-object trust in shape vs colour is not modelled; large-scale pre-training | modalities stay separate and are weighted per object; tested with missing, degraded and conflicting colour |
| QMF [8] | late fusion weighted by each modality's energy-based uncertainty; theory for dynamic over static fusion | trained unimodal networks on other tasks; quality signal is per-modality confidence | frozen zero-shot 3D branches; adds view-agreement and cross-branch signals; a QMF-style weighting and a learned confidence-only gate are our baselines |
| TMC [9] | evidential (Dirichlet, Dempster–Shafer) multi-view fusion | trained; later work reports sensitivity to conflicting views | conflict tested explicitly (colour from another object) |
| Ma et al. [10] | show that multimodal transformers degrade when a modality is missing | image–text; not sensors | missing, degraded and conflicting colour reported against the best single branch |

**Novelty statement.**
1. **Unresolved problem.** The projection-based zero-shot 3D methods use geometry only. The 3D models that use
   colour fuse it as a fixed input. Neither decides how much to trust shape versus colour for this object, right
   now, when the camera may be dark, the scan sparse or occluded, or the two disagree.
2. **What we develop:**
   - a second branch that renders the scan's measured colour from the same viewpoints as PointCLIP V2's depth
     images, pixel-aligned with them, into the same frozen CLIP;
   - a small class-agnostic gate that, per object, turns cheap reliability signals into weights for the two
     branches.
3. **Why multimodal.** Shape and colour fail under different conditions: darkness hurts colour, while sparse or
   noisy scans hurt shape. A combination can therefore stay useful when one of them is not.
4. **The test:**
   - **Baselines:** each single branch, averaging, a validation-tuned fixed weight, QMF-style weighting, a learned
     confidence-only gate and a shuffled-input control.
   - **Conditions:** clean scans, failures seen in training, and failures never seen.
   - **Contribution check:** an ablation of each signal group.
   - **Protocol:** the official test split, evaluated once after a written freeze.

## 3. Modalities, data, access and ethics
**Data: ScanObjectNN** [11], raw object release.
- **Source and access:** official `object_dataset.zip`, 10.35 GB, MD5 checked. Access follows the dataset's terms
  of use, accepted on 14 Nov 2026. The data is not redistributed; the repository explains how to request it.
- **Size:** 2,902 real scanned indoor objects in 15 classes, with per-point colour.
- **Official split:** 2,315 training and 587 test objects.

**Preparation** (`scripts/convert_raw.py`).
- Each object's points are taken from its scene using the official instance labels (object only).
- Objects are stored with at most 8,192 points.
- Object sizes: at least 1,221 points, median 45,572.
- At run time, 2,048 points per object are sampled with a fixed seed. The 12 objects with fewer points are
  sampled with replacement.

**Splits.**
- **Validation:** 464 training objects from 116 scenes, held out by scene (seed 0). The remaining 1,851 objects
  from 470 scenes train the gate.
- **Scene overlap:** the official split is not scene-disjoint. 524 of the 587 test objects share a scene with a
  training object.
- **Extra check:** we therefore also report the 63 test objects whose scenes contain no training object
  (decision D5). They cover 13 of the 15 classes.
- **Note:** the h5 release lacks 12 objects present in the raw release, so our numbers are not directly
  comparable with papers that use the h5 files.

**Modalities and their roles.**
- **Geometry (depth).** The unchanged PointCLIP V2 projection [2] renders 10 depth images of 224×224 from the
  2,048 points (upstream commit 17df8a26).
  - Role: shape evidence that does not depend on light.
- **Appearance (colour).** Our renderer (`src/render.py`) projects the same points with their measured colours
  from the same 10 viewpoints, so colour and depth pixels line up.
  - The nearest point wins a pixel.
  - Holes are filled with a 7×7 max-pool on depth that carries colour along, followed by light smoothing.
  - The background is white.
  - Role: evidence about material and texture that geometry lacks.
  - Alignment is checked by a test: the silhouette overlap with the depth image is above 0.8.
- **Language.** Class names inside the prompts "a depth map of a {}." (depth) and "a photo of a {}." (colour) are
  encoded by the CLIP text encoder.
  - Role: lets the system recognise classes without class-specific training.
  - The prompts were fixed in advance (decision D7) and never tuned.

**Training vs deployment.** The input is the same in both: a coloured scan. Whether the camera is on is known
at deployment, so with the camera off the gate gives depth full weight. All other failures are unknown to the
system.

**Ethics.** The scans show furniture in rooms, with no people. The main risk is a robot acting on a wrong
recognition. We therefore report failure cases plainly, including one the system does not detect.

## 4. Architecture, learning method and implementation
![Figure 1. Data flow. Grey: frozen; green: the only trained part.](figures/architecture.png)

**Branch scores.**
- CLIP ViT-B/16 [12] encodes each view, frozen.
- For each class, the branch score is the PointCLIP V2 score with uniform view weights:
  100/√10 times the sum over the 10 views of the cosine between the view feature and the class text feature.
- Scores become probabilities with one temperature per branch, fitted on clean training objects by negative
  log-likelihood [13]: depth 3.12, colour 3.94.

**Reliability signals** (21 per object; none depends on the class identity).
- **Confidence**, per branch: maximum probability, margin, entropy, energy [14].
- **View agreement**, per branch: the share of the 10 views that agree with the branch decision, the mean
  per-view entropy, and the mean pairwise similarity of the view features.
- **Cross-branch:** whether the two decisions agree, the Jensen–Shannon divergence between them, and each
  branch's probability for the other's choice.
- **Colour statistics** of the input points: brightness, spread, saturation.

**Gate.**
- An MLP (21→32→1, sigmoid; 737 parameters) outputs w, the weight for depth.
- The fused prediction is w·log p_depth + (1−w)·log p_colour.
- **Training:** the gate is the only learned part. It is trained on the 1,851 training objects under clean
  scans and the seen failures (camera off, low light, depth noise, sparse scan, rotation; three levels each),
  using the negative log-likelihood of the fused prediction (Adam, learning rate 3·10⁻³, 60 epochs, batch 256).
- **Selection on validation:** the hidden size (0 or 32) and L2 (10⁻⁴, 10⁻³, 10⁻²) were chosen by mean
  validation accuracy over the seen conditions. The choice was hidden 32 with L2 10⁻⁴.
- **Seeds:** five training seeds (0–4) are reported.

**Closed-set track** (validation only; §6.4).
- One linear head per branch on the mean view feature.
- The gate is trained on out-of-fold head outputs from 5 scene-grouped folds, so it does not learn from
  over-confident heads.
- A learned linear probe on both branches' mean features (early fusion) serves as the closed-set reference.

**Implementation.**
- **Stack:** PyTorch 2.11, CUDA 12.8, one laptop GPU (8 GB).
- **Caching:** CLIP features for every object and condition are computed once and cached, so all methods are
  compared on identical features.
- **Tests:** 30 automated tests check, among other things, the colour renderer, that `view_logits` equals the
  upstream computation, the corruption levels, and the gate.
- **Reproducibility:** `SETUP.md` lists every command, version and seed.

## 5. Experimental protocol, baselines and controls
**Protocol.**
- Every design choice was made on validation, using the seen conditions only.
- The design was then written down and frozen (`FREEZE.md`, with file hashes) and approved by the author.
- Only then was the test split encoded and evaluated, once. Analyses run afterwards change no choice and are
  labelled post-freeze.

**Conditions** (decision D6). Corruptions are applied to the 2,048 points before rendering, with a fixed seed
per object.
- **Seen in gate training:**
  - Clean.
  - Camera off.
  - **Low light:** colour gain 0.35, 0.15 or 0.06, plus noise.
  - **Depth noise:** Gaussian, 1%, 2% or 4% of the object size.
  - **Sparse scan:** keep 50%, 25% or 10% of the points.
  - **Rotation:** about the vertical axis, up to 30°, 90° or 180°.
- **Never seen in training or selection:**
  - **Colour shift:** per-channel gain of up to ±15%, ±30% or ±50%.
  - **Occlusion:** a random side removed, 20%, 35% or 50% of the points.
  - **Background clutter:** the surrounding background points kept.
  - **Conflicting colour:** the colour views come from an object of a different class.

**Baselines.**
- **Simple reference systems:** depth only (PointCLIP V2), colour only, average (w = 0.5), and a fixed weight
  tuned on clean validation (w = 0.65).
- **Prior reliability fusion:** a QMF-style energy weighting without training [8], and a learned confidence-only
  gate (QMF-like) that has the same architecture as ours but only the confidence signals.
- **Closed-set reference:** a linear probe trained on labels of all 15 classes. It is not zero-shot and is shown
  for scale.

**Controls.**
- **Shuffled inputs:** the same gate with its input signals shuffled across objects. This tests whether the gate
  really reads reliability.
- **Oracle upper bound:** the best of 11 fixed weights per object, chosen with the label.
- **Ablation:** removing each signal group in turn.
- **Held-out classes** (validation).

**Statistics.**
- Learned rows are the mean of 5 seeds.
- Differences use a paired bootstrap over objects: 10,000 resamples, 95% intervals, with each object's accuracy
  averaged over the conditions of a group.
- Metric: top-1 accuracy.

**Link to the course material.** Several design choices follow the lectures directly.
- **Fusion type.** The system is late fusion of two prediction paths (Week 3, pp. 8–10), with a learned gate
  that decides how much each stream contributes (Week 3, p. 22).
- **Testing the gate.** Week 3, p. 23 warns that gate weights only suggest a hypothesis, which must be tested by
  intervening on the evidence. That is why we report the weights (Figure 3) next to tests that add noise,
  remove inputs or swap them (the failure conditions and the shuffled-input control).
- **Calibration.** Branch scores are calibrated with a temperature before fusion, so neither branch dominates
  just because of its scale (Week 3, p. 26; Week 4, p. 20).
- **Zero-shot classes.** Classes enter as prompt texts in CLIP's shared space (Week 4, pp. 10 and 33).
- **Conflict.** Week 1, p. 57 asks for an explicit conflict policy ("estimate reliability per sample") and
  warns against averaging contradictions into confidence. Our gate is such a per-sample policy, and §6.5 shows
  where it still fails.
- **Splits.** The scene-grouped validation split and the single test run follow Week 5, pp. 23–24: split by
  the original unit, and give training, validation and test different jobs.

## 6. Results, resources and failure analysis
All numbers in §6.1–6.3 come from the single test run after the freeze (`results/test/`). §6.5 is a post-freeze
analysis that changes no choice. §6.4 is validation only.

### 6.1 Main result
**Table 2. Test accuracy (%), 587 objects.** Seen and unseen columns average all levels. The full per-condition
table is in Appendix A.

| method | clean | seen failures | unseen failures |
|---|---|---|---|
| depth only (PointCLIP V2) | 25.0 | 21.6 | 21.5 |
| colour only (ours, same views) | 33.6 | 23.3 | 24.5 |
| average | 29.8 | 23.4 | 24.0 |
| fixed weight (tuned on validation) | 27.6 | 22.2 | 22.4 |
| QMF-style energy weighting | 25.0 | 21.6 | 21.5 |
| learned confidence-only gate (QMF-like) | 36.9 | 28.9 | 29.6 |
| **reliability gate (ours)** | **38.0** | **29.6** | **29.9** |
| control: gate with shuffled inputs | 29.2 | 23.3 | 23.2 |
| oracle per-object weight (upper bound) | 42.8 | 35.3 | 36.1 |
| closed-set probe (labels of all classes) | 77.3 | 73.4 | 65.8 |

![Figure 2. Test accuracy per condition (587 objects). * = never seen in training.](../results/figures/fig_accuracy_by_condition.png)

**Significance** (gate minus baseline, in points, 95% paired bootstrap interval; Appendix B).

| baseline | clean | seen | unseen |
|---|---|---|---|
| average | +8.2 [+5.5, +10.9] | +6.3 [+4.6, +8.0] | +5.8 [+4.1, +7.6] |
| fixed weight | +10.4 [+7.6, +13.2] | +7.5 [+5.9, +9.1] | +7.4 [+5.6, +9.2] |
| colour only (better single branch) | +4.4 [+2.1, +6.9] | +6.3 [+4.3, +8.4] | +5.3 [+3.6, +7.2] |
| QMF-like gate | +1.1 [−0.2, +2.6] | +0.7 [+0.1, +1.3] | +0.2 [−0.4, +0.9] |
| shuffled-input control | +8.8 [+6.2, +11.4] | +6.4 [+4.9, +7.9] | +6.6 [+5.1, +8.2] |

**What the table shows.**
- **Colour helps.** Colour alone beats depth alone on clean test scans (33.6% vs 25.0%), but the two fail on
  different objects. Simple fusion does not exploit this: averaging (29.8%) is below colour alone. The
  validation-tuned fixed weight (w = 0.65, leaning towards depth) is worse still (27.6%): the weight that
  scored best on clean validation did not carry over to test.
- **The gate does exploit it.** It is the only zero-shot method above the better single branch on clean scans.
  It beats every fixed rule under seen and unseen failures, with all intervals above zero.
- **It reads reliability, not a hidden prior.** With shuffled inputs the gain disappears.
- **Most of the gain comes from learning a per-object weight at all.** The learned confidence-only gate gets
  nearly the same accuracy. Our extra signals add about 1 point, which is significant only for seen failures.
- **QMF-style weighting without training does not help.** Its weights saturate, so it reduces to depth only.

**Scene-disjoint check** (63 objects from scenes with no training object; Appendix A). The order is the same:
- gate 40.3% clean, against colour only 39.7%, average 34.9% and depth only 20.6%;
- intervals against average and fixed weight stay above zero for the failure groups;
- the clean-scan difference against colour only is not significant on so few objects.

**Success criteria.**
1. **Met.** The gate beats the better single branch, +4.4 [+2.1, +6.9], and averaging on clean scans.
2. **Met.** It beats static fusion under every unseen failure group. Its largest gap to the better single branch
   is −3.1 points (conflicting colour, against depth only), inside the 5-point limit.
3. **Reported** in §6.3.

### 6.2 Ablation and what the gate does
- **Ablation.** Removing any one signal group changes the clean, seen-mean and unseen-mean accuracy by at most
  0.5 points (Appendix A). The groups carry overlapping information, and no single group is needed.

![Figure 3. Gate weight on depth per condition (test, seed 0).](../results/figures/fig_gate_weight.png)

- **The gate acts as a per-object switch.** On clean scans the mean depth weight is 0.50, but for most objects
  it is close to 0 or 1.
- **It reacts to darkness.** It shifts towards depth as light falls (mean 0.58, 0.75 and 0.80 for low light 1–3),
  and depth gets full weight with the camera off.
- **It barely reacts to rotation, occlusion or colour shift** (means 0.48–0.54). Under these conditions the two
  branches are degraded in similar ways.
- **It keeps what each branch gets right.** On clean scans it keeps 39 of the 46 objects only depth gets right,
  and 84 of the 96 only colour gets right.

### 6.3 Resources
`results/resources.json`; dev laptop with an RTX 5070 Laptop GPU, at below-normal priority.

| part | cost |
|---|---|
| rendering + CLIP for 20 images (both branches) | 41.2 ms per object |
| of which the colour branch | 18.8 ms per object |
| peak GPU memory | 1.8 GB |
| reliability signals | < 0.6 ms per object |
| gate | 737 parameters, < 0.001 ms per object |

The colour branch doubles the image encodings, which is the main cost. The gate itself costs almost nothing.
One object takes 37–43 ms end to end in the demo, after warm-up.

### 6.4 Validation-only findings (reported for honesty; not test results)
- **Significance over seeds.** On validation, the gate beats the QMF-like gate by +0.6 to +1.3 points and the
  fixed weight by +6.3 to +6.8 points in each of 5 seeds, with every interval above zero. These intervals are
  optimistic, because they resample objects × conditions.
- **Held-out classes.** We trained the gate on 8 classes and evaluated it on the other 7 (193 validation objects):

  | gate | seen mean | unseen mean |
  |---|---|---|
  | trained on the 8 other classes | 13.6% | 13.7% |
  | trained on all classes | 17.6% | 18.3% |
  | averaging (no gate) | 13.4% | 13.0% |

  No gate variant transferred clearly: MLP or logistic, all signals or confidence only. The gate partly learns
  which branch suits which kind of object, so "works on new classes" is **not** supported.
- **Closed-set track** (trained linear heads per branch + gate; `results/val/heads_table.md`):

  | method | seen mean | unseen mean |
  |---|---|---|
  | heads + gate | 73.1% | 64.9% |
  | heads + gate, shuffled inputs | 73.2% | 64.1% |
  | heads, fixed weight | 72.6% | 66.7% |
  | early-fusion probe (best) | 75.6% | 66.1% |

  With trained heads, the gate adds nothing. Its value is limited to the zero-shot setting.

### 6.5 Failure analysis
Post-freeze; `results/failures/analysis.md`.

**(i) Both branches wrong.** 344 of the 587 clean test objects are wrong in both branches, and fusion repairs
none of them.
- Cabinet, display and sink are never recognised by either branch.
- The most common errors are cabinet→box (39) and display→box (28).
- The main limit is therefore zero-shot CLIP on rendered scans of boxy furniture, not the fusion.

![Figure 4. Gate, clean test scans: confusion matrix (row-normalised).](../results/figures/fig_confusion_gate_clean.png)

**(ii) Conflicting colour is not detected.**
- When the colour views come from another object, agreement between branches falls from 40% to 12%, but the mean
  depth weight only rises from 0.50 to 0.56.
- The reason: the branches already disagree on 60% of clean scans, so disagreement is not a usable warning sign.
- The gate is 3.1 points below depth only here.
- The closed-set probe fails too, falling from 77.3% to 35.8%.
- Detecting a sensor that is confidently wrong remains open.

![Figure 5. Example objects: depth and colour views, branch decisions and gate weight.](../results/figures/fig_failure_examples.png)

### 6.6 Post-freeze check on a real phone sensor (DTTD-Mobile)
Run after the freeze; nothing in §6.1–6.5 was changed by it, and the ScanObjectNN test split was not used again.
Code `pub/`, results `results/pub/`, details `pub/ANALYSIS_NOTES.md`.

**Data.** DTTD-Mobile [16]: RGB-D videos from an iPhone 14 Pro (noisy, low-resolution LiDAR depth). Real frames
only, every 30th frame, masks eroded by 8 pixels, points within 0.20 m of the object's median depth. Result: 2,180
coloured objects, 100 scenes, 18 household classes (chance 5.6%). Same pipeline, prompts, temperatures and
failures; no clutter condition. Seen means exclude camera off. Intervals: paired bootstrap over scenes.

**Table 3. Accuracy (%) on DTTD-Mobile.**

| method | clean | seen failures | unseen failures |
|---|---|---|---|
| depth only | 7.1 | 6.9 | 7.0 |
| colour only | 30.1 | 23.8 | 22.5 |
| average | 19.5 | 16.4 | 15.3 |
| frozen gate (ScanObjectNN, seed 0) | 19.1 | 14.3 | 12.7 |
| gate retrained on DTTD (5-fold, by scene) | 32.0 | 24.9 | 23.3 |
| oracle per-object weight | 35.0 | 27.0 | 26.7 |
| OpenShape B/32 alone [6] | 23.1 | 18.0 | 17.7 |

**What it shows.**
- **The frozen gate fails silently.** Depth falls to near chance, yet the gate still gives it a mean weight of
  0.67 and is 11.1 [7.7, 14.4] points below colour alone. All five frozen seeds fail the same way.
- **Why the gate does not notice.** The depth branch becomes *more* confident (mean top probability 0.24 → 0.32)
  while its accuracy falls (30.4% → 7.1%). Its inputs stay inside the range seen in training, which agrees with
  the known result that confidence is unreliable under dataset shift [17].
- **Retraining on the new sensor fixes it.** The same gate trained on DTTD scenes is +1.9 [+0.3, +3.7] points
  above colour alone on clean scans. One label per class already lets a one-number fix fall back to colour.
- **The gate idea transfers when the 3D branch is healthy.** With OpenShape as the 3D branch, the gate trained on
  ScanObjectNN reaches 31.9% on DTTD (colour 30.1%); trained on DTTD it beats colour in all three groups
  (+2.2, +2.6 and +1.9 points, intervals above zero).
- **The collapse is visible without labels.** On DTTD the depth branch predicts the same class for 86% of objects
  (26% on ScanObjectNN). A spread threshold set on ScanObjectNN validation (τ = 0.51, from only four broken cases)
  flags depth in all 21 DTTD conditions; a zero-label fallback rule gives 30.1% clean, against 19.1% for the
  frozen gate.

## 7. Demo
`demo/demo.py` runs one scan end to end: render, CLIP, signals, gate, answer. It saves a picture of the views,
each branch's top classes and the gate weight. Three prepared cases (`demo/out/`) follow the brief: a typical
working example first, then degraded and failing ones.
1. **Table.**
   - Clean scan: colour is trusted (w = 0.03) and the answer is right.
   - Same table with a dark camera: the gate switches to depth (w = 1.00) and the answer stays right.
2. **Bag.**
   - Clean scan: colour corrects depth's mistake.
   - Camera off: depth alone is wrong.
3. **Box with another object's colour.** The gate trusts the wrong colour (w = 0.00) and answers "bag". This is
   the known failure.

The demo reproduces the gate weights of the test run exactly. A synthetic scan lets anyone run it without the
licensed data. A screen recording of the three cases is submitted with this report as a fallback.

![Figure 6. Demo case 1: the same table, clean and with a dark camera.](../demo/out/typical_then_low_light.png)

## 8. Limitations and conclusions
**Limitations.**
- **Low absolute accuracy.** Zero-shot accuracy is low (38% on clean scans), and several classes are never
  recognised. When labels for all classes exist, a closed-set probe is far more accurate (77.3%), but it is not
  zero-shot and also breaks on conflicting colour.
- **Small gain over a simpler gate.** The gain over a learned confidence-only gate is about 1 point and not
  significant on clean scans or unseen failures. The benefit comes mainly from learning a per-object weight,
  not from the extra signals.
- **No transfer to new classes, and no gain with trained heads** (both validation only).
- **Conflicting colour is not detected.**
- **Scene overlap.** Most test objects share scenes with training objects. The 63-object scene-disjoint check
  agrees with the main result but is small.
- **Simulated failures; one real second sensor.** The failures in §6.1–6.5 are simulated. The real phone data of
  §6.6 changes sensor, object size and classes at once, so these effects cannot be separated.
- **Silent failure under sensor shift** (§6.6). A gate calibrated on one sensor can make fusion worse than its
  better branch on another sensor, without any warning from its inputs.

**Conclusion.** Consider a robot that must name objects without class-specific training. Rendering its measured
colour into the same views as PointCLIP V2's depth images, and learning a tiny per-object gate between the two,
gives a clear, cheap improvement over depth alone, colour alone and any fixed fusion rule. The improvement holds
under failures the gate never saw. On a different real sensor the same gate fails silently, but the failure can
be seen without labels. Future work: test one set of scenes captured with several depth sensors (for example
SUN RGB-D) to separate sensor change from class change, repeat the test with other fusion methods and 3D
encoders, and fix the label-free check in writing before it meets new sensors.

## AI assistance
Claude Code (Anthropic) did most of the work in this project under the author's direction: the code,
the experiments, the analysis and the draft of this report. The author chose the topic and the direction,
approved the design freeze and the main decisions, and is responsible for the content. Each use is logged in
the repository (`WORK_LOG.md`).

## References
[1] R. Zhang et al., "PointCLIP: Point cloud understanding by CLIP," CVPR 2022.

[2] X. Zhu et al., "PointCLIP V2: Prompting CLIP and GPT for powerful 3D open-world learning," ICCV 2023.

[3] T. Huang et al., "CLIP2Point: Transfer CLIP to point cloud classification with image-depth pre-training," ICCV 2023.

[4] S. Shen et al., "DiffCLIP: Leveraging stable diffusion for language grounded 3D classification," WACV 2024.

[5] L. Xue et al., "ULIP-2: Towards scalable multimodal pre-training for 3D understanding," CVPR 2024.

[6] M. Liu et al., "OpenShape: Scaling up 3D shape representation towards open-world understanding," NeurIPS 2023.

[7] J. Zhou et al., "Uni3D: Exploring unified 3D representation at scale," ICLR 2024.

[8] Q. Zhang et al., "Provable dynamic fusion for low-quality multimodal data," ICML 2023.

[9] Z. Han et al., "Trusted multi-view classification," ICLR 2021.

[10] M. Ma et al., "Are multimodal transformers robust to missing modality?," CVPR 2022.

[11] M. A. Uy et al., "Revisiting point cloud classification: A new benchmark dataset and classification model on real-world data," ICCV 2019.

[12] A. Radford et al., "Learning transferable visual models from natural language supervision," ICML 2021.

[13] C. Guo et al., "On calibration of modern neural networks," ICML 2017.

[14] W. Liu et al., "Energy-based out-of-distribution detection," NeurIPS 2020.

[15] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, 1993.

[16] Z. Huang et al., "Robust digital-twin localization via an RGBD-based transformer network and a comprehensive evaluation on a mobile dataset," CVPR Workshops 2025.

[17] Y. Ovadia et al., "Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift," NeurIPS 2019.

## Appendix A. Full test tables (generated by `scripts/run_test.py`)
Column names are the script names: dropout = sparse scan, yaw = rotation, low_light = low light; * = never seen in
training. Levels 1–3 are averaged.
<!-- include: ../results/test/table.md -->

## Appendix B. Paired bootstrap intervals (generated by `scripts/run_test.py`)
<!-- include: ../results/test/stats.md -->

## Appendix C. Validation table (generated by `scripts/run_val.py`)
<!-- include: ../results/val/table.md -->

## Appendix D. Per-class accuracy on clean test scans (post-freeze, `scripts/analyse_test.py`)
<!-- include-section: ../results/failures/analysis.md | ## Per-class accuracy -->
