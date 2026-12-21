@title: Reliability-Aware Fusion of Depth and Color for Zero-Shot Object Recognition From Colored Scans: Robustness to Corrupted Inputs and Failure Under Sensor Shift
@author: Anas Alqadhi^{1}
@top1: Practical project report, YZM5110 Multimodal Learning, Fall 2026. Final version, December 2026.
@top2: 
@affil: ^{1}YZM5110 Multimodal Learning, Fall 2026
@stem: Alqadhi_YZM5110_Practical_journal_format_DRAFT
@footer: YZM5110 PRACTICAL PROJECT, FALL 2026
@logo: no
@corr: Repository: https://github.com/AnasAlqadhi/pointclipv2-depth-color-fusion (tag practical-v1).
@funding: Code, configurations, seeds, saved results and run instructions are in the repository. This work received no external funding.
@abstract: A robot that names objects from an RGB-D scan has two kinds of evidence, shape and color, and it does not know which one is reliable at the moment. We add a color branch to PointCLIP V2: the scan's measured point colors are rendered from the same ten viewpoints as its depth images, pixel-aligned, and classified by the same frozen CLIP model. A 737-parameter gate reads 21 class-agnostic reliability signals and sets, for each object, the weight of depth versus color. All choices were made on a scene-grouped validation split; the design was then frozen and the official ScanObjectNN test split (587 real objects) was evaluated once. On clean test scans the gate reaches 38.0% zero-shot accuracy against 25.0% for depth only, 33.6% for color only and 29.8% for averaging, and it beats every fixed fusion rule by 5.8 to 7.5 points under seen and unseen corruptions, with paired bootstrap intervals above zero. Its gain over a learned confidence-only gate is about one point and is significant only for seen corruptions. A post-freeze study on 2,180 objects from real iPhone scans shows that the frozen gate fails silently under sensor shift: the depth branch collapses to near chance while staying confident, and the gate falls 11.1 points below color alone. The collapse is visible without labels, because depth predicts one class for 86% of objects, and the gate design does transfer when the 3D branch stays healthy. The system costs 41 ms per object on a laptop GPU.
@index: CLIP, depth images, multimodal fusion, point cloud classification, reliability estimation, robot perception, sensor shift, zero-shot learning

# INTRODUCTION

Service and mobile robots must name the objects around them before they can act on them. In homes and offices the set of objects is open: a robot meets classes for which it has no labeled training data. Vision-language models such as CLIP [@clip] make zero-shot recognition possible by comparing an image with text prompts that contain class names. PointCLIP [@pointclip] and PointCLIP V2 [@pointclipv2] carry this idea to 3D: they project a point cloud into depth images and classify the images with a frozen CLIP model, so no 3D training data are needed.

These projection methods use geometry only. Yet most robot sensors are RGB-D cameras, and the scan of an object usually carries a measured color for every point. Color is useful evidence about material and texture, which depth images lack. It also fails in different situations than depth does. A dark room or a tinted image hurts color but not depth; a noisy, sparse or partly hidden scan hurts depth but not color; a calibration or data association error can give an object the color of another object. A system that uses both kinds of evidence must therefore decide, object by object, how much to trust each one. Static fusion, such as averaging the two predictions, cannot make that decision [@baltrusaitis; @qmf].

This paper studies that decision in a zero-shot setting, where CLIP stays frozen and the only learned part is a very small gate. We add a color branch to PointCLIP V2 that renders the scan's measured colors from the same viewpoints as its depth images, and we learn a gate that turns cheap, class-agnostic reliability signals into a per-object weight for each branch. We test the system on clean scans, on corruptions used to train the gate, and on corruptions it never saw. We then test it on a second, real sensor, which the design was never tuned for.

*Intended use and users.* The intended user is a mobile robot with an RGB-D sensor that must name indoor objects (chair, table, sofa, bin, and so on) from a scan of each object. At deployment the robot has the scan, the list of class names, and the knowledge of whether its camera is switched on. It does not have labeled examples of every class, and it does not know which input is reliable at the moment.

*Success criteria.* Three criteria were fixed in writing before the test run. First, on clean scans the fused system must be more accurate than the better single branch and than averaging. Second, under corruptions never seen in training, it must stay more accurate than static fusion and never fall more than 5 points below the better single branch in any group of unseen corruptions. Third, its latency per object and its GPU memory must be measured and reported.

*Contributions.* The contributions of this work are as follows.
1) A pixel-aligned color branch for projection-based zero-shot 3D recognition, which renders the scan's measured point colors from PointCLIP V2's own viewpoints into the same frozen CLIP model.
2) A 737-parameter, class-agnostic reliability gate that combines confidence, agreement between views, agreement between branches and color statistics, and its evaluation under a written freeze against single branches, fixed fusion rules, a QMF-style weighting, a learned confidence-only gate, a shuffled-input control and a per-object oracle, under ten kinds of corruption, four of them unseen.
3) A post-freeze study on real iPhone scans showing that a gate calibrated on one sensor fails silently when one of its branches collapses, that the collapse can be detected without labels, and that the same gate design transfers when its 3D branch stays healthy.

The rest of the paper is organized as follows. Section II reviews related work and states the novelty. Section III describes the data and modalities. Section IV presents the method. Section V gives the protocol. Section VI reports the frozen test results, and Section VII the post-freeze sensor-shift study. Section VIII discusses limitations, and Section IX concludes.

# RELATED WORK AND NOVELTY

## ZERO-SHOT 3D RECOGNITION WITH CLIP

PointCLIP [@pointclip] projects a point cloud onto several sparse depth maps and classifies them with CLIP. PointCLIP V2 [@pointclipv2] improves the projection with densified, smoothed depth images and uses prompts generated by a language model. CLIP2Point [@clip2point] narrows the gap between depth maps and photographs by pre-training an image-depth alignment, and DiffCLIP [@diffclip] uses a diffusion model to turn depth maps into photo-like images before applying CLIP. All of these methods use geometry only: when the scan is bad, they have no second source of evidence, and the color they show CLIP is either absent or generated, not measured.

## 3D FOUNDATION MODELS THAT USE COLOR

ULIP-2 [@ulip2], OpenShape [@openshape] and Uni3D [@uni3d] train large point cloud encoders whose features are aligned with CLIP's image and text spaces. They accept colored points, but color is a fixed input channel: the model does not decide per object how much to trust shape versus color, and its robustness to missing, dark or conflicting color has not been the focus of their evaluations. They also need large-scale 3D pre-training, which our approach avoids. We use OpenShape as a strong reference in Section VII.

## RELIABILITY-AWARE MULTIMODAL FUSION

Quality-aware or dynamic fusion weights each modality by an estimate of its reliability. QMF [@qmf] weights modalities by an energy-based confidence [@energy] and gives a theoretical argument for why such dynamic fusion can beat static fusion on low-quality data. Trusted multi-view classification [@tmc] combines views with evidential (Dirichlet) uncertainty. Ma *et al.* [@ma_missing] show that multimodal transformers degrade sharply when a modality is missing. These methods train unimodal networks on the target task and estimate quality from each modality's own confidence. Model confidence, however, is known to become unreliable under distribution shift [@ovadia], which matters for any gate that reads it.

## ROBUSTNESS BENCHMARKS

Common-corruption benchmarks test how models degrade under noise, blur and similar perturbations in images [@hendrycks] and in point clouds [@ren_pointcloud_c]. They inspired our corruption set, but they evaluate single-modality models and do not include conflicting evidence between modalities.

## NOVELTY STATEMENT

Table I compares the closest alternatives with this work. The novelty statement answers four questions.

1) *Which problem remains unresolved?* Projection-based zero-shot 3D methods use geometry only, and 3D models that use color fuse it as a fixed input. Neither decides how much to trust shape versus color for this object, now, when the camera may be dark, the scan sparse or occluded, or the two sources in conflict. The fusion methods that do make this decision train their unimodal networks on the target task and have not been tested on zero-shot 3D recognition or under a change of sensor.
2) *What does this work develop?* A second branch that renders the scan's measured color from the same viewpoints as PointCLIP V2's depth images, pixel-aligned with them, into the same frozen CLIP model; and a class-agnostic gate that turns cheap reliability signals into per-object branch weights.
3) *Why is multimodal learning needed?* Shape and color fail under different conditions, so a combination can stay useful when one of them is not, but only if the system can tell which one to trust.
4) *Which experiment tests the contribution?* A comparison on the official test split, evaluated once after a written freeze, against each single branch, averaging, a validation-tuned fixed weight, QMF-style weighting and a learned confidence-only gate, with a shuffled-input control, an oracle upper bound and an ablation of each signal group, on clean scans and under seen and unseen corruptions; then a transfer test on a second, real sensor.

!table wide | Closest alternatives and how this work differs.
| Work | What it does | Where it falls short in this setting | How this work differs |
| PointCLIP [@pointclip], PointCLIP V2 [@pointclipv2] | Zero-shot 3D recognition: geometry projected to depth images, classified by frozen CLIP | Geometry only, so a bad scan has no fallback | Adds a pixel-aligned color branch and per-object reliability weighting; all choices made on validation |
| CLIP2Point [@clip2point] | Pre-trains an image-depth alignment | Geometry only; extra pre-training | Keeps CLIP frozen; uses the scan's measured color as the photo-like view |
| DiffCLIP [@diffclip] | Generates photo-like images from depth with a diffusion model | Color is generated, not measured; heavy inference | Uses measured color with cheap rendering; latency is measured |
| ULIP-2 [@ulip2], OpenShape [@openshape], Uni3D [@uni3d] | Large 3D encoders aligned with CLIP; colored points as one input | Color is a fixed channel; no per-object trust in shape versus color; large-scale pre-training | Branches stay separate and are weighted per object; tested with missing, degraded and conflicting color |
| QMF [@qmf] | Late fusion weighted by energy-based confidence; theory for dynamic over static fusion | Trained unimodal networks; quality is per-modality confidence only | Frozen zero-shot branches; adds view-agreement and cross-branch signals; a QMF-style weighting and a learned confidence-only gate are baselines |
| TMC [@tmc] | Evidential multi-view fusion | Trained; conflict between views remains a known weakness | Conflict tested explicitly (color from another object) |
| Ma *et al.* [@ma_missing] | Shows that multimodal transformers degrade with a missing modality | Image-text, not robot sensors | Missing, degraded and conflicting color reported against the best single branch |

# DATA, MODALITIES, AND ETHICS

## SCANOBJECTNN

We use the raw object release of ScanObjectNN [@scanobjectnn]: 2,902 real scanned indoor objects in 15 classes, each with a measured color for every point, split officially into 2,315 training and 587 test objects. The official archive (object_dataset.zip, 10.35 GB) was obtained under the dataset's terms of use and checked against its MD5 checksum; the data are not redistributed, and the repository explains how to request them. Each object's points are taken from its scene with the official instance labels, so only object points are used, and objects are stored with at most 8,192 points (minimum 1,221 points, median 45,572 before this limit). At run time 2,048 points are sampled per object with a fixed seed; the 12 objects with fewer points are sampled with replacement. The h5 release of ScanObjectNN lacks 12 objects present in the raw release, so our numbers are not directly comparable with papers that use the h5 files.

## SPLITS

For validation we hold out 464 training objects from 116 scenes, grouped by scene (seed 0); the remaining 1,851 objects from 470 scenes train the gate. The official test split is not scene-disjoint from the training split: 524 of the 587 test objects share a scene with a training object. We therefore also report the 63 test objects whose scenes contain no training object; they cover 13 of the 15 classes.

## MODALITIES AND THEIR ROLES

*Geometry (depth).* The unchanged PointCLIP V2 projection [@pointclipv2] renders ten depth images of 224 × 224 pixels from the 2,048 points. Its role is shape evidence that does not depend on light.

*Appearance (color).* Our renderer projects the same points with their measured colors from the same ten viewpoints, so color and depth pixels line up. The nearest point wins each pixel; holes are filled by a 7 × 7 max-pooling on depth that carries the color along, followed by light smoothing, and the background is white. Its role is evidence about material and texture that geometry lacks. An automated test checks the alignment: the silhouette overlap between each color image and its depth image is above 0.8.

*Language.* Class names are inserted into the prompts "a depth map of a {}." for depth and "a photo of a {}." for color and encoded by CLIP's text encoder. This lets the system recognize classes without class-specific training. The prompts were fixed in advance and never tuned.

*Training versus deployment inputs.* The input is the same in both: a colored scan. Whether the camera is on is known at deployment, so with the camera off the gate gives depth full weight. All other failures are unknown to the system.

## ETHICS AND DATA ACCESS

The ScanObjectNN scans show furniture in rooms and contain no people. The DTTD-Mobile data used in Section VII show household objects on tables and are released under the MIT license [@dttd]. The main risk of the system is a robot acting on a wrong recognition; we therefore report failure cases plainly, including one that the system does not detect.

!figure figures/architecture_us.png | 17.0 | Data flow of the proposed system. Gray boxes are frozen; the green box (the gate) is the only trained part. Blue marks geometry and orange marks appearance. | wide

# METHOD

Fig. 1 shows the data flow. CLIP stays frozen, and the gate is the only trained part.

## BRANCH SCORES

CLIP ViT-B/16 [@clip] encodes each of the ten views of a branch. For class *k*, the branch score follows PointCLIP V2 with uniform view weights:

!eq (1) | s_{k} = (100/√10) Σ_{v=1}^{10} \up{cos}(f_{v}, t_{k}),

where $f_{v}$ is the image feature of view $v$ and $t_{k}$ the text feature of class $k$. Scores become probabilities with one temperature per branch,

!eq (2) | p(k) = \up{exp}(s_{k}/T) / Σ_{j} \up{exp}(s_{j}/T),

with *T* fitted on clean training objects by minimizing the negative log-likelihood [@guo]: *T* = 3.12 for depth and *T* = 3.94 for color.

## RELIABILITY SIGNALS

The gate reads 21 signals per object, none of which depends on the identity of a class. *Confidence* (four per branch): maximum probability, margin between the two largest probabilities, entropy, and energy [@energy]. *View agreement* (three per branch): the share of the ten views whose own decision matches the branch decision, the mean per-view entropy, and the mean pairwise cosine similarity of the view features. *Cross-branch agreement* (four): whether the two decisions agree, the Jensen–Shannon divergence between the two distributions, and each branch's probability for the other branch's decision. *Color statistics* (three) of the input points: brightness, spread and saturation.

## GATE AND FUSION

A multilayer perceptron with 21 inputs, 32 hidden units and a sigmoid output (737 parameters) maps the signals to *w*, the weight of depth. The fused prediction is

!eq (3) | ŷ = \up{arg max}_{k} [ w \up{log} p_{d}(k) + (1 − w) \up{log} p_{c}(k) ],

where $p_{d}$ and $p_{c}$ are the depth and color probabilities from (2). The gate is trained on the 1,851 training objects under clean scans and the seen corruptions (camera off, low light, depth noise, sparse scan and rotation, three levels each) by minimizing the negative log-likelihood of the fused prediction, with Adam, learning rate 3 × 10^{−3}, 60 epochs and batch size 256. The hidden size (0 or 32) and the L2 penalty (10^{−4}, 10^{−3} or 10^{−2}) were chosen by mean validation accuracy over the seen conditions; the choice was 32 hidden units and L2 = 10^{−4}. Five training seeds (0 to 4) are reported.

## CLOSED-SET TRACK

To see whether the gate also helps when labels for all classes exist, we train one linear head per branch on the mean view feature. The gate is then trained on out-of-fold head outputs from five scene-grouped folds, so that it does not learn from over-confident heads. A linear probe on the concatenated mean features of both branches (early fusion) serves as the closed-set reference. This track is evaluated on validation only.

## IMPLEMENTATION

The system is implemented in PyTorch 2.11 with CUDA 12.8 and runs on one laptop GPU (NVIDIA RTX 5070 Laptop GPU, 8 GB). CLIP features for every object and condition are computed once and cached, so all methods are compared on identical features. Thirty automated tests check, among other things, the color renderer, that our branch scores equal the upstream PointCLIP V2 computation, the corruption levels and the gate. The repository lists every command, version and seed.

# EXPERIMENTAL PROTOCOL

## FREEZE AND SINGLE TEST RUN

Every design choice was made on validation, using the seen conditions only. The design was then written down and frozen, with hashes of the selection file, the test script and the source code, and only then was the test split encoded and evaluated, once. Analyses run afterwards change no choice and are labeled post-freeze.

## CONDITIONS

Corruptions are applied to the 2,048 points before rendering, with a fixed seed per object. Table II lists them. The gate is trained on the seen conditions only; the unseen ones were never used for training or for any choice.

!table | Test conditions. Levels 1 to 3 are fixed in advance.
| Condition | Definition | Group |
| Clean | Unchanged scan | Seen |
| Camera off | Color branch unavailable | Seen |
| Low light | Color gain 0.35, 0.15 or 0.06, plus noise | Seen |
| Depth noise | Gaussian, 1%, 2% or 4% of object size | Seen |
| Sparse scan | Keep 50%, 25% or 10% of points | Seen |
| Rotation | About the vertical axis, up to 30°, 90° or 180° | Seen |
| Color shift | Per-channel gain up to ±15%, ±30% or ±50% | Unseen |
| Occlusion | One random side removed: 20%, 35% or 50% of points | Unseen |
| Background clutter | Surrounding background points kept | Unseen |
| Conflicting color | Color views taken from an object of another class | Unseen |

## BASELINES AND CONTROLS

*Simple reference systems:* depth only (PointCLIP V2), color only, averaging (*w* = 0.5), and a fixed weight tuned on clean validation (*w* = 0.65). *Prior reliability fusion:* a QMF-style energy weighting without training [@qmf], and a learned confidence-only gate that has the same architecture as ours but reads only the eight confidence signals. *Controls:* the same gate with its inputs shuffled across objects, which tests whether it reads reliability at all; an oracle that picks, per object and with the label, the best of 11 fixed weights; and an ablation that removes each signal group in turn. *Closed-set reference:* a linear probe trained on labels of all 15 classes, which is not zero-shot and is shown for scale.

## STATISTICS

Learned rows are the mean of five seeds. Differences are tested with a paired bootstrap over objects [@efron] (10,000 resamples, 95% intervals), with each object's accuracy averaged over the conditions of a group. The metric is top-1 accuracy. Seen and unseen means average all levels of the conditions in a group.

# RESULTS ON SCANOBJECTNN

All numbers in Sections VI-A to VI-E come from the single test run after the freeze. Section VI-F reports validation-only findings, and Section VI-G is a post-freeze analysis that changes no choice.

## MAIN RESULT

Table III gives the test accuracy, and Table IV the paired differences. The full per-condition table is in the Appendix.

!table | Test accuracy (%) on 587 objects. Learned rows: mean of five seeds.
| Method | Clean | Seen | Unseen |
| Depth only (PointCLIP V2) | 25.0 | 21.6 | 21.5 |
| Color only (ours, same views) | 33.6 | 23.3 | 24.5 |
| Averaging | 29.8 | 23.4 | 24.0 |
| Fixed weight (validation-tuned) | 27.6 | 22.2 | 22.4 |
| QMF-style energy weighting | 25.0 | 21.6 | 21.5 |
| Learned confidence-only gate | 36.9 | 28.9 | 29.6 |
| **Reliability gate (ours)** | **38.0** | **29.6** | **29.9** |
| Control: shuffled gate inputs | 29.2 | 23.3 | 23.2 |
| Oracle per-object weight | 42.8 | 35.3 | 36.1 |
| Closed-set probe (all labels) | 77.3 | 73.4 | 65.8 |

!table | Gate minus baseline on the test set, in points, with 95% paired bootstrap intervals.
| Baseline | Clean | Seen | Unseen |
| Color only (better branch) | +4.4 [+2.1, +6.9] | +6.3 [+4.3, +8.4] | +5.3 [+3.6, +7.2] |
| Averaging | +8.2 [+5.5, +10.9] | +6.3 [+4.6, +8.0] | +5.8 [+4.1, +7.6] |
| Fixed weight | +10.4 [+7.6, +13.2] | +7.5 [+5.9, +9.1] | +7.4 [+5.6, +9.2] |
| Confidence-only gate | +1.1 [−0.2, +2.6] | +0.7 [+0.1, +1.3] | +0.2 [−0.4, +0.9] |
| Shuffled-input control | +8.8 [+6.2, +11.4] | +6.4 [+4.9, +7.9] | +6.6 [+5.1, +8.2] |

*Color helps, but static fusion does not exploit it.* Color alone beats depth alone on clean test scans (33.6% versus 25.0%), and the two branches fail on different objects. Averaging (29.8%) is still below color alone. The validation-tuned fixed weight (*w* = 0.65, leaning towards depth) is worse still (27.6%): the weight that scored best on clean validation did not carry over to the test set.

*The gate does exploit it.* The gate is the only zero-shot method above the better single branch on clean scans, and it beats every fixed rule under seen and unseen corruptions, with all intervals above zero (Fig. 2).

*It reads reliability, not a hidden prior.* With shuffled inputs the gain disappears (+8.8 points for the real gate on clean scans).

*Most of the gain comes from learning a per-object weight at all.* The learned confidence-only gate reaches nearly the same accuracy. Our additional signals add about one point, which is significant only for the seen corruptions. QMF-style weighting without training does not help: its weights saturate, so it reduces to depth only.

!figure ../../results/figures/fig_accuracy_by_condition.png | 8.4 | Test accuracy per condition (587 objects). An asterisk marks conditions never seen in training.

## SCENE-DISJOINT CHECK

On the 63 test objects from scenes without any training object, the order of the methods is the same. The gate reaches 40.3% on clean scans, against 39.7% for color only, 34.9% for averaging and 20.6% for depth only. Its intervals against averaging and the fixed weight stay above zero for both corruption groups, but its clean-scan difference to color only, +0.6 [−4.8, +6.3], is not significant on so few objects.

## SUCCESS CRITERIA

The first criterion is met: on clean scans the gate beats the better single branch by +4.4 [+2.1, +6.9] points and averaging by +8.2 [+5.5, +10.9]. The second is met: the gate beats static fusion in every unseen group, and its largest gap to the better single branch is −3.1 points (conflicting color, against depth only), inside the 5-point limit. The third is reported in Section VI-E.

## ABLATION AND GATE BEHAVIOR

Removing any one signal group changes the clean, seen and unseen accuracy by at most 0.5 points (Appendix, Table X): the groups carry overlapping information, and no single group is necessary. Fig. 3 shows the mean weight of depth per condition. On clean scans the mean is 0.50, but for most objects the weight is close to 0 or 1, so the gate acts as a per-object switch. It shifts towards depth as light falls (0.58, 0.75 and 0.80 for the three low-light levels) and gives depth full weight with the camera off. It barely reacts to rotation, occlusion or color shift (means from 0.48 to 0.54), conditions under which both branches degrade in similar ways. It also keeps what each branch gets right: on clean scans it keeps 39 of the 46 objects that only depth recognizes and 84 of the 96 that only color recognizes.

!figure ../../results/figures/fig_gate_weight.png | 8.4 | Mean gate weight on depth per test condition (seed 0). An asterisk marks unseen conditions.

## RESOURCES

Table V lists the measured cost on the laptop GPU, at below-normal process priority. The color branch doubles the number of image encodings, which is the main cost; the gate itself costs almost nothing. One object takes 37 to 43 ms end to end in the demonstration after warm-up.

!table | Measured cost per object.
| Part | Cost |
| Rendering and CLIP for 20 images (both branches) | 41.2 ms |
| Of which the color branch | 18.8 ms |
| Peak GPU memory | 1.8 GB |
| Reliability signals | < 0.5 ms |
| Gate (737 parameters) | < 0.001 ms |

## VALIDATION-ONLY FINDINGS

These results come from the validation split and are reported for completeness; they are not test results.

*Seeds.* On validation the gate beats the confidence-only gate by +0.6 to +1.3 points and the fixed weight by +6.3 to +6.8 points in each of the five seeds, with every interval above zero. These intervals are optimistic, because they resample objects and conditions together.

*Held-out classes.* We trained the gate on 8 classes and evaluated it on the other 7 (193 validation objects). It reached 13.6% and 13.7% (seen and unseen means), against 17.6% and 18.3% for a gate trained on all classes and 13.4% and 13.0% for averaging. No gate variant transferred clearly, whether a multilayer perceptron or a logistic gate, with all signals or with confidence only. The gate partly learns which branch suits which kind of object, so the claim that it works on new classes is not supported.

*Closed-set track.* With trained linear heads the gate adds nothing: heads with the gate reach 73.1% and 64.9% (seen and unseen means), heads with shuffled gate inputs 73.2% and 64.1%, heads with a fixed weight 72.6% and 66.7%, and the early-fusion probe 75.6% and 66.1%. The gate's value is limited to the zero-shot setting.

## FAILURE ANALYSIS

*Both branches wrong.* Of the 587 clean test objects, 344 are wrong in both branches, and fusion repairs none of them. Cabinet, display and sink are never recognized by either branch, and the most common errors are cabinet recognized as box (39 objects) and display recognized as box (28) (Fig. 4). The main limit is therefore zero-shot CLIP on rendered scans of box-shaped furniture, not the fusion.

*Conflicting color is not detected.* When the color views come from another object, the agreement between the branches falls from 40% to 12%, but the mean weight of depth rises only from 0.50 to 0.56. The branches already disagree on 60% of clean scans, so disagreement is not a usable warning sign. The gate ends 3.1 points below depth only in this condition. The closed-set probe fails too, falling from 77.3% to 35.8%. Detecting a sensor that is confidently wrong remains open. Fig. 5 shows examples.

!figure ../../results/figures/fig_confusion_gate_clean.png | 8.4 | Confusion matrix of the gate on clean test scans, row-normalized (seed 0).

!figure ../../results/figures/fig_failure_examples.png | 8.4 | Example test objects: one depth view and one color view, the decision of each branch, and the gate weight. From top: color wrong, gate right; depth wrong, gate right; low light, gate right; both branches wrong; conflicting color, gate follows the wrong color.

## SYSTEM DEMONSTRATION

A demonstration script runs one scan end to end (rendering, CLIP, signals, gate, answer) and saves a picture of the views, each branch's top classes and the gate weight. Three prepared cases follow the course brief: a typical working example first, then degraded and failing ones. For a table, the clean scan trusts color (*w* = 0.03) and is recognized correctly; with a dark camera the gate switches to depth (*w* = 1.00) and the answer stays correct (Fig. 6). For a bag, color corrects the depth branch's mistake on the clean scan, but with the camera off depth alone is wrong. For a box given another object's color, the gate trusts the wrong color (*w* = 0.00) and answers "bag", which is the known failure. The demonstration reproduces the gate weights of the test run exactly, and a synthetic scan lets anyone run it without the licensed data.

!figure ../../demo/out/typical_then_low_light.png | 8.4 | Demonstration case 1: the same table, clean (color trusted) and with a dark camera (the gate switches to depth). Both answers are correct.

# POST-FREEZE STUDY: TRANSFER TO A REAL MOBILE SENSOR

The results above use simulated corruptions on one dataset. To see how the frozen system behaves on a different real sensor, we ran a second study after the freeze. Nothing in Section VI was changed by it, and the ScanObjectNN test split was not used again; where this section uses ScanObjectNN, it uses the validation or training split.

## DATA

DTTD-Mobile [@dttd] contains RGB-D videos recorded with an iPhone 14 Pro, whose LiDAR depth has a much lower resolution than its color image and is noisy. We used real frames only (the release also contains rendered frames, which we excluded), took every 30th frame of each scene, and kept an object when it had at least 500 labeled pixels with valid depth. To remove background depth at mask edges, each mask was eroded by 8 pixels and only points within 0.20 m of the object's median depth were kept. These rules were fixed from object extents before any accuracy was computed. The result is 2,180 colored object point clouds from 100 scenes and 18 classes of household items (for example, "tomato can" and "cereal box"); chance accuracy is 5.6%. The change from ScanObjectNN is therefore not only a change of sensor: the objects are smaller, the classes are new, and the scenes are tabletop scenes. We call it sensor shift for brevity. The same pipeline, prompts, temperatures and corruptions were used; background clutter was not available, so the unseen mean below covers color shift, occlusion and conflicting color. Seen means exclude the camera-off condition. Intervals come from a paired bootstrap over scenes (10,000 resamples).

## THE FROZEN GATE FAILS SILENTLY

Table VI shows the result. The depth branch falls to 7.1% on clean scans, close to chance, while color alone reaches 30.1%. The frozen gate reaches only 19.1%, 11.1 [7.7, 14.4] points below color alone. It gives depth a mean weight of 0.67 on clean scans and moves further towards depth when depth is corrupted (0.76, 0.80 and 0.84 for the three depth-noise levels), which is the wrong direction. This is not a seed accident: all five frozen gates fail in the same way (clean 17.1 ± 1.6%, depth weight 0.72 ± 0.03), and the five-seed mean is 13.1 [9.2, 16.9] points below color alone.

!table | Post-freeze, DTTD-Mobile real scans (2,180 objects, 18 classes, chance 5.6%). Accuracy (%).
| Method | Clean | Seen | Unseen |
| Depth only | 7.1 | 6.9 | 7.0 |
| Color only | 30.1 | 23.8 | 22.5 |
| Averaging | 19.5 | 16.4 | 15.3 |
| Frozen gate (ScanObjectNN, seed 0) | 19.1 | 14.3 | 12.7 |
| Gate retrained on DTTD (5-fold) | 32.0 | 24.9 | 23.3 |
| Confidence-only gate retrained on DTTD | 30.1 | 23.8 | 22.5 |
| Oracle per-object weight | 35.0 | 27.0 | 26.7 |
| OpenShape B/32 alone | 23.1 | 18.0 | 17.7 |

*Why the gate does not notice.* The depth branch becomes more confident while it becomes almost useless: its mean maximum probability rises from 0.24 on ScanObjectNN validation to 0.32 on DTTD, while its accuracy falls from 30.4% to 7.1%. The gate's depth inputs stay inside the range it saw in training (at most 2% of objects have a depth confidence signal more than three standard deviations from the training mean); only the Jensen–Shannon divergence between the branches is often out of range (30% of objects). Nothing therefore looks unusual to the gate. This agrees with the known result that confidence is unreliable under dataset shift [@ovadia].

## RECALIBRATION WITH LABELS FROM THE NEW SENSOR

With a scene-disjoint 5-fold split of DTTD, the same gate design retrained on DTTD scenes reaches 32.0% on clean scans, +1.9 [+0.3, +3.7] points above color alone, and +1.1 [+0.1, +2.3] on the seen mean; the unseen mean, +0.7 [−0.1, +1.7], is not significant. It puts only 0.13 weight on depth. A confidence-only gate trained the same way equals color alone exactly, so the small gain comes from the view-agreement, cross-branch and color-statistics signals. The oracle is still 3.0 [2.1, 4.0] points above it on clean scans.

Few labels are enough to remove the failure but not to gain from fusion. With 1, 5 or 10 labeled objects per class (about 18, 90 or 180 objects; ten random draws per fold), both a single constant weight and a single bias added to the frozen gate choose color only in every draw (weight 0, bias near −40), which recovers the full 11 points. A gate retrained on 10 labels per class only ties color alone (+0.2 [−1.0, +1.6]); beating it needs the full training scenes (about 1,740 objects).

## A HEALTHY 3D BRANCH: OPENSHAPE

To separate the gate idea from the collapse of our depth branch, we replaced the depth branch with OpenShape [@openshape], a 3D encoder pre-trained on large 3D datasets, and kept our color branch. OpenShape receives 10,000 points with their colors (missing color is set to gray 0.4, its own convention). The gate has the same design with 18 inputs (OpenShape confidence, our color branch's confidence, view and color signals, and the cross-branch signals recomputed between OpenShape and color), and it was trained on the ScanObjectNN training split and evaluated on ScanObjectNN validation and on DTTD. Only OpenShape's smallest model (PointBERT with ViT-B/32 text features) could be run on DTTD; its largest model needs a 10 GB text encoder for the new class names, which we did not download.

!table | Post-freeze: OpenShape plus our color branch, clean accuracy (%). Gate: mean of five seeds.
| Setting | OpenShape | Color | Equal | Gate | Oracle |
| ScanObjectNN val., B/32 | 49.1 | 32.1 | 50.0 | 51.4 | 60.1 |
| ScanObjectNN val., bigG/14 | 55.2 | 32.1 | 55.8 | 56.6 | 67.0 |
| DTTD, B/32, gate from ScanObjectNN | 23.1 | 30.1 | 31.1 | 31.9 | 43.3 |
| DTTD, B/32, gate trained on DTTD | 23.1 | 30.1 | 31.1 | 32.4 | 43.3 |

Table VII shows that, on ScanObjectNN validation, OpenShape alone is far stronger than our whole zero-shot pipeline (49.1% and 55.2% on clean scans, against 40.9% for our gate on validation), and color adds a little to it (gate minus OpenShape, clean: +2.2 [+0.8, +3.8] for B/32 and +1.5 [+0.3, +2.8] for bigG/14). On DTTD, however, our CLIP color branch beats OpenShape B/32 (30.1% versus 23.1%; −7.1 [−11.4, −2.6] points for OpenShape), and the gate trained on ScanObjectNN now transfers: it reaches 31.9%, against 19.1% for our depth-based frozen gate, and it moves weight towards color by itself (mean OpenShape weight 0.80 on ScanObjectNN, 0.50 on DTTD). It is +8.8 [+6.0, +11.6] points above OpenShape alone, and +1.7 [−1.0, +4.8] above color alone, which is not significant. Trained on DTTD scenes, the gate beats color alone in all three groups: +2.2 [+0.3, +4.3] on clean scans, +2.6 [+1.4, +3.9] on the seen mean and +1.9 [+0.9, +3.1] on the unseen mean (26.4% and 24.4%). The failure of Section VII-B is therefore caused by the collapse of our depth branch on the phone data, not by the gate idea itself.

## DETECTING THE COLLAPSE WITHOUT LABELS

A branch that collapses tends to predict the same class for most inputs. We measure this with the *spread*, the entropy of the histogram of predicted classes divided by log *K* (1 when all *K* classes are used equally, 0 when one class is predicted for everything). On DTTD the depth branch predicts the same class for 86% of objects (spread 0.15), whereas on ScanObjectNN validation its most frequent class covers 26% of objects (spread 0.62); color on DTTD has a spread of 0.66. Over all 149 combinations of dataset, branch and condition, spread follows accuracy better than mean confidence does (Spearman correlation +0.66 versus +0.56).

A simple rule flags a branch as broken when its spread is below a threshold τ. We chose τ = 0.51 on ScanObjectNN validation only, from just four broken cases there, so the threshold is rough, and applied it unchanged to DTTD. It flagged 23 of the 28 broken branch-conditions and 3 of the 34 working ones, and it flagged depth in all 21 DTTD conditions. A zero-label fusion rule fixed in advance (if exactly one branch is flagged, use the other; otherwise use the frozen gate) gives 30.1%, 21.0% and 22.5% (clean, seen, unseen) against 19.1%, 14.3% and 12.7% for the frozen gate. It loses under low light, where both branches are flagged and the rule falls back to the frozen gate. A variant written after seeing this result (when both are flagged, keep the branch with the larger spread) gives 30.1%, 23.6% and 22.5%; because it was designed after seeing the data, it is reported only as post-hoc. The spread also depends on the number of classes and on how balanced they are, which limits the rule.

# DISCUSSION AND LIMITATIONS

*Low absolute accuracy.* Zero-shot accuracy is low (38.0% on clean ScanObjectNN test scans), and several classes are never recognized. When labels for all classes exist, a closed-set probe is far more accurate (77.3%), although it is not zero-shot and also breaks under conflicting color. A 3D foundation model such as OpenShape is also stronger on ScanObjectNN, at the cost of large-scale 3D pre-training.

*A small gain over a simpler gate.* The gain over a learned confidence-only gate is about one point and is not significant on clean scans or unseen corruptions. Most of the benefit comes from learning a per-object weight, not from the extra signals. On the real phone data, by contrast, the extra signals are what lets the retrained gate beat color alone.

*No transfer to new classes, and no gain with trained heads* (both on validation only).

*Conflicting color is not detected*, and more generally a confidently wrong sensor remains hard to detect from confidence-based signals.

*Silent failure under sensor shift.* A gate calibrated on one sensor can make fusion worse than its better branch on another sensor, without any warning from its inputs. The spread of predictions offers a cheap label-free check, but its threshold was set from very few broken cases and depends on the class distribution.

*Scene overlap and data.* Most ScanObjectNN test objects share scenes with training objects; the 63-object scene-disjoint check agrees with the main result but is small. The corruptions of Section VI are simulated. The second dataset differs from the first in sensor, object size and classes at once, so these effects cannot be separated, and only one real second dataset was used.

# CONCLUSION

For a robot that must name objects without class-specific training, rendering its measured color into the same views as PointCLIP V2's depth images and learning a 737-parameter gate between the two gives a clear and cheap improvement over depth alone, color alone and every fixed fusion rule on ScanObjectNN, and the improvement holds under corruptions the gate never saw. The same gate, moved to a different real sensor, fails silently, because its depth branch collapses while staying confident. That failure can be seen without labels from the spread of the branch's predictions, it disappears with one label per class, and the gate design transfers when its 3D branch stays healthy. Future work should separate a change of sensor from a change of classes by testing the same kind of scenes captured with several depth sensors (for example SUN RGB-D), repeat the test with other fusion methods and 3D encoders, fix the label-free check in writing before it meets new sensors, and develop reliability signals that recognize a confidently wrong sensor.

# APPENDIX

Table VIII gives the test accuracy per condition. Levels 1 to 3 are averaged, and an asterisk marks unseen conditions. Learned rows are the mean of five seeds. Bold marks the best zero-shot method in each column, not counting the oracle. In Table IX, which repeats this for the 63 scene-disjoint test objects, and Table X, which gives the ablation, the column order is the same.

!table wide | Test accuracy (%) per condition, 587 objects.
| Method | Clean | Cam. off | Low light | Depth noise | Sparse | Rotation | Color shift* | Occlusion* | Clutter* | Conflict* | Seen | Unseen |
| Depth only | 25.0 | 25.0 | 25.0 | 14.8 | 19.0 | 25.3 | 25.0 | 16.6 | 22.0 | 25.0 | 21.6 | 21.5 |
| Color only | 33.6 | 3.1 | 24.2 | 15.5 | 24.5 | 32.4 | 29.7 | 24.7 | 27.9 | 4.9 | 23.3 | 24.5 |
| Averaging | 29.8 | 25.0 | 22.3 | 15.7 | 21.7 | 31.1 | 27.7 | 22.4 | 24.5 | 17.4 | 23.4 | 24.0 |
| Fixed weight | 27.6 | 25.0 | 22.4 | 14.3 | 20.7 | 28.6 | 26.6 | 19.2 | 23.3 | 18.6 | 22.2 | 22.4 |
| QMF-style energy | 25.0 | 25.0 | 25.0 | 14.8 | 19.0 | 25.3 | 25.0 | 16.6 | 22.0 | 25.0 | 21.6 | 21.5 |
| Confidence-only gate | 36.9 | 25.0 | 29.0 | 20.2 | 27.6 | 37.5 | 34.4 | 27.1 | 31.4 | 21.0 | 28.9 | 29.6 |
| **Gate (ours)** | **38.0** | 25.0 | **29.9** | **20.9** | **28.9** | **37.7** | **34.6** | **27.3** | 31.1 | 21.9 | **29.6** | **29.9** |
| Shuffled control | 29.2 | 25.0 | 24.6 | 14.8 | 21.2 | 29.9 | 27.1 | 21.1 | 25.3 | 16.0 | 23.3 | 23.2 |
| Oracle | 42.8 | 25.0 | 35.5 | 28.5 | 35.5 | 42.7 | 40.1 | 34.3 | 37.3 | 28.1 | 35.3 | 36.1 |
| Closed-set probe | 77.3 | 69.7 | 73.6 | 70.6 | 71.8 | 77.3 | 75.3 | 66.1 | 66.7 | 35.8 | 73.4 | 65.8 |

!table wide | Test accuracy (%) per condition, 63 scene-disjoint objects.
| Method | Clean | Cam. off | Low light | Depth noise | Sparse | Rotation | Color shift* | Occlusion* | Clutter* | Conflict* | Seen | Unseen |
| Depth only | 20.6 | 20.6 | 20.6 | 11.1 | 17.5 | 21.2 | 20.6 | 13.8 | 15.9 | 20.6 | 18.0 | 17.5 |
| Color only | 39.7 | 0.0 | 23.8 | 15.9 | 31.2 | 37.6 | 33.9 | 28.6 | 33.3 | 6.3 | 26.1 | 28.4 |
| Averaging | 34.9 | 20.6 | 21.2 | 16.9 | 24.9 | 34.9 | 31.2 | 23.8 | 25.4 | 11.1 | 24.9 | 25.2 |
| Fixed weight | 25.4 | 20.6 | 20.1 | 14.3 | 19.0 | 25.4 | 24.9 | 19.6 | 19.0 | 12.7 | 20.2 | 20.6 |
| Confidence-only gate | 37.8 | 20.6 | 24.9 | 20.0 | 31.4 | 40.6 | 34.1 | 29.9 | 35.2 | 15.2 | 29.2 | 30.3 |
| **Gate (ours)** | **40.3** | 20.6 | 27.5 | 21.3 | 35.3 | 39.3 | 34.9 | 32.3 | 33.0 | 17.5 | 30.8 | 31.5 |
| Shuffled control | 27.0 | 20.6 | 19.9 | 14.9 | 23.0 | 32.5 | 26.2 | 21.0 | 27.0 | 11.4 | 22.7 | 22.5 |
| Oracle | 44.4 | 20.6 | 31.7 | 29.1 | 39.7 | 42.9 | 40.7 | 37.0 | 39.7 | 22.2 | 35.4 | 36.9 |

!table wide | Ablation on the test set (%), 587 objects: the gate without one signal group.
| Method | Clean | Cam. off | Low light | Depth noise | Sparse | Rotation | Color shift* | Occlusion* | Clutter* | Conflict* | Seen | Unseen |
| Gate (all signals) | 38.0 | 25.0 | 29.9 | 20.9 | 28.9 | 37.7 | 34.6 | 27.3 | 31.1 | 21.9 | 29.6 | 29.9 |
| Without confidence | 37.8 | 25.0 | 29.3 | 21.6 | 28.5 | 37.5 | 34.4 | 27.2 | 31.2 | 21.3 | 29.5 | 29.7 |
| Without view agreement | 38.2 | 25.0 | 29.8 | 21.0 | 29.0 | 37.9 | 34.8 | 27.6 | 31.7 | 22.0 | 29.7 | 30.1 |
| Without cross-branch | 37.5 | 25.0 | 29.4 | 21.5 | 28.4 | 37.7 | 34.8 | 27.5 | 31.1 | 21.0 | 29.5 | 29.9 |
| Without color statistics | 37.6 | 25.0 | 29.6 | 21.2 | 29.2 | 37.7 | 35.0 | 27.3 | 31.4 | 21.9 | 29.7 | 30.0 |

!ack ACKNOWLEDGMENT
The author thanks the creators of ScanObjectNN, PointCLIP V2, OpenShape and DTTD-Mobile for releasing their data, code and models. *Use of AI tools:* Claude Code (Anthropic) did most of the work in this project under the author's direction: the code, the experiments, the analysis and the draft of this report. The author chose the topic and the direction, approved the design freeze and the main decisions, and is responsible for the content. Each use is logged in the repository (WORK_LOG.md).

!refs
clip | A. Radford *et al.*, "Learning transferable visual models from natural language supervision," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2021, pp. 8748–8763.
pointclip | R. Zhang *et al.*, "PointCLIP: Point cloud understanding by CLIP," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2022, pp. 8552–8562.
pointclipv2 | X. Zhu *et al.*, "PointCLIP V2: Prompting CLIP and GPT for powerful 3D open-world learning," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2023, pp. 2639–2650.
baltrusaitis | T. Baltrušaitis, C. Ahuja, and L.-P. Morency, "Multimodal machine learning: A survey and taxonomy," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 41, no. 2, pp. 423–443, Feb. 2019.
qmf | Q. Zhang *et al.*, "Provable dynamic fusion for low-quality multimodal data," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2023, pp. 41753–41769.
clip2point | T. Huang *et al.*, "CLIP2Point: Transfer CLIP to point cloud classification with image-depth pre-training," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2023, pp. 22157–22167.
diffclip | S. Shen *et al.*, "DiffCLIP: Leveraging stable diffusion for language grounded 3D classification," in *Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV)*, 2024, pp. 3596–3605.
ulip2 | L. Xue *et al.*, "ULIP-2: Towards scalable multimodal pre-training for 3D understanding," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2024, pp. 27091–27101.
openshape | M. Liu *et al.*, "OpenShape: Scaling up 3D shape representation towards open-world understanding," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2023.
uni3d | J. Zhou *et al.*, "Uni3D: Exploring unified 3D representation at scale," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2024.
energy | W. Liu, X. Wang, J. Owens, and Y. Li, "Energy-based out-of-distribution detection," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2020, pp. 21464–21475.
tmc | Z. Han, C. Zhang, H. Fu, and J. T. Zhou, "Trusted multi-view classification," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2021.
ma_missing | M. Ma *et al.*, "Are multimodal transformers robust to missing modality?" in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2022, pp. 18177–18186.
ovadia | Y. Ovadia *et al.*, "Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2019.
hendrycks | D. Hendrycks and T. Dietterich, "Benchmarking neural network robustness to common corruptions and perturbations," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019.
ren_pointcloud_c | J. Ren, L. Pan, and Z. Liu, "Benchmarking and analyzing point cloud classification under corruptions," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2022, pp. 18559–18575.
scanobjectnn | M. A. Uy, Q.-H. Pham, B.-S. Hua, D. T. Nguyen, and S.-K. Yeung, "Revisiting point cloud classification: A new benchmark dataset and classification model on real-world data," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2019, pp. 1588–1597.
dttd | Z. Huang *et al.*, "Robust digital-twin localization via an RGBD-based transformer network and a comprehensive evaluation on a mobile dataset," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)*, 2025.
guo | C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2017, pp. 1321–1330.
efron | B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. New York, NY, USA: Chapman & Hall, 1993.
