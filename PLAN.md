# Practical project plan: depth + colour reliability-aware fusion

**Due 23 December 2026** (Week 12). The brief is in `BRIEF.md`. The direction was chosen by Anas on 10 Dec 2026
(Option 1, depth + colour). This builds on the research project in `../project/` (PointCLIP V2 pose robustness).

Status marks: ✅ done · ⏳ in progress / waiting · 👉 Anas's step

## 1. The problem and the user (draft; Anas rewrites it in his own words)
- **User:** a mobile robot (e.g. a legged robot like the Unitree Go2 from the talk) with an RGB-D sensor. It has to
  name indoor objects (chair, table, sofa, bin...) without being trained on every new object.
- **What it actually has:** a coloured point cloud of the object (geometry + colour), and the list of class names.
- **What goes wrong in real use:** the camera image is dark, blurred or missing; the depth is noisy, partial
  (occlusion) or the object is turned; sometimes colour and shape disagree.
- **Success criteria (to fix before testing):** better accuracy than the best single modality and than simple
  averaging on clean data; it degrades gracefully, never much worse than the better single branch, when one
  modality is missing or corrupted; it stays fast enough for a robot (target to set from measured latency).

## 2. Modalities
| Modality | Source | Representation | Role |
|---|---|---|---|
| Geometry (depth) | ScanObjectNN raw `.bin` x,y,z | PointCLIP V2 depth projections, 10 views → frozen CLIP image encoder | shape evidence; works in the dark; pose-sensitive |
| Appearance (colour) | ScanObjectNN raw `.bin` r,g,b per point | coloured-point projections from the same views → frozen CLIP image encoder | colour/texture evidence; fails in the dark |
| Language | class names | CLIP text encoder with prompts | the zero-shot classifier for both branches |

## 3. The contribution (to be confirmed by the literature check)
A small **reliability gate**, trained on the training split only, that decides per object how much to trust each
branch. The gate is **class-agnostic**: its inputs describe how trustworthy each branch looks, never which class
it is, so the zero-shot branches stay open-vocabulary (a closed-set learned probe is reported as a control). It uses cheap signals: each branch's confidence (max probability, margin, entropy), the agreement among
its 10 views, and agreement between the original and the canonically aligned pose. Pose gating: apply the
bounding-box alignment from the research project only when the views disagree, to try to win back its clean-pose
cost (−2.96 points on ModelNet40).

Honest protocol, which also fixes the issue found in the released PointCLIP V2 code: every prompt, weight and gate
choice is made on a validation split carved from the training split (by scene). The test split is touched once.

## 4. Experiments (mapped to the brief, section 4)
| Brief requirement | Our version |
|---|---|
| Simple reference | equal-weight late fusion; fixed weight tuned on validation |
| Unimodal alternatives | depth only (PointCLIP V2 style), colour only |
| Learned-fusion control | linear probe on concatenated features (learns, but without reliability signals) |
| Ablation | gate without each signal group; without pose gating |
| Missing / corrupted / conflicting | colour missing; low light; colour shift; depth noise; point dropout; partial cut; random yaw; colour from another object (conflict). Some corruption types held out from gate training (unseen) |
| Resources | latency per object, GPU memory, image encodings per object |
| Repeats | gate trained with 5 seeds; paired bootstrap intervals |
| Failure analysis | confusion pairs, example renders of failures |
| Scene-disjoint check (D5) | every test table also on the 63 test objects from scenes with no training objects |

## 5. Schedule (live status is in `STATUS.md`; the step-by-step checklist is `TASKS.md`)
| Dates | Work |
|---|---|
| 10–11 Dec | Phase 0: data download, checks, validation split, git; Phase 1 starts: literature and comparison table |
| 12–14 Dec | Phase 2: baselines (depth only, colour only, averaging, linear probe) |
| 15–17 Dec | Phase 3: reliability gate and pose gating; design freeze |
| 18–20 Dec | Phase 4: all evaluations on test, seeds, resources, failure analysis |
| 21–22 Dec | Phase 5: demo + recording, report, repository tag |
| 23 Dec | buffer, submit |

## 6. Facts checked on 10 Dec 2026
- ScanObjectNN raw object files store per point `x y z nx ny nz r g b instance_label semantic_label`
  (official README, github.com/hkust-vgd/scanobjectnn). The h5 files we already have are x,y,z only.
- `http://hkust-vgd.ust.hk/scanobjectnn/raw/object_dataset.zip` is 10.35 GB (24.5 GB unpacked) and holds 2,902
  objects in 15 classes: one main `.bin` plus `_indices.bin` and `_part.bin` each. The main files are about 9.8 GB
  compressed. Anas accepted the ScanObjectNN terms on 14 Nov 2026. The split file is in the repo's `training_data/`.
- Dev laptop: RTX 5070 8 GB, PyTorch 2.11 cu128 works in `../project/.venv`; D: has 57 GB free.

## 7. Steps only Anas can do
1. 👉 Approve the data download.
2. 👉 Read the core papers (the list comes with the comparison table) and write the novelty statement in his words.
3. 👉 Rewrite section 1 (user and success criteria) in his own words.
4. 👉 Record the demo; upload the report and repository link to the course system.

AI assistance is logged in `../AI_USE.md`, as the brief's AI rules require for the report.
