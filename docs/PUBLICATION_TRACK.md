# PUBLICATION TRACK: what would make this publishable

**Anas's request (10 Dec 2026):** look for anything that would make this work publishable, and keep it in mind
throughout. **The course submission (23 Dec) comes first.** Items here are added only when they do not endanger
the deadline, unless Anas says otherwise. Compiled by Claude from web searches on 10 Dec 2026; ⚠ = seen only in
search summaries, not yet checked in the full paper.

## 1. Honest starting point
- Zero-shot accuracy on real scans is low (≈30–36% on clean validation). Reviewers will judge relative gains and
  robustness, not the raw score.
- The fusion idea is close to existing work, so the paper lives or dies on a **precise, measured difference**.
- Decide after the validation results: if the gate clearly beats the QMF-style and confidence-only baselines,
  especially on unseen failures, pursue a paper; if not, the course report stands as an honest result.

## 2. Closest work found so far (must be cited and beaten or clearly distinguished)
| Work | Why it matters to us |
|---|---|
| QMF, Zhang et al. ICML 2023 (arXiv 2306.02050) | dynamic fusion weighted by energy-based quality; our closest fusion idea. Baseline in `run_val.py`. |
| AUAF, "Adaptive Uncertainty-Aware Fusion for Robust Multimodal Learning" (ACM, doi 10.1145/3770761.3777145) ⚠ | frozen CLIP, MC-dropout uncertainty + cross-modal consistency, down-weights unreliable inputs; very close to our "cross" signals. Must read and distinguish. |
| "When Does Quality-Aware Multimodal Fusion Matter? A Leakage-Safe Diagnostic" (arXiv 2606.26473) ⚠ | argues reported gains of quality-aware fusion can come from data correlations, not reliability. **Turn this into a strength:** run their kind of diagnostic on our gate. |
| MVF-PointCLIP, Neurocomputing 2025 (S0925231225018600) ⚠ | training-free multi-view fusion for PointCLIP that handles noisy depth views; overlaps our "views" signals. Must cite; depth only, no colour. |
| WOOPS (arXiv 2609.25793) ⚠ | zero-shot multimodal (point cloud + image) anomaly detection with a modality reliability calibration module. Different task, same spirit. |
| DiffCLIP (WACV 2024; venue checked 11 Dec), OpenDlign (NeurIPS 2024), CLIP2Point (ICCV 2023) | make depth look like photos (generated or aligned), but none uses the scan's measured colour. Supports our colour-branch novelty. |
| ULIP-2, OpenShape, Uni3D (2023) | big colour-point encoders; colour is a fixed input channel. A robustness comparison against one of them would make the paper much stronger. |
| TMC (ICLR 2021), Ma et al. (CVPR 2022) | uncertainty fusion; missing-modality fragility. |
**Not found so far:** a PointCLIP-family method that fuses measured per-point colour with depth, or a
class-agnostic reliability gate tested on held-out classes. Still not proof that nobody has done it; search again
before writing the paper.

## 3. Additions that would raise the level (ordered by value / cost)
| # | Addition | Why reviewers care | Cost | When |
|---|---|---|---|---|
| P1 | **Shuffled-signal and oracle controls:** permute the gate inputs across objects (if accuracy does not drop, the gate is not using reliability); oracle per-object weight as an upper bound | answers the leakage-safe diagnostic critique; shows how much room is left | hours, cached features | course (fits) |
| P2 | **Held-out classes:** train the gate on some classes, test on the others | proves the class-agnostic gate stays open-vocabulary; no competitor shows this ⚠ | hours, cached features | course (fits) |
| P3 | **Statistics:** paired bootstrap / McNemar for gate vs each baseline, 5 seeds | "better" must be significant | hours | course (fits) |
| P4 | **Real degraded data from our own robots** (Unitree Go2 / TurtleBot with an RGB-D camera): a few dozen objects, normal vs dim light, near vs far | real sensor failures, not simulated; strongest single upgrade for a robotics venue | days; needs lab time and Anas | after course |
| P5 | **Second dataset:** OmniObject3D (real scanned coloured objects, 190 classes; has a corruption benchmark OmniObject3D-C) ⚠ access by application; or DTTD (Azure Kinect, normal/dim/dark scenes) ⚠ | generalisation beyond ScanObjectNN; DTTD has real low light | days + data access | after course |
| P6 | Compare with a colour-point foundation model (ULIP-2 or OpenShape) under the same corruptions | shows whether fixed-channel colour models break when colour is bad | 1–3 days, GPU | after course |
| P7 | Compare with MVF-PointCLIP and AUAF (re-implementation or released code) | closest competitors | days | after course |

## 4. Possible venues (check official pages before planning)
| Venue | Type | Deadline found | Fit |
|---|---|---|---|
| IROS 2027 (Florence, 26 Sep–1 Oct 2027) | robotics conference | ~1 March 2027 (IEEE RAS list; one site says 2 March UTC) | good fit if P4 (real robot data) is done |
| IEEE RA-L | robotics journal, rolling | rolling; can be presented at IROS/ICRA | same as IROS, higher bar |
| SIU 2027 (Turkish IEEE signal processing conference) | 4-page conference | not announced yet (SIU 2026 page only) | realistic first paper; check the call |
| CVPR 2027 workshops (3D / robustness) | workshop | usually ~March–April ⚠ | fits without real-robot data |
| IEEE Sensors Letters / IEEE Access | journal | rolling | after P4–P6 |

## 5. Rules that keep the paper option open (apply now)
- Keep the test split untouched until the freeze; the paper uses the same frozen protocol.
- Save every result, including negative ones (WORK_LOG.md), with seeds and commands.
- Keep the code clean enough to release.
- Credit: this is Anas's course project; the method choices were proposed with AI help and are logged in
  `../AI_USE.md`. A paper's authorship and the professor's involvement are Anas's decisions.

## Sources (10 Dec 2026 searches)
QMF https://arxiv.org/abs/2306.02050 · AUAF https://dl.acm.org/doi/pdf/10.1145/3770761.3777145 ·
leakage-safe diagnostic https://arxiv.org/pdf/2606.26473 ·
MVF-PointCLIP https://www.sciencedirect.com/science/article/abs/pii/S0925231225018600 ·
WOOPS https://arxiv.org/pdf/2609.25793 · OpenDlign https://proceedings.neurips.cc/paper_files/paper/2024/file/b739cbaa0e94bfd7669d9573e9235411-Paper-Conference.pdf ·
OmniObject3D https://arxiv.org/pdf/2301.07525 · DTTD https://ar5iv.labs.arxiv.org/html/2302.05991 ·
ARID https://www.acin.tuwien.ac.at/en/?p=7711 · YCB-M https://arxiv.org/pdf/2004.11657.pdf ·
IROS 2027 dates https://www.ieee-ras.org/events/category/important-dates/deadlines/ , https://mldeadlines.com/conference/iros/ ·
SIU 2026 https://siu2026.pirireis.edu.tr/en

## 6. Download facts (checked 11 Dec 2026, nothing downloaded yet; each needs Anas's OK)
| Item | Source | Size | Licence | Access | Notes |
|---|---|---|---|---|---|
| OpenShape PointBERT ViT-B/32 RGB | huggingface.co/OpenShape/openshape-pointbert-vitb32-rgb (`model.pt`) | 101 MB | MIT | open | input XYZ+RGB, 10,000 points; missing colour = grey 0.4 |
| OpenShape PointBERT ViT-bigG/14 RGB | huggingface.co/OpenShape/openshape-pointbert-vitg14-rgb (`model.pt`) | 388 MB | not stated | open | main paper model; text side needs OpenCLIP ViT-bigG/14 (size not checked, several GB) |
| OpenShape code | github.com/Colin97/OpenShape_code | small | Apache-2.0 | open | needs pip `dgl`, `torch_redstone`, `einops`, `huggingface_hub`; dgl on Windows + torch 2.11 not checked |
| DTTD v1 (Azure Kinect) | Google Drive folder linked from github.com/augcog/DTTDv1 | not stated | **not stated** (no LICENSE in v1 repo) | **link dead (404, 11 Dec)** | RGB-D frames + masks; 10 objects; had `night` scenes; not available any more |
| DTTD v2 (iPhone) | huggingface.co/datasets/ZixunH/DTTD2-IPhone (`DTTD-Mobile.zip`) | 13.96 GB | MIT | open | RGB-D frames, 18 objects, 100 videos; noisy iPhone LiDAR depth; no low-light scenes stated |
| OmniObject3D | OpenXLab `omniobject3d/OmniObject3D-New` | 1.2 TB total; subsets possible | CC BY 4.0 | **Anas must create an OpenXLab account** | 6,000 objects, 190 classes |
| ULIP-2 PointBERT | link in github.com/salesforce/ULIP README | not confirmed | Salesforce LICENSE.txt (not read) | not confirmed | — |
Free space on D: 45.5 GB (11 Dec).

## 7. Plan for a Q2 journal (21 Dec 2026, after Anas asked "is it ready for publication?")
**Verdict (21 Dec):** the IEEE Access draft (`report/ieee_access/`) is right in format but too thin for a journal:
gain over a confidence-only gate ≈1 point (significant only on seen corruptions); 38% clean accuracy, OpenShape
alone is stronger on ScanObjectNN; only one real second dataset (DTTD); label-free threshold from 4 broken cases,
one variant post-hoc; Anas has not yet read the core papers. Anas chose: **not IEEE Access; aim for a Q2 journal,
after the course upload (23 Dec).**

**New main claim (D10 angle):** a reliability gate that works on one sensor fails silently on another, and the
failure can be caught cheaply without labels. Show it is general, not a quirk of our pipeline.

| Reviewer question | Work that answers it | Cost |
|---|---|---|
| Only your weak depth branch? | Same failure test on several fusion methods (averaging, QMF-style, confidence gate, ours) × 3D backbones (PointCLIP V2, OpenShape, maybe ULIP-2) | light, cached features |
| Sensor, or new objects/classes? | SUN RGB-D: same scene types and classes from 4 depth sensors → separates sensor change from class change | medium; several-GB download, needs Anas's OK |
| One real dataset enough? | 3 real sources: SUN RGB-D (4 sensors), DTTD-Mobile (done), OmniObject3D or CO3D | medium; OmniObject3D needs Anas's OpenXLab account |
| Does the label-free check work? | Freeze the spread rule + threshold in writing BEFORE the new sensors; compare with max-prob, entropy, energy, feature-distance shift detectors (AUROC) | light |
| What should a user do? | Fix section: label-free fallback + labels-per-class recovery curve on every sensor | light |
| Is it new? | Anas reads ~8 core papers; check closest: QMF; test-time adaptation under multimodal reliability bias ("READ", ICLR 2024 — verify); dataset-shift detection ("Failing loudly", 2019 — verify) | Anas's reading |

- Risk: the silent failure may not appear across SUN RGB-D sensors → still a finding ("depends on X"), story changes.
- Time: ≈4–6 weeks after 23 Dec; fits the dev laptop as light jobs.
- Venue types: applied vision / sensors journals (e.g. Pattern Recognition Letters, Machine Vision and Applications,
  Image and Vision Computing, IEEE Sensors Journal, Sensors). **Check the quartile on SJR/JCR for the current year.**
- 👉 Anas: course upload first; approve SUN RGB-D download; OpenXLab account; read the core papers; optionally ask
  the course teacher to guide or co-author.
