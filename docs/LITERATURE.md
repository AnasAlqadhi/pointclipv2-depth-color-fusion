# Closest alternatives and novelty (T12–T13)

> **Status: draft, compiled by Claude with web search on 10 Dec 2026.** Anas has not read these papers yet.
> Do not present this file as Anas's reading. Every claim about a paper must be checked against the paper itself
> before it goes into the report. Items marked ⚠ are from search summaries only, not yet verified in the full text.

## Core papers for Anas to read (T14), in this order
1. **PointCLIP V2** (Zhu et al., ICCV 2023), already in `../papers/03_PointCLIPV2_Zhu2023_TARGET.pdf`. The depth branch.
2. **QMF: Provable Dynamic Fusion for Low-Quality Multimodal Data** (Zhang et al., ICML 2023), arXiv 2306.02050.
   The closest fusion idea: weight each modality by an estimate of its quality. Our main thing to differ from.
3. **Are Multimodal Transformers Robust to Missing Modality?** (Ma et al., CVPR 2022), arXiv 2204.05454.
   Why missing inputs matter: fused models can do worse than one modality alone when a modality is missing.
4. **Trusted Multi-View Classification** (Han et al., ICLR 2021), arXiv 2102.02051. Uncertainty-aware fusion
   (Dirichlet evidence + Dempster–Shafer); later work says it is sensitive to conflicting views.
Optional: DiffCLIP (AAAI 2024), ULIP-2 (arXiv 2305.08275), OpenShape (arXiv 2305.10764).

## Comparison table (draft)
| Work | What it does | Inputs | Training needed | Where it falls short for our robot setting | How our work differs |
|---|---|---|---|---|---|
| PointCLIP (CVPR 2022) | zero-shot 3D recognition: sparse depth views → frozen CLIP | geometry only | none (zero-shot) | ignores colour; one modality, so a bad scan has no fallback | adds a pixel-aligned colour branch and reliability-weighted fusion |
| PointCLIP V2 (ICCV 2023) | realistic depth projection + GPT prompts → frozen CLIP | geometry only | none; but the released prompts/view weights were selected on test labels (research project finding) | same as above; pose-sensitive (research project); prompt selection uses test labels | all choices on a scene-grouped validation split; test touched once |
| CLIP2Point (ICCV 2023) ⚠ | pre-trains an image–depth alignment to close the depth-vs-photo gap | geometry only | contrastive pre-training | still geometry only; extra pre-training | keeps CLIP frozen; uses the scan's real colour for the photo-like view instead |
| DiffCLIP (AAAI 2024) ⚠ | turns depth maps into photo-like RGB with Stable Diffusion + ControlNet, then CLIP | geometry only (colour is *generated*) | none for CLIP; heavy diffusion at inference | invented colour cannot help when shape is ambiguous; large compute per object | uses the sensor's *measured* colour, cheap rendering, and measures latency |
| ULIP-2 / OpenShape / Uni3D (2023) ⚠ | large 3D encoders aligned to CLIP space; coloured points as input | geometry + colour as one fused input | large-scale 3D pre-training | colour is a fixed input channel, so robustness to a dark/missing/wrong camera is not what their reported evaluations focus on (⚠ check); heavy to retrain | modalities stay separate and are weighted per object; tested with missing, degraded and conflicting colour |
| QMF (ICML 2023) | dynamic late fusion weighted by energy-based uncertainty of each modality; theory for why dynamic beats static | any modalities, trained unimodal networks | trains unimodal networks + fusion | general benchmarks (image–text, RGB-D scenes ⚠); not frozen zero-shot 3D branches; quality signal is per-modality confidence only | signals specific to multi-view projection (agreement across the 10 views, agreement between modalities); frozen encoders; a **QMF-style energy weighting is one of our baselines**, so the ablation shows whether our extra signals matter |
| TMC (ICLR 2021) | evidential (Dirichlet + Dempster–Shafer) fusion with uncertainty | multi-view features | trained | follow-ups report sensitivity to conflicting views | we test conflict explicitly (colour from another object) |
| Ma et al. (CVPR 2022) | shows multimodal transformers break when a modality is missing; searches fusion strategy | image–text | trained transformers | not 3D, not sensors | we test missing colour and report when fusion falls below the best single branch |
| Robot RGB-D open-vocabulary pipelines (OV-MAP 2025, DROP-CLIP 2024, OpenNav 2024) ⚠ | CLIP on RGB for labels, depth for 3D localisation | RGB + depth | varies | colour carries the recognition, depth mainly locates; no per-object reliability weighting between the two for recognition ⚠ | depth and colour are both recognition evidence, weighted per object by reliability |

## Draft novelty statement (Anas rewrites it in his own words, T15)
1. **Unresolved problem:** projection-based zero-shot 3D recognition (PointCLIP family) uses geometry only, and
   colour-using 3D models fuse colour as a fixed input. Neither says how much to trust shape versus colour *for
   this object right now*, when the camera may be dark, the scan sparse or occluded, or the two disagree.
2. **What we build:** a frozen-CLIP system with two pixel-aligned branches rendered from the same scan (depth and
   measured colour) and a small reliability gate. The gate learns from cheap per-object signals (each branch's
   confidence, agreement across its 10 views, agreement between branches) and outputs per-object branch weights.
   Everything is selected on validation only.
3. **Why multimodal:** shape and colour fail in different conditions (darkness hurts colour, sparse or noisy scans
   hurt shape), so a combination can stay reliable when one of them is not.
4. **Test:** against depth-only, colour-only, equal averaging, a tuned fixed weight, a QMF-style energy weighting,
   and a learned concatenation probe; on clean, seen-corruption and unseen-corruption conditions (D6); ablating
   each signal group; reporting latency and memory; on the official test split and on the 63-object unseen-room
   subset (D5).

## Sources (from the 10 Dec searches)
- PointCLIP: https://arxiv.org/pdf/2112.02413 · PointCLIP V2: https://arxiv.org/pdf/2211.11682.pdf
- CLIP2Point: https://arxiv.org/pdf/2210.01055.pdf · DiffCLIP: https://ojs.aaai.org/index.php/AAAI/article/view/28088/28182
- ULIP-2: https://arxiv.org/html/2305.08275v4 · OpenShape: https://arxiv.org/html/2305.10764v2 · Uni3D: https://arxiv.org/pdf/2310.06773
- QMF: https://arxiv.org/abs/2306.02050 (PMLR 202: https://proceedings.mlr.press/v202/zhang23ar.html)
- TMC: https://arxiv.org/pdf/2102.02051 · conflict sensitivity (TUNED): https://arxiv.org/html/2409.00755v1
- Ma et al.: https://arxiv.org/abs/2204.05454
- ModelNet-C (corruptions): https://arxiv.org/pdf/2202.03377
- OV-MAP: https://arxiv.org/html/2506.11585v1 · DROP-CLIP: https://arxiv.org/html/2406.18742v3
