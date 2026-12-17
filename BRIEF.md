# YZM5110 Practical Project: brief (as pasted by Anas, 10 Dec 2026)

Course weight 30%. Individual. **Due: Week 12, 23 December 2026.** Submission: detailed report and runnable repository.

## 1. Purpose
Choose a real problem and build a multimodal system that offers an original contribution to solving it. At least
two modalities. Explain why you chose them and show, through evaluation, what their combination contributes.
Describe who would use the system and what they need, what information they would actually have, and how you
would know the system was useful. An interface may help demonstrate it; the main work is the implementation and
the experiments.

## 2. Establish novelty
Look at the closest papers, tools, products and tutorials: what they solve and what they leave unresolved in your
setting. Building a system for the first time is not by itself novel. No need for a new foundation model or SOTA.
You may formulate a problem differently, develop a method, change how modalities interact, or demonstrate a
capability the closest alternatives do not provide. Renaming a tutorial, wrapping an API, or only changing the
dataset is not enough.

Novelty statement:
1. What problem remains unresolved in the closest alternatives?
2. What specifically will you develop that those alternatives do not provide?
3. Why is multimodal learning necessary or useful for this contribution?
4. Which experiment will test whether the contribution works?

Comparison table: what the closest alternatives can do, where they fall short, how this work differs. Claims must
be supported by literature and experiments; no need to prove nobody had a similar idea.

## 3. Design and implement
Per modality: data source, preparation, representation, role. Show where information is aligned or combined and
which parts learn. State any difference between training-time and deployment-time inputs. Get a simple baseline
working first. Use diagrams. Small models, frozen encoders, limited adaptation or focused inference are fine.

## 4. Evaluate (all required)
| Evaluation | Question |
|---|---|
| Simple reference system | Does the extra complexity beat a defensible baseline? |
| Appropriate unimodal alternatives | What does the second modality contribute? |
| Ablation of your contribution | Does the new component explain the improvement? |
| Missing, corrupted or conflicting inputs | How does the system behave when evidence is unreliable? |
| Quality and resource measurements | Performance at what latency, memory, compute or other cost? |
| Failure analysis | Which cases remain unsolved, and why? |

Failure tests should reflect real use (a missing sensor and a noisy sensor may need different responses). Repeat
experiments where randomness matters, or explain why not. Mixed or negative results: say so directly; still need a
working implementation and detailed evaluation.

## 5. Deliverables
- **Report:** `Alqadhi_YZM5110_Practical.pdf`, repository URL on the first page, academic layout, no page limit.
  Suggested structure: (1) problem, intended use, measurable success criteria; (2) closest alternatives and novelty
  statement; (3) modalities, data, access conditions, ethics; (4) architecture, learning method, implementation
  decisions; (5) protocol, baselines, controls; (6) results, resources, failure analysis; (7) limitations and
  conclusions supported by evidence.
- **Repository:** public, pinned commit or tag; setup, dependency versions, data-access instructions, exact run
  commands, configs, seeds, saved results, scripts for every table and figure; a small runnable example plus full
  evaluation instructions; resource requirements and external dependencies; limits of reproducibility.
- **Demo and presentation:** a typical working example, then a failing or degraded-input case; explain the
  contribution and each modality's role; link to evaluation results; run instructions plus a recording as fallback.
