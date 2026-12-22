# Demo recording guide (T38, Anas records; about 3 minutes)

The brief asks for a typical working example first, then a failing or degraded-input case. You need to explain
the contribution and each modality's role, and link to the results. The recording is the fallback in case the
live demo fails.

## Easy way: speak over the prepared video (3 minutes)
`submission/Alqadhi_YZM5110_Practical_Demo_Silent.mp4` replays the real saved outputs of the three cases, with captions
(built by `demo/make_demo_video.py`). Open it full screen, start a screen recording with the microphone on, play it and
explain it in your own words. Save the recording as `submission/Alqadhi_YZM5110_Practical_Demo.mp4`.

| time | on screen | idea to explain |
|---|---|---|
| 0:00 | title | who you are, and the question: depth or colour? |
| 0:07 | how it works | one scan, two kinds of pictures, one small gate that sets the trust |
| 0:29 | case 1, table | clean: trusts colour (0.97). Dark camera: trusts depth (1.00). Right both times |
| 1:08 | case 2, bag | colour corrects depth. Camera off: only depth is left, so the answer is wrong |
| 1:45 | case 3, box | the colour belongs to another object; the gate trusts it and says "bag" |
| 2:24 | results | 38.0% gate, 33.6% colour, 25.0% depth; only 1.1 points over a confidence-only gate |
| 2:46 | end | where the code is |

No working GPU? Add `--cpu` to the commands below (about 4 s per scan) and `--out some_folder` to keep the saved pictures.

## Before recording
1. Close other GPU programs.
2. Open a terminal in `practical/` and run the three cases once, so the GPU is warm and the pictures exist:
   ```powershell
   ../project/.venv/Scripts/python.exe demo/demo.py --case typical_then_low_light
   ../project/.venv/Scripts/python.exe demo/demo.py --case colour_rescues_depth
   ../project/.venv/Scripts/python.exe demo/demo.py --case conflict_failure
   ```
3. Record with the Windows Snipping Tool (Record) or the Xbox Game Bar (Win+Alt+R).

## What to show and say (suggested; say it in your own words)
| time | show | say |
|---|---|---|
| 0:00–0:30 | `report/figures/architecture.png` | The robot has a coloured scan. Depth (shape) and colour (appearance) are rendered from the same 10 viewpoints. Frozen CLIP scores each one against the class names (language). A tiny gate decides, per object, how much to trust each. |
| 0:30–1:15 | run case 1 in the terminal, then open `demo/out/typical_then_low_light.png` | Typical case: a table. On the clean scan the gate trusts colour (0.97) and the answer is right. With a dark camera it switches to depth (1.00) and is still right. |
| 1:15–1:50 | `demo/out/colour_rescues_depth.png` | Colour fixes a depth mistake (a bag). With the camera off, depth alone is wrong: fusion cannot invent evidence. |
| 1:50–2:30 | `demo/out/conflict_failure.png` | The failure: the colour comes from another object. The gate trusts it and says "bag". The branches disagree too often on normal scans for disagreement to be a warning sign. |
| 2:30–3:00 | `results/figures/fig_accuracy_by_condition.png` | On 587 test objects, evaluated once: 38.0% clean, against 25.0% depth only and 33.6% colour only, and +6 to +8 points over fixed fusion under failures. The gain over a confidence-only gate is small, about 1 point. |

## After recording
- Save the video as `submission/Alqadhi_YZM5110_Practical_Demo.mp4`. It is not committed to git, because it is
  too large.
- Upload it where the course allows (or to an unlisted link). Tell Claude the link, so it replaces `REC_TBD` in
  the report.
