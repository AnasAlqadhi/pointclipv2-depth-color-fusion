# Talk script (about 4 minutes, 8 slides)

The same text is in the speaker notes of `Alqadhi_YZM5110_Practical_Talk.pptx`. The slides are mostly pictures
and charts, so this script carries the explanation. Rebuild: `python presentation/build_talk.py`
(pictures: `scripts/make_talk_figures.py`, validation objects only). Slides 3, 5 and 7 carry the new work.

## Slide 1 (15 s)

Hello, I am Anas. In my research project I studied PointCLIP V2. In this practical project I build on it. A robot scanning an object has two kinds of evidence: depth, which is the shape, and colour. The question is which one it should trust, for this object, right now.

## Slide 2 (25 s)

A quick review. PointCLIP V2 turns a 3D scan into depth pictures and lets a frozen CLIP model pick the class name, with no 3D training. I reproduced it, then I turned the objects: accuracy fell from 63.6 to 54.5 percent, about 9 points, just by turning. With geometry only, there is nothing to fall back on. So this time I added a second modality: colour.

## Slide 3 (40 s)

Here is what is new. From the same coloured scan I render colour pictures from exactly the same viewpoints as the depth pictures. Both go into the same frozen CLIP. Then a very small gate, only 737 weights, reads 21 signals about how reliable each branch looks right now: how confident it is, whether its views agree, whether the two branches agree, and how bright and colourful the input is. It gives each object its own weight between depth and colour. CLIP is never trained; only the gate is.

## Slide 4 (25 s)

Here is one object under every condition I tested: depth on top, colour below. Each failure hurts one modality more than the other. Five failures were used to train the gate; four it never saw, including colour that comes from a different object. Every choice was made on validation, the design was frozen in writing, and only then did I run the official test split once: 587 real scans.

## Slide 5 (40 s)

On clean test scans, depth alone gets 25 percent and colour alone 33.6. Simply averaging them is worse than colour alone, and a fixed weight is worse still. The gate reaches 38 percent, the only zero-shot method above the better single branch. Under failures it beats the fixed rules by about 6 to 7.5 points, also on the failures it never saw, and all intervals are above zero. To be honest: against a learned gate that only reads confidence, the gain is small, about one point. It costs about 41 milliseconds per object.

## Slide 6 (35 s)

This is the demo. The bars show how much the gate trusts depth, in blue, and colour, in orange. The same table: on a clean scan the gate trusts colour and the answer is right. When the camera is dark, it switches fully to depth and the answer stays right. And the known failure: if the colour belongs to another object, the gate trusts the wrong colour and says 'bag'.

## Slide 7 (40 s)

After the freeze I tried a real phone sensor, recorded with an iPhone LiDAR. Here the depth branch collapses to near chance, 7 percent, but it becomes more confident, not less. So the frozen gate keeps trusting it and ends 11 points below colour alone, with no warning. The good news: the collapse is visible without labels, because depth gives the same answer for 86 percent of objects. A label-free check that falls back to colour recovers 30 percent, and retraining the gate on the phone data gives 32.

## Slide 8 (20 s)

To sum up: weigh depth and colour for each object. A tiny gate does this, 38 against 33.6 percent, and stays better under failures it never saw. And a gate tuned on one sensor can fail silently on another, so check it before you trust it. Thank you. I am happy to take questions.

Total: about 240 seconds.
