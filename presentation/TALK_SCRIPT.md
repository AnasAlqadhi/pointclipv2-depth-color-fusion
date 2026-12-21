# Talk script (about 4 minutes, 8 slides)


The same text is in the speaker notes of `Alqadhi_YZM5110_Practical_Talk.pptx`. Rebuild the deck with
`python presentation/build_talk.py`. Times are a guide; slides 3, 5 and 7 carry the new work.

## Slide 1 (15 s)

Hello, I am Anas. In my research project I studied PointCLIP V2. In this practical project I build on it. A robot scanning an object has two kinds of evidence: depth, which is the shape, and colour. The question is which one it should trust, for this object, right now.

## Slide 2 (25 s)

A quick review. PointCLIP V2 turns a 3D scan into ten depth pictures and lets a frozen CLIP model pick the class name, with no 3D training. I reproduced it, then I turned the objects, and it lost up to 9 points. The lesson: with geometry only, there is nothing to fall back on when the scan is bad. So this time I added a second modality.

## Slide 3 (40 s)

Here is what is new. From the same coloured scan I render colour pictures from exactly the same ten viewpoints as the depth pictures, so the two are pixel-aligned. Both go into the same frozen CLIP. Then a very small gate, only 737 weights, reads 21 signals about how reliable each branch looks right now: how confident it is, whether its ten views agree, whether the two branches agree, and how bright and colourful the input is. It outputs one weight per object. CLIP is never trained; only the gate is.

## Slide 4 (25 s)

To keep the test fair, every choice was made on a validation split. Then I froze the design in writing, with file hashes, and only then ran the official test split once: 587 real scans. I tested clean scans and nine failures. Five were seen when training the gate; four were never seen, including colour that comes from a different object.

## Slide 5 (40 s)

On clean test scans, depth alone gets 25 percent and colour alone 33.6. Simply averaging them is worse than colour alone, and a fixed weight is worse still. The gate reaches 38 percent, the only zero-shot method above the better single branch. Under failures it beats the fixed rules by about 6 to 7.5 points, also on the four failures it never saw, and all intervals are above zero. To be honest: against a learned gate that only reads confidence, the gain is only about one point. It costs about 41 milliseconds per object.

## Slide 6 (35 s)

This is the demo. The same table: on a clean scan the gate trusts colour and the answer is right. When the camera is dark, it switches fully to depth and the answer stays right. And here is the known failure: if the colour belongs to another object, the gate trusts the wrong colour and says 'bag'. The demo reproduces the gate weights of the test run exactly.

## Slide 7 (40 s)

After the freeze I tried a real phone sensor, DTTD-Mobile, recorded with an iPhone LiDAR. Here the depth branch collapses to near chance, 7 percent, but it becomes more confident, not less. So the frozen gate keeps trusting it and ends 11 points below colour alone, with no warning. The good news: the collapse is visible without labels, because depth gives the same answer for 86 percent of objects. A label-free check that falls back to colour recovers 30 percent, and retraining the gate on the new sensor gives 32.

## Slide 8 (20 s)

To sum up: colour helps depth, but only if the robot decides for each object which one to trust. A tiny gate does this and stays robust under failures it never saw. And a gate tuned on one sensor can fail silently on another, so it should be checked before it is trusted. Thank you. I am happy to take questions.

Total: about 240 seconds.
