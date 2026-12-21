# Talk script (about 6 minutes, 19 slides, 4 parts)

The same text is in the speaker notes of `Alqadhi_YZM5110_Practical_Talk.pptx`. Written for listeners who may
have forgotten the research project: the problem, what I did before, what is new, and whether it was worth it.
Rebuild: `python presentation/build_talk.py` (pictures: `scripts/make_talk_figures.py`, validation objects only).

Total of the timings below: about 369 s. **To keep it to 4–5 minutes**, skip slide 12 (fair test), slide 15
(phone sensor) and slide 18 (what changed); the story still holds without them.
### Slide 1 (12 s)

Hello, I am Anas. This is my practical project. It continues my research project, so I will start with a short reminder of the problem and of what I did last time, and then show what is new.


## Part 1 · The problem

### Slide 2 (3 s)

Part one: what problem does a robot face?

### Slide 3 (20 s)

A robot like this one has a 3D sensor. It scans an object and gets a cloud of 3D points, often with a colour for each point. Then it has to say what the object is. And we want it zero-shot: it should also name objects it was never trained on, just from a list of class names.

### Slide 4 (25 s)

Here is one real object under ten conditions: its depth picture on top and its colour picture below. If the camera is off there is no colour at all. A dark or tinted camera hurts colour but not depth. A noisy or sparse scan hurts depth. And sometimes the colour belongs to a different object. So the robot has two senses that break in different ways, and the question is which one to trust right now.


## Part 2 · What I did before

### Slide 5 (3 s)

Part two: what did I do before, in the research project?

### Slide 6 (25 s)

Last time I studied PointCLIP V2. It takes the 3D points, renders ten depth pictures from virtual cameras, and asks CLIP, a model trained on photos and captions, which sentence fits best, for example 'a depth map of a chair'. There is no 3D training at all. I reproduced it: 63.61 percent, against 64.22 in the paper.

### Slide 7 (20 s)

Then I turned every object, in steps, and changed nothing else. Accuracy fell from 63.6 to 54.5 percent: more than 9 points lost, just by turning. A cheap fix, turning each object back first, made it stable, but it was a patch, not a full answer.

### Slide 8 (25 s)

So three things were still missing. First, only one sense: depth only, so when the scan is bad there is nothing to fall back on. Second, my turning test used clean computer models, not real scans. Third, the released sentences were tuned on the test labels; with plain sentences my copy scored only 32.5 percent. My last slide said the next step was real scans and choices made without the test set. That is what this project does.


## Part 3 · What is new

### Slide 9 (3 s)

Part three: what is new in this project?

### Slide 10 (25 s)

The idea of this project is simple. Depth breaks when the scan is noisy, sparse or hidden. Colour breaks when the camera is dark, tinted, or sees the wrong object. In my tests they fail on different objects. So the robot should use both, and decide for every single object how much to trust each one.

### Slide 11 (35 s)

Here is what I built. The depth branch is PointCLIP V2, as before. New: from the same scan I render colour pictures from exactly the same viewpoints, and send them to the same frozen CLIP. Then a very small gate, only 737 weights, reads 21 signals about how reliable each branch looks right now: how confident it is, whether its views agree, whether the two branches agree, and how bright the colours are. It gives each object its own weight. Only the gate is trained.

### Slide 12 (20 s)

To fix the third gap, the test is fair. Every choice was made on a validation split, the design was frozen in writing, and only then did I run the official test split once: 587 real scanned objects, like these, with their own colours. And I tested nine failures, four of which the gate never saw.

### Slide 13 (30 s)

On clean test scans, depth alone gets 25 percent and colour alone 33.6. Simply averaging them is worse than colour alone. The gate reaches 38 percent, the only zero-shot method above the better single branch. Under failures it beats the fixed rules by about 6 to 7.5 points, also on failures it never saw. To be honest: against a learned gate that only reads confidence, the gain is small, about one point.

### Slide 14 (30 s)

This is the demo. The bars show how much the gate trusts depth, in blue, and colour, in orange. On a clean scan of this table it trusts colour and is right. When the camera is dark, it switches fully to depth and stays right. And the known failure: if the colour belongs to another object, it trusts the wrong colour and says 'bag'.

### Slide 15 (30 s)

After the freeze I also tried a real phone sensor, an iPhone LiDAR. Here depth collapses to near chance, 7 percent, but it becomes more confident, not less. So the frozen gate keeps trusting it and ends 11 points below colour alone, with no warning. The good news: the collapse is visible without labels, because depth gives the same answer for 86 percent of objects. A label-free check recovers 30 percent, and retraining the gate on the phone data gives 32.


## Part 4 · Was it worth it?

### Slide 16 (3 s)

Part four: was the continued work worth it?

### Slide 17 (25 s)

So, was it worth it? On the same real scans, PointCLIP V2 alone, the method I studied last time, gets 25 percent. With my colour branch and gate: 38 percent, almost 13 points more, and the interval is well above zero. When objects are turned, my weak spot last time, it is 37.7 against 25.3. And the gain stays under failures, including ones it never saw.

### Slide 18 (20 s)

Here is the whole story on one slide. Last time: depth only, mainly clean models, sentences tuned on the test set, and one failure. This project: depth and colour weighted per object, real scans and a real phone sensor, every choice on validation with one test run, and nine failures. What is still open: a gate tuned on one sensor can fail on another.

### Slide 19 (15 s)

To sum up: weigh depth and colour for each object; on the same real scans this takes PointCLIP V2 from 25 to 38 percent; and with a new sensor, check the gate before you trust it. Thank you. I am happy to take questions.
