# DTTD-Mobile real: extra tests (2180 objects, 100 scenes, 18 classes)

Means: seen = SEEN conditions without camera-off, unseen = UNSEEN without clutter. Accuracy in %.

## Test 1: the five frozen ScanObjectNN gates

| gate | clean | seen | unseen | w(depth), clean |
|---|---:|---:|---:|---:|
| seed 0 | 19.1 | 14.3 | 12.7 | 0.67 |
| seed 1 | 17.5 | 12.9 | 11.7 | 0.74 |
| seed 2 | 16.8 | 12.4 | 11.2 | 0.74 |
| seed 3 | 17.8 | 13.1 | 12.0 | 0.72 |
| seed 4 | 14.2 | 10.8 | 10.0 | 0.75 |
| mean | 17.1 | 12.7 | 11.5 | 0.72 |
| std | 1.6 | 1.1 | 0.9 | 0.03 |

Colour only for reference: clean 30.1, seen 23.8, unseen 22.5.

## Test 2: few labels (scene-disjoint 5 folds × 10 draws; labelled objects from training scenes only)

| labels per class | method | clean | seen | unseen |
|---|---|---:|---:|---:|
| 1 (≈18 objects) | constant weight | 30.1 | 23.8 | 22.5 |
| 1 (≈18 objects) | frozen gate + bias | 30.1 | 23.7 | 22.4 |
| 1 (≈18 objects) | gate retrained on k labels | 28.8 | 22.5 | 21.3 |
| 5 (≈90 objects) | constant weight | 30.1 | 23.8 | 22.5 |
| 5 (≈90 objects) | frozen gate + bias | 30.1 | 23.8 | 22.5 |
| 5 (≈90 objects) | gate retrained on k labels | 29.8 | 23.4 | 22.2 |
| 10 (≈180 objects) | constant weight | 30.1 | 23.8 | 22.5 |
| 10 (≈180 objects) | frozen gate + bias | 30.1 | 23.8 | 22.5 |
| 10 (≈180 objects) | gate retrained on k labels | 30.4 | 23.8 | 22.6 |

Chosen values: k=1: constant w 0.00 [0.00–0.00], bias -38.1; k=5: constant w 0.00 [0.00–0.00], bias -39.8; k=10: constant w 0.00 [0.00–0.00], bias -39.6.

## Test 3: paired differences with 95% intervals (10,000 resamples of scenes)

| A − B | clean | seen | unseen |
|---|---:|---:|---:|
| colour only − depth only | +23.1 [+17.9, +28.2] | +16.8 [+12.9, +20.8] | +15.5 [+11.7, +19.4] |
| frozen gate, seed 0 − colour only | -11.1 [-14.4, -7.7] | -9.5 [-12.0, -7.0] | -9.8 [-12.4, -7.4] |
| frozen gate, 5-seed mean − colour only | -13.1 [-16.9, -9.2] | -11.1 [-14.0, -8.2] | -11.0 [-14.0, -8.2] |
| OpenShape B/32 − colour only | -7.1 [-11.4, -2.6] | -5.7 [-9.3, -2.1] | -4.8 [-8.0, -1.6] |
| constant weight, k=1 − colour only | -0.0 [-0.0, -0.0] | -0.0 [-0.0, -0.0] | -0.0 [-0.0, -0.0] |
| frozen gate + bias, k=1 − colour only | -0.0 [-0.0, +0.0] | -0.0 [-0.1, -0.0] | -0.1 [-0.1, -0.0] |
| gate retrained on k labels, k=1 − colour only | -1.3 [-2.5, -0.1] | -1.3 [-2.0, -0.5] | -1.2 [-1.9, -0.5] |
| constant weight, k=5 − colour only | -0.0 [-0.0, -0.0] | -0.0 [-0.0, -0.0] | -0.0 [-0.0, -0.0] |
| frozen gate + bias, k=5 − colour only | -0.0 [-0.0, -0.0] | -0.0 [-0.0, -0.0] | -0.0 [-0.0, -0.0] |
| gate retrained on k labels, k=5 − colour only | -0.4 [-1.3, +0.6] | -0.4 [-1.1, +0.2] | -0.3 [-0.8, +0.2] |
| constant weight, k=10 − colour only | -0.0 [-0.0, -0.0] | -0.0 [-0.0, -0.0] | -0.0 [-0.0, -0.0] |
| frozen gate + bias, k=10 − colour only | -0.0 [-0.0, -0.0] | -0.0 [-0.0, -0.0] | -0.0 [-0.0, -0.0] |
| gate retrained on k labels, k=10 − colour only | +0.2 [-1.0, +1.6] | +0.0 [-0.8, +0.9] | +0.1 [-0.5, +0.7] |
| gate trained on all DTTD training scenes − colour only | +1.9 [+0.3, +3.7] | +1.1 [+0.1, +2.3] | +0.7 [-0.1, +1.7] |
| conf-only gate trained on DTTD − colour only | -0.0 [-0.0, +0.0] | +0.0 [-0.0, +0.0] | -0.0 [-0.0, +0.0] |
| oracle − gate trained on all DTTD training scenes | +3.0 [+2.1, +4.0] | +2.1 [+1.4, +3.0] | +3.5 [+2.5, +4.6] |
| gate retrained on k labels, k=10 − gate trained on all DTTD training scenes | -1.6 [-2.5, -0.9] | -1.1 [-1.6, -0.6] | -0.7 [-1.1, -0.3] |
