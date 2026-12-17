Closed-set track, validation accuracy (%), 464 objects, mean of 5 seeds. Unseen (never used for training or selection): colour_shift, occlusion, clutter, conflict.

| method | clean | no camera | low_light | depth_noise | dropout | yaw | colour_shift | occlusion | clutter* | conflict* | seen mean | unseen mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| depth head only | 72.9 | 72.9 | 72.9 | 62.6 | 64.6 | 73.0 | 72.9 | 55.4 | 59.6 | 72.9 | 68.9 | 64.7 |
| colour head only | 72.2 | 2.8 | 67.9 | 65.0 | 67.7 | 73.7 | 69.1 | 61.0 | 67.9 | 2.3 | 64.1 | 57.6 |
| heads: average | 76.9 | 72.9 | 72.9 | 70.2 | 69.9 | 77.1 | 74.9 | 63.2 | 67.7 | 29.7 | 72.9 | 64.0 |
| heads: fixed weight | 77.4 | 72.9 | 73.2 | 69.5 | 69.1 | 77.1 | 75.6 | 62.0 | 66.7 | 54.4 | 72.6 | 66.7 |
| heads + gate (all signals) | 76.2 | 72.9 | 73.6 | 70.3 | 70.7 | 76.9 | 74.5 | 63.0 | 68.7 | 37.7 | 73.1 | 64.9 |
| control: heads + gate, shuffled signals | 77.2 | 72.9 | 73.5 | 69.7 | 71.0 | 77.4 | 74.4 | 62.7 | 68.5 | 32.8 | 73.2 | 64.1 |
| heads + conf-only gate (QMF-like) | 76.4 | 72.9 | 73.6 | 70.1 | 69.9 | 77.2 | 74.3 | 63.1 | 67.9 | 32.3 | 73.0 | 64.1 |
| concat probe (early fusion) | 79.6 | 70.6 | 76.7 | 71.9 | 73.9 | 80.3 | 75.7 | 65.9 | 70.4 | 33.3 | 75.6 | 66.1 |
