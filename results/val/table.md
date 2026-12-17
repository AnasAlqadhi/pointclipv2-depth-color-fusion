Validation accuracy (%), 464 objects. Levels 1-3 averaged. Unseen (never used for training or selection): colour_shift, occlusion, clutter, conflict. Learned rows: mean of 5 seeds.

| method | clean | no camera | low_light | depth_noise | dropout | yaw | colour_shift | occlusion | clutter* | conflict* | seen mean | unseen mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| depth_only | 30.4 | 30.4 | 30.4 | 17.4 | 22.1 | 30.8 | 30.4 | 18.1 | 28.0 | 30.4 | 25.9 | 25.5 |
| colour_only | 32.1 | 2.8 | 25.7 | 13.2 | 22.1 | 31.5 | 30.8 | 21.8 | 30.2 | 6.7 | 22.3 | 24.4 |
| average | 32.3 | 30.4 | 26.3 | 16.7 | 23.6 | 33.8 | 31.9 | 23.2 | 30.2 | 19.4 | 26.0 | 26.9 |
| fixed_weight | 34.9 | 30.4 | 27.8 | 15.7 | 23.9 | 33.9 | 32.8 | 22.2 | 30.0 | 20.9 | 26.4 | 27.0 |
| energy_weight (QMF-style, no training) | 30.4 | 30.4 | 30.4 | 17.4 | 22.1 | 30.9 | 30.4 | 18.1 | 28.0 | 30.4 | 25.9 | 25.5 |
| gate (all signals) | 40.9 | 30.4 | 35.9 | 22.8 | 32.1 | 39.8 | 39.9 | 28.0 | 36.8 | 25.9 | 33.1 | 33.3 |
| gate without conf | 40.5 | 30.4 | 36.6 | 23.1 | 31.7 | 40.3 | 40.0 | 28.0 | 36.5 | 24.6 | 33.3 | 33.1 |
| gate without views | 40.1 | 30.4 | 35.7 | 23.3 | 32.3 | 40.0 | 40.0 | 27.8 | 36.8 | 26.7 | 33.2 | 33.4 |
| gate without cross | 39.9 | 30.4 | 35.5 | 22.8 | 32.0 | 39.9 | 39.6 | 27.9 | 37.0 | 24.9 | 32.9 | 33.0 |
| gate without colour | 40.8 | 30.4 | 35.3 | 23.1 | 31.4 | 40.2 | 39.5 | 27.2 | 36.5 | 24.7 | 32.9 | 32.7 |
| gate conf only (learned QMF-like) | 39.7 | 30.4 | 35.3 | 21.5 | 30.4 | 39.7 | 38.7 | 26.7 | 36.8 | 25.0 | 32.2 | 32.3 |
| control: gate with shuffled signals | 33.0 | 30.4 | 29.1 | 14.9 | 22.8 | 32.1 | 31.3 | 19.9 | 29.2 | 21.3 | 25.7 | 25.5 |
| oracle per-object weight (upper bound, uses labels) | 46.3 | 30.4 | 41.6 | 31.8 | 39.9 | 46.6 | 45.0 | 36.4 | 42.2 | 34.9 | 39.7 | 40.2 |
| probe (learned concat, closed-set) | 79.6 | 70.6 | 76.7 | 71.9 | 73.9 | 80.3 | 75.7 | 65.9 | 70.4 | 33.3 | 75.6 | 66.1 |
