# OpenShape + our colour branch, with a reliability gate

### ScanObjectNN validation, OpenShape b32 (464 objects; gate trained on the training split)

| condition | OpenShape only | colour only | equal weights (0.5) | fixed weight (train NLL) | gate | oracle per-object weight (uses labels) | w(OpenShape), gate |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean:0 | 49.1 | 32.1 | 50.0 | 51.3 | 51.4 | 60.1 | 0.80 |
| colour_missing:0 | 44.2 | 0.0 | 44.2 | 44.2 | 44.2 | 44.2 | 1.00 |
| low_light:1 | 47.8 | 28.4 | 45.7 | 48.7 | 47.8 | 59.9 | 0.84 |
| low_light:2 | 45.0 | 23.7 | 41.6 | 44.4 | 45.6 | 54.7 | 0.90 |
| low_light:3 | 43.3 | 25.0 | 40.9 | 43.1 | 44.0 | 51.9 | 0.91 |
| depth_noise:1 | 44.4 | 22.6 | 43.8 | 45.7 | 46.4 | 56.0 | 0.75 |
| depth_noise:2 | 34.9 | 13.1 | 31.7 | 35.1 | 35.1 | 42.9 | 0.66 |
| depth_noise:3 | 22.8 | 3.9 | 17.7 | 21.1 | 19.8 | 31.7 | 0.55 |
| dropout:1 | 46.1 | 27.6 | 46.1 | 47.4 | 49.3 | 58.8 | 0.78 |
| dropout:2 | 43.1 | 24.4 | 39.7 | 42.5 | 44.5 | 53.0 | 0.75 |
| dropout:3 | 26.1 | 14.4 | 24.8 | 26.5 | 27.1 | 39.7 | 0.60 |
| yaw:1 | 49.8 | 31.9 | 48.7 | 51.5 | 50.9 | 59.7 | 0.79 |
| yaw:2 | 48.5 | 31.2 | 48.3 | 49.8 | 51.4 | 60.1 | 0.79 |
| yaw:3 | 50.6 | 31.2 | 48.5 | 50.9 | 51.9 | 61.0 | 0.79 |
| colour_shift:1 | 50.2 | 30.8 | 48.5 | 50.6 | 52.1 | 61.9 | 0.77 |
| colour_shift:2 | 48.9 | 31.7 | 46.3 | 49.4 | 50.5 | 62.3 | 0.75 |
| colour_shift:3 | 46.8 | 30.0 | 45.7 | 46.3 | 47.5 | 58.0 | 0.72 |
| occlusion:1 | 38.8 | 26.3 | 39.2 | 40.3 | 41.7 | 51.9 | 0.76 |
| occlusion:2 | 33.2 | 20.9 | 32.8 | 34.9 | 34.8 | 44.6 | 0.73 |
| occlusion:3 | 23.7 | 18.3 | 25.0 | 24.8 | 25.4 | 36.6 | 0.72 |
| clutter:0 | 53.7 | 30.2 | 53.0 | 53.7 | 53.3 | 65.7 | 0.83 |
| conflict:0 | 40.3 | 6.7 | 31.7 | 39.4 | 35.7 | 46.8 | 0.73 |
| **mean SEEN (no camera-off)** | 42.4 | 23.8 | 40.6 | 42.9 | 43.5 | 53.1 | |
| **mean UNSEEN** | 41.9 | 24.4 | 40.3 | 42.4 | 42.6 | 53.5 | |

Fixed weight on OpenShape chosen on train: 0.80. Gate − OpenShape only (object bootstrap): clean +2.2 [+0.8, +3.8], seen +1.0 [+0.2, +1.9], unseen +0.7 [-0.2, +1.6].

### ScanObjectNN validation, OpenShape g14 (464 objects; gate trained on the training split)

| condition | OpenShape only | colour only | equal weights (0.5) | fixed weight (train NLL) | gate | oracle per-object weight (uses labels) | w(OpenShape), gate |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean:0 | 55.2 | 32.1 | 55.8 | 55.6 | 56.6 | 67.0 | 0.89 |
| colour_missing:0 | 53.4 | 0.0 | 53.4 | 53.4 | 53.4 | 53.4 | 1.00 |
| low_light:1 | 50.0 | 28.4 | 49.1 | 51.1 | 50.3 | 61.0 | 0.89 |
| low_light:2 | 50.4 | 23.7 | 45.5 | 50.4 | 50.8 | 58.2 | 0.92 |
| low_light:3 | 50.6 | 25.0 | 47.0 | 50.6 | 50.5 | 58.4 | 0.92 |
| depth_noise:1 | 44.8 | 22.6 | 42.2 | 45.7 | 47.6 | 54.3 | 0.83 |
| depth_noise:2 | 28.9 | 13.1 | 22.0 | 29.1 | 29.9 | 36.6 | 0.78 |
| depth_noise:3 | 17.5 | 3.9 | 8.8 | 15.3 | 14.9 | 19.0 | 0.71 |
| dropout:1 | 54.1 | 27.6 | 52.8 | 53.9 | 54.5 | 62.1 | 0.88 |
| dropout:2 | 53.4 | 24.4 | 51.3 | 53.0 | 54.2 | 62.9 | 0.85 |
| dropout:3 | 38.1 | 14.4 | 33.8 | 38.1 | 37.8 | 50.4 | 0.74 |
| yaw:1 | 56.0 | 31.9 | 56.0 | 55.6 | 57.3 | 67.9 | 0.88 |
| yaw:2 | 55.8 | 31.2 | 55.0 | 56.7 | 57.6 | 66.2 | 0.88 |
| yaw:3 | 55.4 | 31.2 | 54.3 | 56.2 | 56.4 | 65.5 | 0.88 |
| colour_shift:1 | 53.0 | 30.8 | 52.8 | 53.2 | 54.7 | 63.1 | 0.88 |
| colour_shift:2 | 52.8 | 31.7 | 51.9 | 53.0 | 53.9 | 63.1 | 0.87 |
| colour_shift:3 | 52.4 | 30.0 | 52.2 | 53.4 | 54.9 | 63.6 | 0.88 |
| occlusion:1 | 48.3 | 26.3 | 45.5 | 48.9 | 48.7 | 58.6 | 0.87 |
| occlusion:2 | 36.4 | 20.9 | 36.0 | 37.1 | 38.2 | 48.3 | 0.85 |
| occlusion:3 | 28.9 | 18.3 | 27.6 | 28.7 | 30.5 | 41.8 | 0.83 |
| clutter:0 | 59.9 | 30.2 | 60.1 | 61.2 | 61.0 | 69.6 | 0.88 |
| conflict:0 | 50.4 | 6.7 | 41.2 | 50.6 | 48.6 | 56.9 | 0.86 |
| **mean SEEN (no camera-off)** | 46.9 | 23.8 | 44.1 | 47.0 | 47.6 | 56.1 | |
| **mean UNSEEN** | 47.8 | 24.4 | 45.9 | 48.3 | 48.8 | 58.1 | |

Fixed weight on OpenShape chosen on train: 0.90. Gate − OpenShape only (object bootstrap): clean +1.5 [+0.3, +2.8], seen +0.6 [+0.1, +1.2], unseen +1.0 [+0.4, +1.7].

### DTTD real, B/32: gate trained on ScanObjectNN, transferred as is (fixed weight 0.80)

| condition | OpenShape only | colour only | equal weights (0.5) | fixed weight (train NLL) | gate | oracle per-object weight (uses labels) | w(OpenShape), gate |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean:0 | 23.1 | 30.1 | 31.1 | 25.3 | 31.9 | 43.3 | 0.50 |
| colour_missing:0 | 6.6 | 0.0 | 6.6 | 6.6 | 6.6 | 6.6 | 1.00 |
| low_light:1 | 13.5 | 20.1 | 19.6 | 15.5 | 20.0 | 32.0 | 0.65 |
| low_light:2 | 4.8 | 8.8 | 7.3 | 6.0 | 5.8 | 16.1 | 0.90 |
| low_light:3 | 3.2 | 7.1 | 4.5 | 3.6 | 3.3 | 11.3 | 0.94 |
| depth_noise:1 | 21.6 | 26.4 | 29.0 | 25.1 | 29.8 | 40.6 | 0.47 |
| depth_noise:2 | 19.4 | 25.9 | 26.9 | 22.4 | 27.4 | 39.8 | 0.42 |
| depth_noise:3 | 17.0 | 25.7 | 21.9 | 19.4 | 24.5 | 35.6 | 0.38 |
| dropout:1 | 22.5 | 28.5 | 30.5 | 25.4 | 30.3 | 42.6 | 0.50 |
| dropout:2 | 22.3 | 27.0 | 28.8 | 24.7 | 28.9 | 40.8 | 0.49 |
| dropout:3 | 21.2 | 23.7 | 25.1 | 22.9 | 26.0 | 36.1 | 0.48 |
| yaw:1 | 22.8 | 29.4 | 30.4 | 25.9 | 32.0 | 43.1 | 0.48 |
| yaw:2 | 21.6 | 28.1 | 30.0 | 24.9 | 30.9 | 41.5 | 0.48 |
| yaw:3 | 21.4 | 28.3 | 30.2 | 24.8 | 29.8 | 41.8 | 0.48 |
| colour_shift:1 | 20.9 | 29.7 | 29.6 | 25.0 | 30.6 | 43.5 | 0.50 |
| colour_shift:2 | 17.4 | 25.9 | 25.5 | 20.4 | 25.8 | 38.0 | 0.50 |
| colour_shift:3 | 15.7 | 21.0 | 21.5 | 17.5 | 20.6 | 33.3 | 0.51 |
| occlusion:1 | 21.3 | 27.9 | 29.4 | 24.0 | 29.0 | 40.9 | 0.49 |
| occlusion:2 | 21.9 | 24.9 | 27.9 | 24.5 | 27.1 | 37.9 | 0.49 |
| occlusion:3 | 20.6 | 23.5 | 26.4 | 23.6 | 25.5 | 37.1 | 0.46 |
| conflict:0 | 5.9 | 4.6 | 5.6 | 5.6 | 5.0 | 10.8 | 0.47 |
| **mean SEEN (no camera-off)** | 18.0 | 23.8 | 24.3 | 20.4 | 24.7 | 35.7 | |
| **mean UNSEEN** | 17.7 | 22.5 | 23.7 | 20.1 | 23.4 | 34.5 | |

Scene bootstrap: gate − colour only: clean +1.7 [-1.0, +4.8], seen +0.9 [-1.3, +3.3], unseen +0.9 [-0.8, +2.7]; gate − OpenShape only: clean +8.8 [+6.0, +11.6], seen +6.6 [+4.6, +8.8], unseen +5.7 [+3.8, +7.6].

### DTTD real, B/32: gate trained on DTTD (scene-disjoint 5-fold; fixed weights per fold 0.10, 0.10, 0.10, 0.10, 0.10)

| condition | OpenShape only | colour only | equal weights (0.5) | fixed weight (train NLL) | gate | oracle per-object weight (uses labels) | w(OpenShape), gate |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean:0 | 23.1 | 30.1 | 31.1 | 29.9 | 32.4 | 43.3 | 0.22 |
| colour_missing:0 | 6.6 | 0.0 | 6.6 | 6.6 | 6.6 | 6.6 | 1.00 |
| low_light:1 | 13.5 | 20.1 | 19.6 | 21.0 | 23.0 | 32.0 | 0.21 |
| low_light:2 | 4.8 | 8.8 | 7.3 | 9.0 | 10.2 | 16.1 | 0.10 |
| low_light:3 | 3.2 | 7.1 | 4.5 | 7.1 | 7.4 | 11.3 | 0.06 |
| depth_noise:1 | 21.6 | 26.4 | 29.0 | 26.3 | 30.6 | 40.6 | 0.25 |
| depth_noise:2 | 19.4 | 25.9 | 26.9 | 25.0 | 29.5 | 39.8 | 0.25 |
| depth_noise:3 | 17.0 | 25.7 | 21.9 | 24.0 | 26.3 | 35.6 | 0.21 |
| dropout:1 | 22.5 | 28.5 | 30.5 | 28.9 | 31.5 | 42.6 | 0.24 |
| dropout:2 | 22.3 | 27.0 | 28.8 | 26.6 | 30.2 | 40.8 | 0.25 |
| dropout:3 | 21.2 | 23.7 | 25.1 | 22.8 | 26.0 | 36.1 | 0.26 |
| yaw:1 | 22.8 | 29.4 | 30.4 | 30.0 | 32.5 | 43.1 | 0.23 |
| yaw:2 | 21.6 | 28.1 | 30.0 | 28.3 | 31.8 | 41.5 | 0.23 |
| yaw:3 | 21.4 | 28.3 | 30.2 | 28.4 | 31.3 | 41.8 | 0.23 |
| colour_shift:1 | 20.9 | 29.7 | 29.6 | 29.8 | 31.9 | 43.5 | 0.23 |
| colour_shift:2 | 17.4 | 25.9 | 25.5 | 26.7 | 27.9 | 38.0 | 0.24 |
| colour_shift:3 | 15.7 | 21.0 | 21.5 | 21.5 | 22.6 | 33.3 | 0.25 |
| occlusion:1 | 21.3 | 27.9 | 29.4 | 28.4 | 30.1 | 40.9 | 0.23 |
| occlusion:2 | 21.9 | 24.9 | 27.9 | 25.4 | 27.5 | 37.9 | 0.24 |
| occlusion:3 | 20.6 | 23.5 | 26.4 | 23.7 | 26.0 | 37.1 | 0.24 |
| conflict:0 | 5.9 | 4.6 | 5.6 | 5.0 | 5.0 | 10.8 | 0.20 |
| **mean SEEN (no camera-off)** | 18.0 | 23.8 | 24.3 | 23.6 | 26.4 | 35.7 | |
| **mean UNSEEN** | 17.7 | 22.5 | 23.7 | 22.9 | 24.4 | 34.5 | |

Scene bootstrap: gate − colour only: clean +2.2 [+0.3, +4.3], seen +2.6 [+1.4, +3.9], unseen +1.9 [+0.9, +3.1]; gate − OpenShape only: clean +9.3 [+5.8, +12.8], seen +8.3 [+5.5, +11.2], unseen +6.8 [+4.2, +9.3].

