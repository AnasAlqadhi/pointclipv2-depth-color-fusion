# Label-free check: can a broken branch be spotted from its own predictions?

Spread = entropy of the predicted-class histogram / log K (1 = all classes used, 0 = one class). Broken = accuracy below 2 × chance.

## Clean condition

| data | branch | accuracy | × chance | mean maxp | spread | top-class share | view agreement |
|---|---|---:|---:|---:|---:|---:|---:|
| ScanObjectNN val | depth | 30.4 | 4.6 | 0.24 | 0.62 | 26% | 0.51 |
| ScanObjectNN val | colour | 32.1 | 4.8 | 0.27 | 0.62 | 34% | 0.51 |
| ScanObjectNN val | OpenShape b32 | 49.1 | 7.4 | 0.49 | 0.88 | 23% | nan |
| ScanObjectNN val | OpenShape g14 | 55.2 | 8.3 | 0.57 | 0.85 | 21% | nan |
| DTTD real | depth | 7.1 | 1.3 | 0.32 | 0.15 | 86% | 0.72 |
| DTTD real | colour | 30.1 | 5.4 | 0.33 | 0.66 | 41% | 0.64 |
| DTTD real | OpenShape b32 | 23.1 | 4.2 | 0.45 | 0.86 | 17% | nan |

## Which statistic follows accuracy? (Spearman over all data × branch × condition points)

| statistic | Spearman with accuracy / chance | points |
|---|---:|---:|
| maxp | +0.56 | 149 |
| spread | +0.66 | 149 |
| top_share | -0.54 | 149 |
| view_agree | -0.36 | 84 |

## Zero-label rule: flag a branch when spread < 0.51 (chosen on ScanObjectNN validation)

- ScanObjectNN validation: 3/4 broken branch-conditions flagged, 2/83 working ones flagged by mistake (balanced accuracy 0.86).
- DTTD real (rule unchanged): 23/28 broken flagged, 3/34 working flagged by mistake (balanced accuracy 0.87).

| DTTD real | clean | seen (no camera-off) | unseen |
|---|---:|---:|---:|
| zero-label rule (pre-set) | 30.1 | 21.0 | 22.5 |
| zero-label rule, post-hoc variant: both flagged -> larger spread | 30.1 | 23.6 | 22.5 |
| frozen gate | 19.1 | 14.3 | 12.7 |
| colour only | 30.1 | 23.8 | 22.5 |

## DTTD conditions: which branches the rule flags

| condition | depth spread | flagged | colour spread | flagged |
|---|---:|---|---:|---|
| clean:0 | 0.15 | yes | 0.66 | no |
| colour_missing:0 | 0.15 | yes | camera off | |
| low_light:1 | 0.15 | yes | 0.33 | yes |
| low_light:2 | 0.15 | yes | 0.14 | yes |
| low_light:3 | 0.15 | yes | 0.09 | yes |
| depth_noise:1 | 0.11 | yes | 0.60 | no |
| depth_noise:2 | 0.14 | yes | 0.56 | no |
| depth_noise:3 | 0.15 | yes | 0.51 | yes |
| dropout:1 | 0.15 | yes | 0.63 | no |
| dropout:2 | 0.14 | yes | 0.59 | no |
| dropout:3 | 0.15 | yes | 0.47 | yes |
| yaw:1 | 0.12 | yes | 0.64 | no |
| yaw:2 | 0.11 | yes | 0.61 | no |
| yaw:3 | 0.11 | yes | 0.60 | no |
| colour_shift:1 | 0.15 | yes | 0.64 | no |
| colour_shift:2 | 0.15 | yes | 0.62 | no |
| colour_shift:3 | 0.15 | yes | 0.59 | no |
| occlusion:1 | 0.18 | yes | 0.64 | no |
| occlusion:2 | 0.18 | yes | 0.59 | no |
| occlusion:3 | 0.19 | yes | 0.57 | no |
| conflict:0 | 0.15 | yes | 0.67 | no |
