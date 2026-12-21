# Branch confidence vs accuracy: ScanObjectNN validation (gate built here) vs DTTD

AUROC = how well a branch's own confidence (max prob) separates its right from wrong answers (0.5 = no information).

| condition | data | acc depth | acc colour | maxp depth | maxp colour | AUROC depth | AUROC colour | colour more confident |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| clean:0 | ScanObjectNN val | 30.4 | 32.1 | 0.24 | 0.27 | 0.79 | 0.75 | 67% |
| clean:0 | DTTD | 8.6 | 31.1 | 0.31 | 0.34 | 0.58 | 0.72 | 45% |
| low_light:3 | ScanObjectNN val | 30.4 | 25.0 | 0.24 | 0.20 | 0.79 | 0.71 | 41% |
| low_light:3 | DTTD | 8.6 | 6.0 | 0.31 | 0.25 | 0.58 | 0.58 | 13% |
| depth_noise:3 | ScanObjectNN val | 12.1 | 3.9 | 0.22 | 0.23 | 0.58 | 0.43 | 51% |
| depth_noise:3 | DTTD | 6.1 | 22.9 | 0.30 | 0.32 | 0.55 | 0.70 | 45% |
| dropout:3 | ScanObjectNN val | 18.3 | 14.4 | 0.21 | 0.18 | 0.70 | 0.64 | 32% |
| dropout:3 | DTTD | 7.3 | 22.4 | 0.33 | 0.34 | 0.63 | 0.71 | 41% |
| colour_shift:3 | ScanObjectNN val | 30.4 | 30.0 | 0.24 | 0.26 | 0.79 | 0.78 | 65% |
| colour_shift:3 | DTTD | 8.6 | 22.8 | 0.31 | 0.32 | 0.58 | 0.71 | 42% |
| occlusion:3 | ScanObjectNN val | 14.7 | 18.3 | 0.18 | 0.20 | 0.69 | 0.72 | 62% |
| occlusion:3 | DTTD | 7.1 | 24.1 | 0.32 | 0.33 | 0.57 | 0.72 | 40% |
| conflict:0 | ScanObjectNN val | 30.4 | 6.7 | 0.24 | 0.25 | 0.79 | 0.41 | 59% |
| conflict:0 | DTTD | 8.6 | 4.2 | 0.31 | 0.35 | 0.58 | 0.41 | 51% |

## DTTD clean: gate inputs relative to the gate's training range (z-score)

| input | mean z | share |z|>3 |
|---|---:|---:|
| depth_maxp | +0.74 | 0% |
| depth_margin | +0.36 | 0% |
| depth_entropy | -1.08 | 0% |
| depth_energy | +1.21 | 3% |
| colour_maxp | +1.00 | 11% |
| colour_margin | +0.75 | 9% |
| colour_entropy | -1.41 | 15% |
| colour_energy | +0.18 | 2% |
| depth_view_agree | +0.63 | 0% |
| depth_view_entropy | -1.07 | 1% |
| depth_view_cos | -0.55 | 2% |
| colour_view_agree | +0.56 | 0% |
| colour_view_entropy | -1.81 | 18% |
| colour_view_cos | -0.67 | 4% |
| cross_agree | +0.19 | 0% |
| cross_js | +2.54 | 38% |
| cross_pc_at_depth_pred | +0.25 | 1% |
| cross_pd_at_colour_pred | +0.17 | 0% |
| colour_brightness | +0.36 | 0% |
| colour_spread | -0.04 | 0% |
| colour_saturation | +0.52 | 0% |
