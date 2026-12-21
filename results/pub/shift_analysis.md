# Branch confidence vs accuracy: ScanObjectNN validation (gate built here) vs DTTD

AUROC = how well a branch's own confidence (max prob) separates its right from wrong answers (0.5 = no information).

| condition | data | acc depth | acc colour | maxp depth | maxp colour | AUROC depth | AUROC colour | colour more confident |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| clean:0 | ScanObjectNN val | 30.4 | 32.1 | 0.24 | 0.27 | 0.79 | 0.75 | 67% |
| clean:0 | DTTD | 7.1 | 30.1 | 0.32 | 0.33 | 0.68 | 0.75 | 40% |
| low_light:3 | ScanObjectNN val | 30.4 | 25.0 | 0.24 | 0.20 | 0.79 | 0.71 | 41% |
| low_light:3 | DTTD | 7.1 | 7.1 | 0.32 | 0.27 | 0.68 | 0.62 | 12% |
| depth_noise:3 | ScanObjectNN val | 12.1 | 3.9 | 0.22 | 0.23 | 0.58 | 0.43 | 51% |
| depth_noise:3 | DTTD | 6.3 | 25.7 | 0.30 | 0.33 | 0.66 | 0.73 | 48% |
| dropout:3 | ScanObjectNN val | 18.3 | 14.4 | 0.21 | 0.18 | 0.70 | 0.64 | 32% |
| dropout:3 | DTTD | 6.9 | 23.7 | 0.32 | 0.33 | 0.73 | 0.75 | 43% |
| colour_shift:3 | ScanObjectNN val | 30.4 | 30.0 | 0.24 | 0.26 | 0.79 | 0.78 | 65% |
| colour_shift:3 | DTTD | 7.1 | 21.0 | 0.32 | 0.32 | 0.68 | 0.71 | 39% |
| occlusion:3 | ScanObjectNN val | 14.7 | 18.3 | 0.18 | 0.20 | 0.69 | 0.72 | 62% |
| occlusion:3 | DTTD | 6.5 | 23.5 | 0.33 | 0.33 | 0.57 | 0.74 | 37% |
| conflict:0 | ScanObjectNN val | 30.4 | 6.7 | 0.24 | 0.25 | 0.79 | 0.41 | 59% |
| conflict:0 | DTTD | 7.1 | 4.6 | 0.32 | 0.34 | 0.68 | 0.43 | 44% |

## DTTD clean: gate inputs relative to the gate's training range (z-score)

| input | mean z | share |z|>3 |
|---|---:|---:|
| depth_maxp | +0.83 | 0% |
| depth_margin | +0.57 | 0% |
| depth_entropy | -1.06 | 0% |
| depth_energy | +1.18 | 2% |
| colour_maxp | +0.91 | 11% |
| colour_margin | +0.69 | 10% |
| colour_entropy | -1.24 | 13% |
| colour_energy | +0.48 | 1% |
| depth_view_agree | +0.88 | 0% |
| depth_view_entropy | -0.90 | 0% |
| depth_view_cos | -0.80 | 3% |
| colour_view_agree | +0.59 | 0% |
| colour_view_entropy | -1.52 | 13% |
| colour_view_cos | -0.78 | 6% |
| cross_agree | +0.38 | 0% |
| cross_js | +2.11 | 30% |
| cross_pc_at_depth_pred | +0.37 | 0% |
| cross_pd_at_colour_pred | +0.35 | 0% |
| colour_brightness | +0.57 | 0% |
| colour_spread | +0.24 | 0% |
| colour_saturation | +0.56 | 0% |
