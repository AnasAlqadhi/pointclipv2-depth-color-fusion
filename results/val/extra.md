## P3: paired differences on validation (percentage points, 95% paired bootstrap over objects x conditions)

| set | seed | gate - conf-only (QMF-like) | gate - fixed weight |
|---|---|---|---|
| seen | 0 | +0.9 [+0.4, +1.4] | +6.7 [+5.9, +7.5] |
| seen | 1 | +1.2 [+0.7, +1.8] | +6.8 [+6.0, +7.6] |
| seen | 2 | +0.9 [+0.4, +1.5] | +6.6 [+5.8, +7.4] |
| seen | 3 | +0.6 [+0.1, +1.2] | +6.7 [+6.0, +7.5] |
| seen | 4 | +0.7 [+0.2, +1.2] | +6.7 [+5.9, +7.5] |
| unseen | 0 | +1.3 [+0.6, +2.0] | +6.3 [+5.2, +7.4] |
| unseen | 1 | +1.1 [+0.4, +1.8] | +6.3 [+5.3, +7.4] |
| unseen | 2 | +1.2 [+0.5, +1.9] | +6.3 [+5.2, +7.4] |
| unseen | 3 | +0.8 [+0.1, +1.5] | +6.3 [+5.2, +7.4] |
| unseen | 4 | +0.8 [+0.2, +1.5] | +6.4 [+5.3, +7.4] |

## P2: held-out classes. Gate trained on bag, bin, box, cabinet, chair, desk, display, door; evaluated on 193 validation objects of shelf, table, bed, pillow, sink, sofa, toilet

| method | seen mean | unseen mean |
|---|---|---|
| gate trained on classes 0-7 only | 13.6 ± 0.2 | 13.7 ± 0.2 |
| gate trained on all classes | 17.6 ± 0.1 | 18.3 ± 0.1 |
| fixed weight | 10.7 ± 0.0 | 9.7 ± 0.0 |
| average | 13.4 ± 0.0 | 13.0 ± 0.0 |
| depth only | 9.3 ± 0.0 | 7.3 ± 0.0 |
