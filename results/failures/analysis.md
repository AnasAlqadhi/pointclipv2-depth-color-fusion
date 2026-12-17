# Post-freeze analysis of the test run (no choices changed). Gate seed 0.

## Per-class accuracy, clean test (%)

| class | n | depth | colour | gate |
|---|---|---|---|---|
| bag | 18 | 11 | 83 | 72 |
| bin | 40 | 0 | 15 | 10 |
| box | 33 | 42 | 45 | 52 |
| cabinet | 75 | 0 | 0 | 0 |
| chair | 78 | 96 | 97 | 97 |
| desk | 30 | 3 | 10 | 10 |
| display | 42 | 0 | 2 | 0 |
| door | 42 | 88 | 2 | 83 |
| shelf | 49 | 0 | 8 | 4 |
| table | 54 | 17 | 41 | 41 |
| bed | 22 | 0 | 36 | 36 |
| pillow | 21 | 0 | 71 | 57 |
| sink | 24 | 0 | 0 | 0 |
| sofa | 42 | 0 | 62 | 60 |
| toilet | 17 | 53 | 29 | 41 |

## Top confusions, gate, clean

- cabinet → box: 39
- display → box: 28
- table → chair: 18
- shelf → door: 15
- desk → chair: 14
- bin → bag: 14
- cabinet → door: 13
- sink → box: 12

## Clean outcomes (objects)

- both_branches_right: 101
- only_depth_right: 46
- only_colour_right: 96
- neither_right: 344
- gate_right_when_only_depth_right: 39
- gate_right_when_only_colour_right: 84
- gate_right_when_neither: 0

## Conflict

- mean_depth_weight_clean: 0.502
- mean_depth_weight_conflict: 0.563
- share_weight_below_0.5_conflict: 0.426
- gate_accuracy: 0.215
- depth_only_accuracy: 0.250
- gate_predicts_the_colour_objects_class: 0.232
- cross_agreement_clean: 0.402
- cross_agreement_conflict: 0.119

## Mean depth weight per condition

- clean: 0.50
- no camera: 1.00
- low light 1: 0.58
- low light 2: 0.75
- low light 3: 0.80
- depth noise 1: 0.53
- depth noise 2: 0.55
- depth noise 3: 0.60
- sparse scan 1: 0.54
- sparse scan 2: 0.58
- sparse scan 3: 0.58
- rotation 1: 0.50
- rotation 2: 0.49
- rotation 3: 0.49
- colour shift* 1: 0.51
- colour shift* 2: 0.54
- colour shift* 3: 0.53
- occlusion* 1: 0.48
- occlusion* 2: 0.50
- occlusion* 3: 0.51
- background clutter*: 0.61
- conflicting colour*: 0.56
