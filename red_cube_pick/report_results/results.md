# Results

## Picks

| condition | success | 95% Wilson | gripper check right | median time of a success |
|---|---|---|---|---|
| sim pick YOLO | 20/20 (100%) | 84% - 100% | 20/20 | 15.7 s |
| sim pick HSV | 8/20 (40%) | 22% - 61% | 18/20 | 15.7 s |

![picks](picks.png)

## Tracking: sim clips

| tracker | MOTA | IDF1 | IDs | Frag | FP | FN | Prec | Rec |
|---|---|---|---|---|---|---|---|---|
| colorlk_det_hsv | 42.6 | 39.4 | 29 | 29 | 730 | 935 | 73.4 | 68.3 |
| nearest_det_yolo | 95.4 | 73.3 | 12 | 15 | 17 | 107 | 99.4 | 96.4 |
| oracle_det_yolo | 95.8 | 97.9 | 0 | 15 | 17 | 107 | 99.4 | 96.4 |
| sort_det_yolo | 95.6 | 80.5 | 9 | 14 | 5 | 116 | 99.8 | 96.1 |

![sim clips](tracking_sim_clips.png)

