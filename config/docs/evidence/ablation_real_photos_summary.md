# LabelGuard AI - Ablation Summary

- **Images evaluated**: 23
- **Ground-truth status**: COMPLIANT=4, NON_COMPLIANT=19

## All 9 Classes

| Mode | TP | FP | FN | Precision | Recall | F1 | Mean s/img |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| yolo_only | 15 | 4 | 116 | 0.7895 | 0.1145 | 0.2000 | 24.714 |
| fallback_only | 42 | 3 | 89 | 0.9333 | 0.3206 | 0.4773 | 16.651 |
| hybrid | 52 | 8 | 79 | 0.8667 | 0.3969 | 0.5445 | 41.320 |

- **Detector-only class recall**: 0.2977 (TP=39, FN=92)

## 6 Required Classes

| Mode | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| yolo_only | 15 | 3 | 77 | 0.8333 | 0.1630 | 0.2727 |
| fallback_only | 36 | 1 | 56 | 0.9730 | 0.3913 | 0.5581 |
| hybrid | 46 | 5 | 46 | 0.9020 | 0.5000 | 0.6434 |

- **Detector-only class recall**: 0.3696 (TP=34, FN=58)

## Compliance Status Comparison (vs Ground Truth)

| Mode | COMPLIANT | NON_COMPLIANT | UNSURE | Exact Match vs GT |
| --- | ---: | ---: | ---: | ---: |
| yolo_only | 0 | 23 | 0 | 19/23 (82.6%) |
| fallback_only | 0 | 23 | 0 | 19/23 (82.6%) |
| hybrid | 0 | 23 | 0 | 19/23 (82.6%) |
