# LabelGuard AI - Ablation Summary

- **Images evaluated**: 2
- **Ground-truth status**: COMPLIANT=2, NON_COMPLIANT=0

## All 9 Classes

| Mode | TP | FP | FN | Precision | Recall | F1 | Mean s/img |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| yolo_only | 1 | 0 | 14 | 1.0000 | 0.0667 | 0.1250 | 6.085 |
| fallback_only | 0 | 0 | 15 | 0.0000 | 0.0000 | 0.0000 | 20.319 |
| hybrid | 1 | 0 | 14 | 1.0000 | 0.0667 | 0.1250 | 26.390 |

- **Detector-only class recall**: 0.5333 (TP=8, FN=7)

## 6 Required Classes

| Mode | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| yolo_only | 1 | 0 | 11 | 1.0000 | 0.0833 | 0.1538 |
| fallback_only | 0 | 0 | 12 | 0.0000 | 0.0000 | 0.0000 |
| hybrid | 1 | 0 | 11 | 1.0000 | 0.0833 | 0.1538 |

- **Detector-only class recall**: 0.5833 (TP=7, FN=5)

## Compliance Status Comparison (vs Ground Truth)

| Mode | COMPLIANT | NON_COMPLIANT | UNSURE | Exact Match vs GT |
| --- | ---: | ---: | ---: | ---: |
| yolo_only | 0 | 2 | 0 | 0/2 (0.0%) |
| fallback_only | 0 | 2 | 0 | 0/2 (0.0%) |
| hybrid | 0 | 2 | 0 | 0/2 (0.0%) |
