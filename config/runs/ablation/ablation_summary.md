# LabelGuard AI - Ablation Summary

- **Images evaluated**: 23
- **Ground-truth status**: COMPLIANT=10, NON_COMPLIANT=13

## All 9 Classes

| Mode | TP | FP | FN | Precision | Recall | F1 | Mean s/img |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| yolo_only | 4 | 2 | 134 | 0.6667 | 0.0290 | 0.0556 | 4.312 |
| fallback_only | 6 | 0 | 132 | 1.0000 | 0.0435 | 0.0833 | 19.304 |
| hybrid | 10 | 2 | 128 | 0.8333 | 0.0725 | 0.1333 | 23.614 |

## 6 Required Classes

| Mode | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| yolo_only | 4 | 2 | 102 | 0.6667 | 0.0377 | 0.0714 |
| fallback_only | 6 | 0 | 100 | 1.0000 | 0.0566 | 0.1071 |
| hybrid | 10 | 2 | 96 | 0.8333 | 0.0943 | 0.1695 |

## Compliance Status Comparison (vs Ground Truth)

| Mode | COMPLIANT | NON_COMPLIANT | UNSURE | Exact Match vs GT |
| --- | ---: | ---: | ---: | ---: |
| yolo_only | 0 | 23 | 0 | 13/23 (56.5%) |
| fallback_only | 0 | 23 | 0 | 13/23 (56.5%) |
| hybrid | 0 | 23 | 0 | 13/23 (56.5%) |
