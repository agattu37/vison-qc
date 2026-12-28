# VisionQC — Evaluation Results

**Run:** `synthetic`

**Dataset:** `data/synthetic`

**Device:** `cpu`

**Random seed:** `42`

Thresholds were calibrated using validation data.
Final metrics were measured on a custom held-out test split.

## Dataset splits

| Split | Images |
|---|---:|
| anomaly_fit | 176 |
| sup_train | 240 |
| sup_val | 62 |
| test | 78 |

## Image-level detection

| Model | AUROC | AUPR | Recall | Precision | F1 | FN | FP |
|---|---|---|---|---|---|---|---|
| classifier | 0.9903 | 0.9951 | 0.9792 | 0.9592 | 0.9691 | 1 | 2 |
| padim | 0.9986 | 0.9992 | 1.0000 | 0.9231 | 0.9600 | 0 | 4 |
| fusion (OR) | N/A | N/A | 1.0000 | 0.8889 | 0.9412 | 0 | 6 |

Fusion uses hard decisions. Ranking metrics are omitted.

## Defect localisation

| Model | Pixel AUROC | Peak-hit rate | Mean IoU (top 1%) |
|---|---|---|---|
| padim | 0.9942 | 0.6875 | 0.2531 |

## Defect classification

- Macro recall: 0.8833
- Macro F1: 0.9037
- Accuracy: 0.9103

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| good | 0.8108 | 1.0000 | 0.8955 | 30 |
| contamination | 1.0000 | 1.0000 | 1.0000 | 12 |
| crack | 1.0000 | 0.9167 | 0.9565 | 12 |
| dent | 1.0000 | 1.0000 | 1.0000 | 12 |
| scratch | 1.0000 | 0.5000 | 0.6667 | 12 |

## Thresholds

- classifier: `0.487547`
- anomaly: `23.8011`
- anomaly_p95_good: `30.223`
- anomaly (min cost): Minimises 10*FN + 1*FP on the validation split. At this point: recall=0.917, precision=0.611, FN=1, FP=7, total cost=17.
- anomaly (recall>=0.9): Highest threshold achieving recall >= 0.90 on validation, which maximises precision subject to that constraint. Achieved recall=0.917, precision=0.611.
- classifier (min cost): Minimises 10*FN + 1*FP on the validation split. At this point: recall=1.000, precision=0.857, FN=0, FP=2, total cost=2.

## Single-image inference latency

- Mean: 85.22 ms
- Median: 83.78 ms
- P95: 88.79 ms
- Images measured: 25
- Device: cpu

## Anomaly detector error analysis

- False negative panels: 0
- False positive panels: 4
