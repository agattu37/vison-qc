# VisionQC — Evaluation Results

**Run:** `mvtec_bottle`

**Dataset:** `data/mvtec/bottle`

**Device:** `cuda`

**Random seed:** `42`

Thresholds were calibrated using validation data.
Final metrics were measured on a custom held-out test split.

## Dataset splits

| Split | Images |
|---|---:|
| anomaly_fit | 166 |
| sup_train | 201 |
| sup_val | 50 |
| test | 41 |

## Image-level detection

| Model | AUROC | AUPR | Recall | Precision | F1 | FN | FP |
|---|---|---|---|---|---|---|---|
| classifier | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| padim | 0.9935 | 0.9980 | 0.9355 | 1.0000 | 0.9667 | 2 | 0 |
| fusion (OR) | N/A | N/A | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |

Fusion uses hard decisions. Ranking metrics are omitted.

## Defect localisation

| Model | Pixel AUROC | Peak-hit rate | Mean IoU (top 1%) |
|---|---|---|---|
| padim | 0.9770 | 0.8710 | 0.1742 |

## Defect classification

- Macro recall: 0.8523
- Macro F1: 0.8556
- Accuracy: 0.8537

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| good | 1.0000 | 1.0000 | 1.0000 | 10 |
| broken_large | 0.7000 | 0.7000 | 0.7000 | 10 |
| broken_small | 0.7692 | 0.9091 | 0.8333 | 11 |
| contamination | 1.0000 | 0.8000 | 0.8889 | 10 |

## Thresholds

- classifier: `0.545825`
- anomaly: `104.537`
- anomaly_p95_good: `63.2855`
- anomaly (min cost): Minimises 10*FN + 1*FP on the validation split. At this point: recall=1.000, precision=1.000, FN=0, FP=0, total cost=0.
- anomaly (recall>=0.9): Highest threshold achieving recall >= 0.90 on validation, which maximises precision subject to that constraint. Achieved recall=1.000, precision=1.000.
- classifier (min cost): Minimises 10*FN + 1*FP on the validation split. At this point: recall=1.000, precision=1.000, FN=0, FP=0, total cost=0.

## Single-image inference latency

- Mean: 29.88 ms
- Median: 29.11 ms
- P95: 33.97 ms
- Images measured: 25
- Device: cuda

## Anomaly detector error analysis

- False negative panels: 2
- False positive panels: 0

- `0007.png` — broken_small, score 93.8544
- `0008.png` — broken_small, score 94.7576