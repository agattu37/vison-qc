# VisionQC Evaluation Results

This directory contains evaluation results generated through GitHub Actions.

## Experiment configuration

- Dataset: Synthetic manufacturing defects
- Random seed: 42
- Device: CPU
- Test images: 78
- Validation images: 62

## Results

| Model | AUROC | Recall | Precision | F1 |
|---|---:|---:|---:|---:|
| ResNet18 | 99.03% | 97.92% | 95.92% | 96.91% |
| PaDiM | 99.86% | 100% | 92.31% | 96.00% |
| Fusion | N/A | 100% | 88.89% | 94.12% |

## Files

- [Evaluation report](results.md)
- [Raw evaluation metrics](results.json)
- [Calibrated thresholds](thresholds.json)
- [Individual predictions](predictions.csv)

## Reproducing the experiment

Run the VisionQC Model Evaluation workflow through GitHub Actions
or execute `make all` from the visionqc directory.

These results represent synthetic dataset performance.
