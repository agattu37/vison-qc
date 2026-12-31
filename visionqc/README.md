# VisionQC — Automated Visual Quality Inspection

VisionQC is a computer vision system for detecting manufacturing defects using supervised classification and anomaly detection. It combines a ResNet18 classifier with a PaDiM anomaly detector to identify known defects and flag deviations from normal parts.

The project includes model training, threshold calibration, defect localisation, automated testing, and a FastAPI inference service.

## Overview

Manufacturing defects are often difficult to classify because labelled examples are limited. A classifier trained on known defects may struggle when presented with unfamiliar patterns.

VisionQC addresses this through two inspection paths:

- **Supervised classification:** ResNet18 identifies known defect categories.
- **Anomaly detection:** PaDiM learns the distribution of normal image features and identifies unusual regions.

A convolutional autoencoder is also included as a reconstruction-based baseline.

The inspection system supports four defect categories in the synthetic dataset:

- Scratches
- Dents
- Cracks
- Contamination

## Architecture

```mermaid
flowchart TD
    A[Input Image] --> B[Image Preprocessing]
    B --> C[ResNet18 Classifier]
    B --> D[PaDiM Anomaly Detector]
    C --> E[Class Probabilities and Grad-CAM]
    D --> F[Anomaly Score and Heatmap]
    E --> G[Decision Layer]
    F --> G
    G --> H[PASS]
    G --> I[FAIL]
    G --> J[REVIEW]
```

The decision layer combines predictions using thresholds calibrated on validation data. Inspection results include model scores, classification information and decision reasoning.

## MVTec AD Bottle results

[Colab notebook and training logs](VisionQC_MVTec_Bottle.ipynb)

[Evaluation report](evaluation/mvtec_bottle/results.md) · [Predictions](evaluation/mvtec_bottle/predictions.csv) · [Split manifest](evaluation/mvtec_bottle/splits.json) · [Plots](evaluation/mvtec_bottle/plots)

On 41 held-out bottle images, PaDiM detected 29 of 31 defects and flagged none of the 10 good bottles. Both misses were small breaks. The ResNet18 classifier separated all defective bottles from good ones on this split.

| Image-level detection | AUROC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| PaDiM | 99.35% | 100% | 93.55% | 96.67% |
| ResNet18 | 100% | 100% | 100% | 100% |

This is a **custom Bottle holdout**. The supervised classifier used some labeled examples from the original test set. The pipeline reserved 41 images for testing and calibrated thresholds on validation data only. These scores are specific to this split and cannot be compared directly with standard MVTec AD leaderboard results.

![ROC curves on the Bottle holdout](evaluation/mvtec_bottle/plots/roc.png)

Images supplied by [MVTec Software GmbH](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The repository includes evaluation records and charts only for this run.

## Synthetic evaluation results

The following results were generated through the GitHub Actions model evaluation workflow using the synthetic inspection dataset.

### Experimental setup

| Parameter | Value |
|---|---|
| Dataset | Synthetic manufacturing defects |
| Random seed | 42 |
| Anomaly fitting images | 176 |
| Classifier training images | 240 |
| Validation images | 62 |
| Held-out test images | 78 |
| Normal test images | 30 |
| Defective test images | 48 |
| Device | CPU |

The anomaly detector and classifier share normal training examples. Validation and test images are excluded from model fitting.

### Image-level defect detection

| Model | AUROC | AUPR | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| ResNet18 | 99.03% | 99.51% | 97.92% | 95.92% | 96.91% |
| PaDiM | **99.86%** | **99.92%** | **100%** | 92.31% | 96.00% |
| Fusion (OR) | N/A | N/A | **100%** | 88.89% | 94.12% |

Fusion produces a binary inspection decision, so continuous ranking metrics are omitted.

### Detection errors

| Model | True positives | True negatives | False positives | False negatives |
|---|---:|---:|---:|---:|
| ResNet18 | 47 | 28 | 2 | 1 |
| PaDiM | 48 | 26 | 4 | 0 |
| Fusion (OR) | 48 | 24 | 6 | 0 |

PaDiM detected all 48 defective images during this evaluation while incorrectly flagging four normal images. The classifier produced fewer false positives but missed one defect.

Combining both models maintained full recall while increasing the number of false positives.

### Defect localisation

| Metric | PaDiM |
|---|---:|
| Pixel-level AUROC | 99.42% |
| Peak-hit rate | 68.75% |
| Mean IoU (top 1%) | 25.31% |

The localisation results show that detecting an anomalous image is easier than identifying the exact boundaries of the defect.

### Defect classification

| Class | Precision | Recall | F1 | Samples |
|---|---:|---:|---:|---:|
| Good | 81.08% | 100% | 89.55% | 30 |
| Contamination | 100% | 100% | 100% | 12 |
| Crack | 100% | 91.67% | 95.65% | 12 |
| Dent | 100% | 100% | 100% | 12 |
| Scratch | 100% | 50% | 66.67% | 12 |

- **Multiclass accuracy:** 91.03%
- **Macro F1:** 90.37%
- **Macro recall:** 88.33%

Scratch classification was the weakest performing category. Six of the twelve scratch images were classified as normal by the multiclass prediction.

### Inference latency

Single-image inference was measured on CPU using 25 test images after a warm-up pass.

| Metric | Latency |
|---|---:|
| Mean | 85.22 ms |
| Median | 83.78 ms |
| P95 | 88.79 ms |

Measurements exclude image loading and network overhead.

The results in this section use the synthetic dataset.

## Implementation

### ResNet18 classifier

The supervised classifier uses a ResNet18 backbone with a classification head for normal and defective images.

Training supports:

- Backbone freezing and unfreezing
- Separate learning rates for the backbone and classification head
- Class weighting
- Image augmentation
- Validation-based model selection

Grad-CAM generates visual explanations for individual class predictions.

### PaDiM anomaly detection

PaDiM is implemented directly in PyTorch.

The implementation extracts intermediate CNN features and estimates a multivariate Gaussian distribution at each spatial location using normal training images.

During inference, the Mahalanobis distance between extracted features and their fitted distributions produces an anomaly map.

The implementation includes:

- Multi-layer feature extraction
- Streaming covariance estimation
- Covariance regularisation
- Cholesky decomposition
- Triangular solves for distance computation
- Gaussian smoothing of anomaly maps

### Autoencoder

A convolutional autoencoder learns to reconstruct normal images. Reconstruction errors provide an alternative anomaly detection method.

The autoencoder is included in the training pipeline. The reported evaluation uses PaDiM as the active anomaly detection backend.

### Threshold calibration

Classification and anomaly detection thresholds are selected independently using validation data.

The default cost function assigns a higher penalty to missed defects:

```text
Cost = 10 × False Negatives + 1 × False Positives
```

The cost ratio is configurable.

| Threshold | Selected value |
|---|---:|
| Classifier | 0.487547 |
| PaDiM | 23.8011 |
| Normal anomaly score P95 | 30.2230 |

Thresholds remain fixed during final test evaluation.

## Dataset preparation

VisionQC supports an MVTec-style directory structure.

```text
dataset/
├── train/
│   └── good/
├── test/
│   ├── good/
│   ├── scratch/
│   ├── dent/
│   ├── crack/
│   └── contamination/
└── ground_truth/
    ├── scratch/
    ├── dent/
    ├── crack/
    └── contamination/
```

The synthetic dataset generator creates manufacturing-style images with corresponding defect masks.

Dataset splitting uses a fixed random seed and class-stratified sampling.

The split verification checks for:

- Overlapping training and test image paths
- Overlapping training and validation image paths
- Defective images entering anomaly training
- Duplicate image paths within individual splits

## Getting started

### Installation

```bash
git clone https://github.com/agattu37/vison-qc.git
cd vison-qc/visionqc

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Run the complete pipeline

```bash
make all
```

This generates the synthetic dataset, creates the dataset splits, trains the models and evaluates their performance.

The evaluation report is saved to:

```text
artifacts/synthetic/results.md
```

### Run individual stages

```bash
make data
make splits
make padim
make autoencoder
make classifier
make evaluate
```

### Evaluate with MVTec AD

After downloading the MVTec AD bottle dataset, prepare the dataset directory.

```bash
python scripts/prepare_dataset.py mvtec \
    --src ~/Downloads/mvtec_anomaly_detection/bottle \
    --dst data/mvtec/bottle
```

Run the pipeline using the MVTec configuration.

```bash
make all CONFIG=configs/mvtec_bottle.yaml
```

The supervised pipeline uses a custom stratified holdout because labelled defects are required for classifier training.

Results obtained using this split should be distinguished from the standard MVTec AD benchmark protocol.

## REST API

The inference service is implemented using FastAPI.

After training the models, start the server.

```bash
make serve
```

Interactive API documentation is available at:

```text
http://localhost:8000/docs
```

### Inspect an image

```bash
curl -X POST http://localhost:8000/inspect \
    -F "file=@data/synthetic/test/scratch/000.png"
```

The inspection response can include:

- Inspection verdict
- Predicted defect class
- Classifier probability
- Anomaly score
- Decision reasoning
- Inference latency
- Visual heatmap

### Inspection decisions

| Verdict | Description |
|---|---|
| PASS | No configured defect threshold is exceeded |
| FAIL_CLASSIFIED | A known defect is identified |
| FAIL_ANOMALY | An anomalous pattern is detected |
| REVIEW | Additional inspection is required |

## Docker

Build the inference image.

```bash
make docker
```

Run the container.

```bash
make docker-run
```

The inference service requires access to the trained model artifacts.

## Testing

The project contains 65 automated tests covering data processing, model behaviour, evaluation metrics and inspection decisions.

Run the complete test suite:

```bash
make test
```

Run the fast tests:

```bash
make test-fast
```

Test coverage includes:

- Dataset generation and mask validation
- Training, validation and test separation
- Reproducible dataset splitting
- Backbone freezing and gradient propagation
- Autoencoder reconstruction
- PaDiM fitting and checkpoint restoration
- Grad-CAM class sensitivity
- Cost-based threshold selection
- Inspection decision handling
- Configuration validation

## GitHub Actions

Two workflows are included.

### Continuous integration

[VisionQC CI](https://github.com/agattu37/vison-qc/actions/workflows/ci.yml)

Runs automatically on pushes and pull requests targeting the main branch.

The workflow installs dependencies, checks Python syntax and executes the fast test suite.

The current suite contains 62 fast tests and 3 additional slow tests.

### Model evaluation

[VisionQC Model Evaluation](https://github.com/agattu37/vison-qc/actions/workflows/evaluate.yml)

This workflow can be triggered manually through GitHub Actions.

It runs dataset generation, model training, threshold calibration and evaluation.

The workflow exports the following artifacts:

| File | Description |
|---|---|
| `results.json` | Machine-readable evaluation metrics |
| `results.md` | Evaluation report |
| `thresholds.json` | Calibrated decision thresholds |
| `predictions.csv` | Individual test predictions |
| `splits.json` | Dataset split manifest |
| `plots/` | ROC curves, confusion matrices and score distributions |
| `failures/` | Visual examples of incorrect anomaly predictions |

## Project structure

```text
visionqc/
├── configs/
│   ├── synthetic.yaml
│   └── mvtec_bottle.yaml
├── scripts/
├── src/
│   └── visionqc/
│       ├── api/
│       │   └── main.py
│       ├── data/
│       │   ├── datasets.py
│       │   ├── splits.py
│       │   └── synthetic.py
│       ├── explain/
│       │   ├── gradcam.py
│       │   └── overlay.py
│       ├── models/
│       │   ├── autoencoder.py
│       │   ├── classifier.py
│       │   └── padim.py
│       ├── config.py
│       ├── decision.py
│       ├── evaluate.py
│       ├── fit_padim.py
│       ├── inference.py
│       ├── metrics.py
│       ├── train_autoencoder.py
│       ├── train_classifier.py
│       └── utils.py
├── tests/
│   ├── test_splits.py
│   └── test_visionqc.py
├── Dockerfile
├── Makefile
├── requirements.txt
└── README.md
```

## Limitations

- The Bottle test split contains 41 images, including only 10 good examples. The synthetic test split contains 78 images.
- Scratch classification requires further improvement.
- PaDiM depends on consistent spatial alignment between images.
- The current cost ratio is an experimental assumption.
- Generalisation to previously unseen defect categories has not been independently measured.
- Real-world production performance has not been validated.

## Future improvements

- Evaluate additional MVTec AD categories and report results per category.
- Compare PaDiM against PatchCore and the autoencoder baseline.
- Improve scratch detection using additional training examples.
- Add confidence intervals for evaluation metrics.
- Investigate model quantisation for edge deployment.
- Introduce monitoring for changes in incoming image distributions.

## Technology stack

- Python
- PyTorch
- Torchvision
- NumPy
- Scikit-learn
- Matplotlib
- FastAPI
- Pydantic
- Docker
- Pytest
- GitHub Actions

## References

- Defard et al., *PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization*, ICPR 2021.
- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.
- Bergmann et al., *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019.

## License

MIT

