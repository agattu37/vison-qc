# VisionQC · PaDiM scoring in C++ and CUDA

[Run in Colab](https://colab.research.google.com/github/agattu37/vison-qc/blob/3add30804e3627a3b3f5210bf3a771a2ec7a3ab7/visionqc/cuda/VisionQC_CppCUDA.ipynb) · [Saved notebook output](VisionQC_CppCUDA.ipynb) · [Raw timings](results.csv)

How much faster can VisionQC produce an anomaly map if only the distance calculation changes? I tested two CUDA kernels on the same 1,024 patches and 100 features per patch that VisionQC uses.

## Results on a Tesla T4

At batch size 8 the CUDA extension scored **18,119 images/s** compared with **8,375 images/s** for the original PyTorch solve. Median time for the full map went from **9.68 ms to 9.47 ms** per batch. Feature extraction alone took 8.84 ms, which explains why most of the speedup stayed in the scoring step.

| Batch | PyTorch solve | PyTorch cached | CUDA via pybind11 |
| ---: | ---: | ---: | ---: |
| 1 | 1,569 | 2,714 | 3,093 |
| 8 | 8,375 | 12,210 | 18,119 |
| 32 | 15,159 | 34,809 | 24,115 |
| 128 | 19,609 | 41,543 | 26,371 |

Throughput in images per second with inputs on the GPU. Cached PyTorch was fastest at batches 32 and 128. Transfers matter too. At batch 8, uploading the embeddings took 0.72 ms at the median, longer than the 0.44 ms CUDA call.

![Throughput by method and batch](throughput.svg)

## How it works

- [padim.hpp](padim.hpp) uses OpenMP to split patch locations across CPU threads. Each patch has its own mean and Cholesky factor L.
- [score.cu](score.cu) assigns a warp to each image and patch pair. The first kernel solves L y = x − mean one row at a time. The second reuses a transposed inverse of L so lanes can compute different rows in parallel. Both return the length of y.
- [bridge.cpp](bridge.cpp) exposes the cached kernel through pybind11. [integration.py](integration.py) keeps VisionQC's original embedding, interpolation and smoothing steps.

The cached weights cost about 39 MiB. Timings exclude their preparation. The standalone kernels reuse output memory. The Python extension allocates its output on each call.

## Reproduce

For Colab, select a GPU runtime and run all cells. Download VisionQC_results.zip from the Files panel.

For a local CPU check, install GCC with OpenMP and Make, then run from this folder.

```bash
make cpu
OMP_NUM_THREADS=2 ./cpu --test
```

For the complete run, use a fresh working copy on Linux with an NVIDIA GPU, nvcc, Python development headers, NumPy, CUDA-enabled PyTorch, torchvision, curl and zip. The setup script installs pybind11 and downloads the two VisionQC modules from a pinned commit. The run replaces the local CSV and SVG and creates about 130 MiB of binary fixtures.

```bash
bash setup.sh
bash run.sh
```

## What the test covers

The C++ tests construct inputs with a known distance and check six shapes. The benchmark uses five warmups and 50 timed calls per method, two OpenMP threads and synchronized GPU calls. The CSV includes p50 and p95 batch latency in milliseconds, throughput and separate transfer measurements.

The scoring inputs are synthetic. The full map comparison uses random images and an untrained ResNet. These numbers describe one Colab run and say nothing about defect detection accuracy.
