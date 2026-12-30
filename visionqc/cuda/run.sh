#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 EXPORT_FIXTURE=1
nvidia-smi --query-gpu=name,driver_version --format=csv > hardware.txt
nvcc --version >> hardware.txt
make -B gpu
./gpu | tee results.csv
make -B bridge
python compare.py | tee -a results.csv
awk -f plot.awk results.csv > throughput.svg
zip -q VisionQC_results.zip results.csv throughput.svg hardware.txt
