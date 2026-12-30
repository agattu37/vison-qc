set -eu
python -m pip install -q pybind11
base=https://raw.githubusercontent.com/agattu37/vison-qc/19652d598422540aa4f424998e247dbb78394ec3/visionqc/src/visionqc/models
mkdir -p visionqc/models
for f in autoencoder.py padim.py; do
  curl -fsSL --retry 2 "$base/$f" -o "visionqc/models/$f"
done
