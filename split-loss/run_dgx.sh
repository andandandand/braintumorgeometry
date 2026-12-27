#!/usr/bin/env bash
# Run from a DGX Spark with the NGC PyTorch image already present.
set -euo pipefail
cd "$(dirname "$0")"
image="nvcr.io/nvidia/pytorch:25.11-py3"
mkdir -p results
docker run --rm --pull=never --gpus all --network none \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e MPLCONFIGDIR=/tmp/mpl \
    -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/work" -w /work \
    --entrypoint bash "$image" -ec '
      python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
      python -m pytest -q -p no:cacheprovider
      python experiment.py --device cuda --seeds 24
      python figure.py
      python build_explorer.py
    ' 2>&1 | tee results/run.log
