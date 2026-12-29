#!/usr/bin/env bash
# Run from the repository root. Supply a new directory for the synthetic outputs.
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
py=${PYTHON:-python3}
dest=${1:-out}
image=${TORCH_IMAGE:-nvcr.io/nvidia/pytorch:25.11-py3}
test -f synthetic_twin/phantom.py
mkdir "$dest"
dest=$(cd "$dest" && pwd)
"$py" -m pytest -q synthetic_twin/test_phantom.py synthetic_twin/test_archive.py
"$py" -m synthetic_twin.phantom --out "$dest"
# No network, home directory or data mounts in the numerical worker.
worker=(docker run --rm --gpus all --network none --user "$(id -u):$(id -g)"
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1
  -v "$PWD/synthetic_twin:/project/synthetic_twin:ro" -v "$dest:/out"
  -w /project "$image" python -m)
"${worker[@]}" pytest -p no:cacheprovider -q synthetic_twin/test_numerics.py
"${worker[@]}" synthetic_twin.numerics --out /out --device cuda
"$py" -m synthetic_twin.archive --out "$dest" --stress --html
sha256sum "$dest"/{full.npz,computed.npz,phantom.gtv,broken.gtv,stress.gtv,GliomaLab.html}
