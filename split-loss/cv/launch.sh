#!/usr/bin/env bash
# Isolated training. A host-side MLflow client receives aggregate JSON events.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${BRATS_DIR:?absolute path to GLI cases and manifest.json}"
: "${STUDY_OUT:?private directory for training output}"
mkdir -p "$STUDY_OUT"
nib="$("${UV:-uv}" run --no-project --with nibabel --with 'numpy<2.3' python -c 'from pathlib import Path; import nibabel; print(Path(nibabel.__file__).parent)')"
prior=()
if [[ -n "${PRIOR_PILOT:-}" ]]; then
  prior=(-v "$PRIOR_PILOT:/prior:ro")
fi
exec docker run --rm --pull=never --gpus all --network none --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e MPLCONFIGDIR=/tmp/mpl -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=3 \
  -e CUBLAS_WORKSPACE_CONFIG=:4096:8 -e PYTHONPATH=/deps -e OPENBLAS_NUM_THREADS=1 \
  -v "$PWD:/work:ro" -w /work -v "$BRATS_DIR:/input:ro" -v "$nib:/deps/nibabel:ro" \
  "${prior[@]}" -v "$STUDY_OUT:/out" --entrypoint bash nvcr.io/nvidia/pytorch:25.11-py3 \
  -c 'umask 077; exec python -u "$@"' python "$@"
