#!/usr/bin/env bash
# An offline PyTorch container sees one input view, source code and a private output.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${BRATS_DIR:?absolute restricted input directory}"
: "${STUDY_OUT:?absolute private output directory}"
mkdir -p "$STUDY_OUT"
image=nvcr.io/nvidia/pytorch:25.11-py3
digest="$(docker image inspect --format '{{.Id}}' "$image")"
mounts=()
if [[ -n "${M06_CHECKPOINT:-}" ]]; then
  test -f "$M06_CHECKPOINT"
  mounts+=(-v "$M06_CHECKPOINT:/model/state.pt:ro")
fi
nib="$("${UV:-uv}" run --offline --no-project --with nibabel --with 'numpy<2.3' python -c 'from pathlib import Path; import nibabel; print(Path(nibabel.__file__).parent)')"
exec docker run --rm --pull=never --gpus all --network none --read-only --tmpfs /tmp:rw,size=2g \
  --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt=no-new-privileges \
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=3 -e OPENBLAS_NUM_THREADS=1 \
  -e CUBLAS_WORKSPACE_CONFIG=:4096:8 -e PYTHONPATH=/deps -e IMAGE_ID="$digest" \
  -v "$PWD/miccai:/work/miccai:ro" -w /work -v "$BRATS_DIR:/input:ro" \
  -v "$nib:/deps/nibabel:ro" -v "$STUDY_OUT:/out" "${mounts[@]}" --entrypoint bash "$digest" \
  -c 'umask 077; exec python -u "$@"' python "$@"
