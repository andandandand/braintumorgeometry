#!/usr/bin/env bash
# The Docker job has no network access. The original cases are mounted read-only.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${BRATS_DIR:?Set BRATS_DIR to the 20-case GLI folder with manifest.json}"
: "${STUDY_OUT:?Set STUDY_OUT to an absolute private output directory}"
mkdir -p "$STUDY_OUT"
nib="$(${UV:-uv} run --no-project --with nibabel --with 'numpy<2.3' python -c 'from pathlib import Path; import nibabel; print(Path(nibabel.__file__).parent)')"
container=(docker run --rm --pull=never --gpus all --network none
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e MPLCONFIGDIR=/tmp/mpl -e PYTHONDONTWRITEBYTECODE=1
  -v "$PWD:/work:ro" -w /work -v "$BRATS_DIR:/input:ro"
  -v "$nib:/deps/nibabel:ro" -e PYTHONPATH=/deps -v "$STUDY_OUT:/out"
  --entrypoint bash nvcr.io/nvidia/pytorch:25.11-py3 -c 'umask 077; exec python "$@"' python)
case "${1:-run}" in
  run)
    "${container[@]}" -m pytest -q -p no:cacheprovider | tee "$STUDY_OUT/tests.log"
    "${container[@]}" -m brats.study --data /input --out /out | tee "$STUDY_OUT/study.log"
    ;;
  report)
    "${container[@]}" -m brats.report /out
    ;;
  check)
    "${container[@]}" -m pytest -q -p no:cacheprovider
    ;;
  *) echo "Use run, check or report" >&2; exit 2 ;;
esac
