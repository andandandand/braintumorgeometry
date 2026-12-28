#!/usr/bin/env bash
# Use only the authorized BraTS training-input view. All outputs are private.
set -euo pipefail
umask 077
: "${BRATS_DIR:?set BRATS_DIR to the locked training-input view}"
: "${NEMO_DEPS:?set NEMO_DEPS to the PhysicsNeMo 1.3.0 wheel directory}"
view=$(cd "$BRATS_DIR" && pwd -P)
deps=$(cd "$NEMO_DEPS" && pwd -P)
test -f "$deps/physicsnemo/__init__.py"
test -f "$view/train.json" && test -f "$view/validation.json"
for item in test.json training.zip splits; do
    if [[ -e "$view/$item" ]]; then echo "Use only training-input" >&2; exit 1; fi
done
image=$(docker image inspect --format '{{.Id}}' nvcr.io/nvidia/pytorch:25.11-py3)
nib=$("${UV:-uv}" run --offline --no-project --with nibabel --with 'numpy<2.3' python -c \
    'from pathlib import Path; import nibabel; print(Path(nibabel.__file__).parent)')
job=$(mktemp -d "${RUN_PARENT:-$HOME}/physicsnemo-inverse.XXXXXXXX")
job=$(cd "$job" && pwd -P)
echo "Private workspace $job"
mkdir -p "$job/src/cv" "$job/out"
cd "$(dirname "$0")"
cp brats_masks.py cohort.py fisher.py trials.py variable.py inverse.py train_inverse.py \
    evaluate.py aggregate.py ../split-loss/split_loss.py "$job/src/"
cp ../split-loss/cv/{__init__,geometry}.py "$job/src/cv/"
echo "$image" > "$job/image.txt"
run_stage() {
    local mounts=()
    if [[ $1 == cohort.py ]]; then mounts=(-v "$view:/input:ro"); fi
    docker run --rm --pull=never --gpus all --network none --read-only \
        --tmpfs /tmp:rw,size=2g --user "$(id -u):$(id -g)" --cap-drop ALL \
        --security-opt=no-new-privileges -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
        -e OMP_NUM_THREADS=3 -e OPENBLAS_NUM_THREADS=1 -e PYTHONPATH=/work:/deps:/extras \
        -e CUBLAS_WORKSPACE_CONFIG=:4096:8 -v "$deps:/deps:ro" -v "$nib:/extras/nibabel:ro" \
        -v "$job/src:/work:ro" -v "$job/out:/out" "${mounts[@]}" -w /work \
        --entrypoint python "$image" -u "$@"
}
for stage in cohort trials variable; do
    run_stage "$stage.py" 2>&1 | tee "$job/$stage.log"
done
for mode in fixed variable plain; do
    run_stage train_inverse.py "$mode" 2>&1 | tee "$job/$mode-train.log"
    run_stage evaluate.py "$mode" 2>&1 | tee "$job/$mode-eval.log"
done
