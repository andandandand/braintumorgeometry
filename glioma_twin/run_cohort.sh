#!/usr/bin/env bash
# Run on a DGX Spark. Only the offline annotation step mounts BraTS.
set -euo pipefail
umask 077
: "${BRATS_DIR:?set BRATS_DIR to the locked training-input view}"
view=$(cd "$BRATS_DIR" && pwd -P)
for name in test.json training.zip splits; do
    if [[ -e "$view/$name" ]]; then echo "Mount only training-input" >&2; exit 1; fi
done
[[ -f "$view/train.json" && -f "$view/validation.json" ]] || {
    echo "Missing training-input manifests" >&2; exit 1;
}
runtime=$(cd "${TWIN_RUNTIME:?set TWIN_RUNTIME to the original pilot job}" && pwd -P)
[[ -s "$runtime/out/case.npz" && -d "$runtime/deps/gen" ]] || {
    echo "Missing private pilot case or runtime" >&2; exit 1;
}
root=$(cd "$(dirname "$0")/.." && pwd -P)
job=$(mktemp -d "${RUN_PARENT:-$HOME}/glioma-cohort.XXXXXXXX")
cd "$job"
job=$PWD
echo "Private run: $job"
mkdir -p src/{glioma_twin,glioma_inverse} out
cp "$root"/glioma_twin/{*.py,*.sh} src/glioma_twin/
cp "$root/glioma_inverse/brats_masks.py" src/glioma_inverse/
sha256sum src/*/*.py src/glioma_twin/*.sh > source.sha256
image=$(docker image inspect --format '{{.Id}}' nvcr.io/nvidia/pytorch:25.11-py3)
echo "$image" > image.txt
base=(docker run --rm --pull=never --network none --read-only
      --tmpfs /tmp:rw,size=2g --user "$(id -u):$(id -g)" --cap-drop ALL
      --security-opt=no-new-privileges -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1
      -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 -w /work/src
      -v "$job/src:/work/src:ro" -v "$runtime/deps:/work/deps:ro" -v "$job/out:/out"
      --entrypoint /work/deps/gen/bin/python)
"${base[@]}" --gpus all "$image" -m pytest -p no:cacheprovider -q \
    glioma_twin/test_{prepare,prepare_cohort,growth,shuffle,regional}.py
"${base[@]}" -v "$view:/input:ro" -v "$runtime/out/case.npz:/pilot.npz:ro" \
    "$image" -m glioma_twin.prepare_cohort --brats /input --pilot /pilot.npz --out /out
for case in C{01..10}; do
    echo "$case CUDA start $(date -Is)"
    "${base[@]}" --gpus all "$image" -m glioma_twin.growth \
        --input "/out/$case/case.npz" --out "/out/$case/comparison.npz" \
        --device cuda --ensemble 8 --seed 42 --shuffle-seed 1042 --regional
    echo "$case CUDA complete $(date -Is)"
done
