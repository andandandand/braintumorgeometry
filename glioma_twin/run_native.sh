#!/usr/bin/env bash
# Run from a fresh private job with the two source packages copied in.
set -euo pipefail
umask 077
runtime=$(cd "${TWIN_RUNTIME:?pilot runtime}" && pwd -P)
image=$(docker image inspect --format '{{.Id}}' nvcr.io/nvidia/pytorch:25.11-py3)
common=(docker run --rm --pull=never --network none --read-only
        --tmpfs /tmp:rw,size=2g --user "$(id -u):$(id -g)" --cap-drop ALL
        --security-opt=no-new-privileges -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1
        -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1
        -v "$runtime/deps:/work/deps:ro" -v "$PWD/glioma_twin:/src/glioma_twin:ro"
        -w /src --entrypoint /work/deps/gen/bin/python)
case "${1:-}" in
    prepare)
        view=$(cd "${BRATS_DIR:?locked training view}" && pwd -P)
        cross=$(cd "${CROSS_DIR:?original synthetic cross}" && pwd -P)
        [[ -s "$view/train.json" && -s "$view/validation.json" && -s "$cross/anatomy.csv" ]]
        for name in test.json training.zip splits; do
            [[ ! -e "$view/$name" ]] || { echo "Mount only training-input" >&2; exit 1; }
        done
        mkdir out
        echo "$image" > image.txt
        sha256sum glioma_twin/*.{py,cu,sh} glioma_inverse/*.py > source.sha256
        (cd "$cross" && sha256sum anatomy.csv) > reference.sha256
        "${common[@]}" -v "$PWD/glioma_inverse:/src/glioma_inverse:ro" \
            -v "$view:/input:ro" -v "$cross:/cross:ro" -v "$PWD/out:/out" \
            "$image" -u -m glioma_twin.prepare_native /input /cross /out
        ;;
    native|observed)
        [[ "$image" == "$(cat image.txt)" ]]
        sha256sum --quiet -c source.sha256
        "${common[@]}" --gpus all --tmpfs /build:rw,exec,nosuid,nodev,size=512m \
            -e TMPDIR=/build -v "$PWD/out/$1:/out" "$image" -u -m glioma_twin.solve_native /out "${@:2}"
        ;;
    *) echo "Usage: run_native.sh prepare|native|observed" >&2; exit 2 ;;
esac
