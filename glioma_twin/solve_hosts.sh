#!/usr/bin/env bash
# Run in the private job directory. Keep the primary solver inputs isolated.
set -euo pipefail
umask 077
: "${TWIN_RUNTIME:?original generation runtime}"
image=$(cat image.txt)
run=(docker run --rm --pull=never --network none --gpus all --read-only
    --tmpfs /tmp:rw,size=2g --tmpfs /build:rw,exec,nosuid,nodev,size=512m -e TMPDIR=/build
    --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt=no-new-privileges
    -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1
    -v "$TWIN_RUNTIME/deps:/work/deps:ro" -v "$PWD/glioma_twin:/src/glioma_twin:ro"
    -v "$PWD/cross:/out" -w /src --entrypoint /work/deps/gen/bin/python "$image")
"${run[@]}" -u -m glioma_twin.solve_anatomy /out "$@"
