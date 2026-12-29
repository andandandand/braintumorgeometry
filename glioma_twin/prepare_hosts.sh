#!/usr/bin/env bash
# Run in the private job directory. No original subject IDs or scans are needed.
set -euo pipefail
umask 077
: "${COHORT_RUN:?original private ten-case directory}"
: "${TWIN_RUNTIME:?original generation runtime}"
mkdir -m 700 cross
image=$(cat image.txt)
docker run --rm --pull=never --network none --read-only --tmpfs /tmp:rw,size=2g \
    --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt=no-new-privileges \
    -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1 \
    -v "$TWIN_RUNTIME/deps:/work/deps:ro" -v "$PWD/glioma_twin:/src/glioma_twin:ro" \
    -v "$PWD/glioma_inverse:/src/glioma_inverse:ro" -v "$COHORT_RUN/out:/ref:ro" \
    -v "$PWD/generation:/generation:ro" -v "$PWD/cross:/out" -w /src \
    --entrypoint /work/deps/gen/bin/python "$image" \
    -m glioma_twin.prepare_anatomy /ref /generation /out
