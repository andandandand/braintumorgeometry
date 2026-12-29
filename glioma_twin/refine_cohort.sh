#!/usr/bin/env bash
# Secondary numerical sensitivity analysis. The primary cohort stays untouched.
set -euo pipefail
umask 077
runtime=$(cd "${TWIN_RUNTIME:?set TWIN_RUNTIME to the original pilot job}" && pwd -P)
py="$runtime/renderenv/bin/python"
cd "${1:?pass the private cohort run directory}"
job=$PWD
image=$(cat image.txt)
mkdir -m 700 fine
for case in C{01..10}; do
    until [[ -s "out/$case/comparison.json" ]]; do
        if (( SECONDS > 7200 )); then echo "$case has no complete solve" >&2; exit 1; fi
        sleep 4
    done
    near=$("$py" - "out/$case/comparison.npz" <<'PY'
import numpy as np
import sys
with np.load(sys.argv[1]) as a:
    assert float(a['spacing']) == 1 and np.array_equal(a['cutoffs'], [.1,.2,.3,.5])
    delta = a['last_day_volume_ml'][:, 1, 1:3] - a['regional_last_day_ml'][:, 1:3]
    assert delta.shape == (8, 2) and np.isfinite(delta).all()
    print(int(np.abs(np.rint(delta * 1000).sum(axis=0)).min() <= 8 * 50))
PY
)
    if [[ $near == 0 ]]; then echo "$case outside sensitivity subset"; continue; fi
    echo "$case refinement start $(date -Is)"
    mkdir "fine/$case"
    docker run --rm --pull=never --network none --read-only --gpus all \
        --tmpfs /tmp:rw,size=2g --user "$(id -u):$(id -g)" --cap-drop ALL \
        --security-opt=no-new-privileges -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
        -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 -w /work/src \
        -v "$job/src:/work/src:ro" -v "$runtime/deps:/work/deps:ro" \
        -v "$job/out/$case/case.npz:/case.npz:ro" -v "$job/fine/$case:/fine" \
        --entrypoint /work/deps/gen/bin/python "$image" -m glioma_twin.growth \
        --input /case.npz --out /fine/comparison.npz --device cuda --ensemble 8 \
        --seed 42 --shuffle-seed 1042 --regional --time-refinement 2
    "$py" src/glioma_twin/check_cohort_case.py "out/$case/case.npz" \
        "fine/$case/comparison.npz" "fine/$case/checks.json"
    echo "$case refinement verified $(date -Is)"
done
echo "Sensitivity check complete"
