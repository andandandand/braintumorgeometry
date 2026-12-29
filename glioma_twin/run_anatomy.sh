#!/usr/bin/env bash
# Reuse the private cohort and pilot installation on a DGX Spark.
set -euo pipefail
umask 077
COHORT_RUN=$(cd "${COHORT_RUN:?original private cohort run}" && pwd -P)
TWIN_RUNTIME=$(cd "${TWIN_RUNTIME:?original private pilot installation}" && pwd -P)
export COHORT_RUN TWIN_RUNTIME
for index in {1..10}; do
    case=$(printf 'C%02d' "$index")
    [[ -s "$COHORT_RUN/out/$case/case.npz" ]] || {
        echo "Missing prior cohort input $case" >&2
        exit 1
    }
done
py="$TWIN_RUNTIME/renderenv/bin/python"
[[ -x "$py" && -d "$TWIN_RUNTIME/deps/gen" ]] || {
    echo "Missing pilot generation or rendering environment" >&2
    exit 1
}
command -v ffmpeg >/dev/null
root=$(cd "$(dirname "$0")/.." && pwd -P)
job=$(mktemp -d "${RUN_PARENT:-$HOME}/glioma-anatomy.XXXXXXXX")
cd "$job"
echo "Private run $PWD"
mkdir glioma_twin glioma_inverse
cp "$root"/glioma_twin/{*.py,*.sh,*.cu} glioma_twin/
cp "$root/glioma_inverse/brats_masks.py" glioma_inverse/
sha256sum glioma_twin/* glioma_inverse/* > source.sha256
export PYTHONPATH="$PWD" XDG_CACHE_HOME="$TWIN_RUNTIME/render-cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
bash glioma_twin/generate_anatomies.sh "$PWD" > generation.log 2>&1
bash glioma_twin/prepare_hosts.sh > placements.log 2>&1
bash glioma_twin/solve_hosts.sh --replay 3 > solve.log 2>&1
"$py" -u glioma_twin/post_anatomy.py cross > post.log 2>&1
"$py" -u glioma_twin/anatomy_render.py cross --passes 12 --days 56 \
    --time-lapse-case C01 --resume > render.log 2>&1
"$py" -u -m glioma_twin.anatomy_media cross > media.log 2>&1
echo "Completed analysis, OpenUSD and media under $PWD/cross"
