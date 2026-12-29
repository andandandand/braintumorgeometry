#!/usr/bin/env bash
# Replay an existing pair, optionally comparing against its saved three-arm control.
set -euo pipefail
umask 077
: "${REFERENCE_RUN:?set REFERENCE_RUN to the original two-model run directory}"
ref=$(cd "$REFERENCE_RUN" && pwd -P)
if [[ ! -s "$ref/out/case.npz" || ! -s "$ref/out/comparison.npz" ]]; then
    echo "Missing two-model reference case or comparison" >&2
    exit 1
fi
reference="$ref/out/comparison.npz"
mode=control
options=()
if [[ -n "${THREE_MODEL_RUN:-}" ]]; then
    if [[ ! -s "$THREE_MODEL_RUN/out/comparison.npz" ]] ||
       [[ "$THREE_MODEL_RUN/out/comparison.npz" -ef "$reference" ]]; then
        echo "Missing separate three-model reference comparison" >&2
        exit 1
    fi
    reference="$(cd "$THREE_MODEL_RUN" && pwd -P)/out/comparison.npz"
    mode=regional
    options+=(--regional)
fi
runtime=$(cd "${TWIN_RUNTIME:-$ref}" && pwd -P)
py="$runtime/renderenv/bin/python"
test -x "$py" && test -d "$runtime/deps/gen" || {
    echo "Set TWIN_RUNTIME to the original Spark installation directory" >&2
    exit 1
}
root=$(cd "$(dirname "$0")/.." && pwd -P)
job=$(mktemp -d "${RUN_PARENT:-$HOME}/glioma-control.XXXXXXXX")
cd "$job"
job=$PWD
echo "Private run: $job"
mkdir -p src/glioma_twin out/omniverse
cp "$root"/glioma_twin/{*.py,run_spark.sh,run_control.sh} src/glioma_twin/
sha256sum src/glioma_twin/* > source.sha256
image=$(docker image inspect --format '{{.Id}}' nvcr.io/nvidia/pytorch:25.11-py3)
echo "$image" > image.txt
solve=(docker run --rm --pull=never --gpus all --network none --read-only
       --tmpfs /tmp:rw,size=2g --user "$(id -u):$(id -g)" --cap-drop ALL
       --security-opt=no-new-privileges -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1
       -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 -w /work/src
       -v "$job/src:/work/src:ro" -v "$runtime/deps:/work/deps:ro"
       -v "$ref/out/case.npz:/case.npz:ro" -v "$job/out:/out"
       --entrypoint /work/deps/gen/bin/python "$image")
"${solve[@]}" -m pytest -p no:cacheprovider -q glioma_twin/test_{growth,shuffle,regional}.py
"${solve[@]}" -m glioma_twin.growth --input /case.npz --out /out/comparison.npz \
    --device cuda --ensemble 8 --seed 42 --shuffle-seed 1042 "${options[@]}"
export XDG_CACHE_HOME="$runtime/render-cache"
(
    cd src
    "$py" -m pytest -q glioma_twin/test_{scene,runner,check_control,check_regional,plot_control,plot_regional,render}.py
)
"$py" "src/glioma_twin/check_$mode.py" --reference "$reference" \
    --input out/comparison.npz --out out/checks.json
"$py" "src/glioma_twin/plot_$mode.py" --input out/comparison.npz --out out/plot.png
"$py" src/glioma_twin/scene.py --input out/comparison.npz --out out/omniverse/scene.usdc
"$py" -u src/glioma_twin/render.py --scene out/omniverse/scene.usdc \
    --out out/frames --passes 24 > rtx.log 2>&1
ffmpeg -nostdin -loglevel error -framerate 1/2 -pattern_type glob -i 'out/frames/day-*.png' \
    -vf 'fps=24,format=yuv420p' -c:v libx264 -crf 15 -movflags +faststart out/comparison.mp4
echo "Private Omniverse stage and video in $job/out"
