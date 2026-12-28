#!/usr/bin/env bash
# Reuse the image, solver fields and Python wheels from run_spark.sh.
set -euo pipefail
umask 077
base=$(cd "${1:?Pass the workspace printed by run_spark.sh}" && pwd)
for file in image.txt deps out/pairs.npz out/fine.npz out/predictions.npz; do
    [[ -e "$base/$file" ]] || { echo "Missing $base/$file" >&2; exit 1; }
done
image=$(cat "$base/image.txt")
docker image inspect "$image" >/dev/null
job=$(mktemp -d "${RUN_PARENT:-$HOME}/meningioma-geometry.XXXXXXXX")
job=$(cd "$job" && pwd)
echo "Workspace $job"
mkdir -p "$job/src/cv" "$job/out"
cd "$(dirname "$0")"
cp simulate.py cases.py spark_fno.py spark_replay.py geometry_eval.py geometry_fno.py \
    ray_width.py ../split-loss/split_loss.py "$job/src/"
cp ../split-loss/cv/{__init__,geometry}.py "$job/src/cv/"
echo "$image" > "$job/image.txt"

run_stage() {
    docker run --rm --pull=never --gpus all --network none --read-only \
        --tmpfs /tmp:rw,size=2g --user "$(id -u):$(id -g)" --cap-drop ALL \
        --security-opt=no-new-privileges -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
        -e OMP_NUM_THREADS=3 -e OPENBLAS_NUM_THREADS=1 -e PYTHONPATH=/work:/deps \
        -e CUBLAS_WORKSPACE_CONFIG=:4096:8 -v "$base/deps:/deps:ro" \
        -v "$base/out:/base:ro" -v "$job/src:/work:ro" -v "$job/out:/out" \
        -w /work --entrypoint python "$image" -u "$@"
}
run_stage geometry_eval.py fine /base /out 2>&1 | tee "$job/fine.log"
for seed in 2027 2028 2029; do
    run_stage geometry_fno.py /base /out "$seed" 2>&1 | tee "$job/$seed.log"
done
run_stage geometry_eval.py eval /base /out 2>&1 | tee "$job/eval.log"
