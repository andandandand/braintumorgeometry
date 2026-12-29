#!/usr/bin/env bash
# Private run on the Spark. Both output directories must be new and outside the repo.
# PYTHON=/path/to/python TORCH_IMAGE=local-image bash synthetic_twin/run_placement.sh \
#   /private/case.npz /private/replay.npz /private/result /scratch/placement
set -euo pipefail
umask 077
if [[ $# != 4 ]]; then
  echo "Usage: $0 PILOT.npz REPLAY.npz NEW_DEST NEW_SCRATCH" >&2
  exit 2
fi
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
py=${PYTHON:-python3}
image=${TORCH_IMAGE:-nvcr.io/nvidia/pytorch:25.11-py3}
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2

# Check host dependencies, paired input files and output locations before writing.
"$py" -c '
from pathlib import Path
import sys
import numpy, scipy, zarr
from zarr.codecs import BloscCodec
root, pilot, replay, dest, scratch = map(Path, sys.argv[1:])
if sys.version_info < (3, 11):
    sys.exit("Host Python 3.11 or later is required")
if not all(p.is_file() and p.with_suffix(".qc.json").is_file() for p in (pilot, replay)):
    sys.exit("Each placement needs an NPZ and matching .qc.json")
if pilot.samefile(replay):
    sys.exit("Supply the original placement and its independent reconstruction")
if dest.resolve() == scratch.resolve() or any(
        p.exists() or p.resolve().is_relative_to(root) for p in (dest, scratch)):
    sys.exit("Choose two new, distinct output directories outside the project")
' "$root" "$@"
image_id=$(docker image inspect --format '{{.Id}}' "$image")
mkdir -- "$3" "$4"
dest=$(cd "$3" && pwd -P)
scratch=$(cd "$4" && pwd -P)
printf '%s\n' "$image_id" > "$dest/torch-image.txt"
worker=(docker run --pull=never --rm --gpus all --network none --user "$(id -u):$(id -g)"
  -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2
  -e HOME=/work -e TRITON_CACHE_DIR=/work/.triton
  -v "$root/synthetic_twin:/project/synthetic_twin:ro" -v "$scratch:/work" -w /project)
"${worker[@]}" "$image_id" python -m pytest -p no:cacheprovider -q \
  synthetic_twin/test_placement_ops.py \
  synthetic_twin/test_placement.py::test_registration \
  synthetic_twin/test_placement.py::test_masked_rate_matching \
  synthetic_twin/test_placement.py::test_closed_run_and_replay 2>&1 | tee "$dest/tests.log"

initial="$dest/initial.npz"
"$py" -m synthetic_twin.placement_input --pilot "$1" --replay "$2" --out "$initial"
for seed in {42..49}; do
  name=main
  args=(--seed "$seed" --days 56 --device cuda)
  if ((seed != 42)); then name="draw-$seed"; args+=(--paired); fi
  mkdir "$dest/$name"
  "${worker[@]}" -v "$initial:/initial.npz:ro" "$image_id" python -m synthetic_twin.placement_run \
    --input /initial.npz --out "/work/$name" "${args[@]}" 2>&1 | tee "$dest/$name/solver.log"
  cp "$scratch/$name"/{run.json,daily.jsonl,report.json,replay.npz} "$dest/$name/"
done

# Retain the full snapshots on scratch. CPU audit and exports run in host Python.
source_args=(--initial "$initial" --run "$scratch/main")
"$py" -m synthetic_twin.placement_audit "${source_args[@]}" --out "$dest/audit" \
  --archive "$dest/placement.zarr" --inventory
"$py" -m synthetic_twin.placement_bundle "${source_args[@]}" --out "$dest/weekly.gtv" --weekly
"$py" -m synthetic_twin.placement_bundle "${source_args[@]}" --out "$dest/daily.gtv"
"$py" -m synthetic_twin.placement_viewer --out "$dest/PlacementViewer.html"
"$py" -m synthetic_twin.placement_viewer --out "$dest/Weekly.html" --bundle "$dest/weekly.gtv"
echo 'Placement run, independent archive and offline exports complete. Keep both directories private.'
