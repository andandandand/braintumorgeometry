#!/usr/bin/env bash
# Run from the repository root on the Spark. The destination must be new.
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
py=${PYTHON:-python3}
dest=${1:-coupled-out}
image=${TORCH_IMAGE:-nvcr.io/nvidia/pytorch:25.11-py3}
test -f synthetic_twin/scale.py
mkdir "$dest"
dest=$(cd "$dest" && pwd)
worker=(docker run --rm --gpus all --network none --user "$(id -u):$(id -g)"
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1
  -v "$PWD/synthetic_twin:/project/synthetic_twin:ro" -v "$dest:/out"
  -w /project "$image" python -m)
"$py" -m pytest -q synthetic_twin/test_phantom.py synthetic_twin/test_evolution.py
"${worker[@]}" pytest -p no:cacheprovider -q synthetic_twin/test_scale.py
"$py" -m synthetic_twin.phantom --out "$dest/initial" --evolution
"$py" -c 'from synthetic_twin.evolution_report import experiments
for name,h,dt,seed,mode in experiments():
    print(name,h,dt,seed,mode or "none")' > "$dest/experiments.txt"
while read -r name h dt seed mode; do
  options=()
  if [[ "$name" != coupled ]]; then options+=(--save-every 0); fi
  case "$mode" in
    fixed) options+=(--history /out/coupled/replay.npz) ;;
    --no-neighbors|--no-direct-oxygen|--no-patch-oxygen) options+=("$mode") ;;
    '--contrast 0') options+=(--contrast 0) ;;
    none) ;;
    *) echo "Unknown condition $mode" >&2; exit 1 ;;
  esac
  "${worker[@]}" synthetic_twin.scale --input "/out/initial/initial-$h.npz" --device cuda \
    --out "/out/$name" --spacing "$h" --dt "$dt" --days 56 --seed "$seed" "${options[@]}" | tee "$dest/$name.log"
done < "$dest/experiments.txt"
args=(--initial "$dest/initial/initial-1.npz" --run "$dest/coupled" --out "$dest/publish")
"$py" -m synthetic_twin.evolution_audit "${args[@]}"
"$py" -m synthetic_twin.evolution "${args[@]}" --daily --html
"$py" -m synthetic_twin.evolution_report --root "$dest" --out "$dest/publish"
"$py" -m synthetic_twin.evolution_plot --input "$dest/coupled/daily.jsonl" --out "$dest/publish/trajectories.svg"
sha256sum "$dest/publish/"{weekly.gtv,daily.gtv,GliomaEvolution.html}
