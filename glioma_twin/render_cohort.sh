#!/usr/bin/env bash
# Can start as soon as the first case has been solved. Use the same TWIN_RUNTIME.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")" && pwd -P)
runtime=$(cd "${TWIN_RUNTIME:?set TWIN_RUNTIME to the original pilot job}" && pwd -P)
py="$runtime/renderenv/bin/python"
export XDG_CACHE_HOME="$runtime/render-cache" OPENBLAS_NUM_THREADS=1
cd "${1:?pass the private cohort run directory}"
test -d out/C10
sha256sum "$root"/{scene.py,render.py,render_cohort.sh,check_cohort_case.py,check_regional.py,check_control.py,cohort_stats.py,cohort_scene.py} > renderer.sha256
for case in C{01..10}; do
    dir="out/$case"
    until [[ -s "$dir/comparison.json" ]]; do
        if (( SECONDS > 7200 )); then echo "$case has no complete solve" >&2; exit 1; fi
        sleep 4
    done
    echo "$case verifying $(date -Is)"
    "$py" "$root/check_cohort_case.py" "$dir/case.npz" "$dir/comparison.npz" "$dir/checks.json"
    for level in 0.20 0.30; do
        stem=comparison
        if [[ $level == 0.30 ]]; then stem=threshold-030; fi
        usd="$dir/omniverse/$stem.usdc"
        frames="$dir/frames-$stem"
        echo "$case $level exporting $(date -Is)"
        "$py" "$root/scene.py" --input "$dir/comparison.npz" --out "$usd" --level "$level" --case "$case"
        "$py" -u "$root/render.py" --scene "$usd" --out "$frames" --passes 24 > "$dir/$stem-rtx.log" 2>&1
        for day in 00 07 14 28 56; do test -s "$frames/day-$day.png"; done
        ffmpeg -y -nostdin -loglevel error -framerate 1/2 -pattern_type glob -i "$frames/day-*.png" \
            -vf 'fps=24,format=yuv420p' -threads 4 -c:v libx264 -crf 15 -movflags +faststart "$dir/$stem.mp4"
        echo "$case $level rendered $(date -Is)"
    done
done
"$py" "$root/cohort_stats.py" out
"$py" "$root/cohort_scene.py" out
cd out
for stem in comparison threshold-030; do
    for case in C{01..10}; do echo "file '$case/$stem.mp4'"; done > "$stem.txt"
    ffmpeg -y -nostdin -loglevel error -f concat -safe 1 -i "$stem.txt" -c copy -movflags +faststart "$stem.mp4"
done
echo "Cohort statistics and both videos complete"
