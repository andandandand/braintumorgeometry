#!/usr/bin/env bash
# Run from a fresh, private output directory. Only the replay sees the old study.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${BRATS_DIR:?set the development input directory}"
: "${STUDY_OUT:?set a fresh private output directory}"
mkdir -p "$STUDY_OUT"
if [[ -e "$STUDY_OUT/config.json" ]]; then echo "Use a fresh output directory" >&2; exit 1; fi
previous="${PRIOR_PILOT:-}"
unset PRIOR_PILOT
bash cv/launch.sh -m pytest -q -p no:cacheprovider shape_study boundary
bash cv/launch.sh -m shape_study.train | tee "$STUDY_OUT/train.log"
PRIOR_PILOT="$previous" bash cv/launch.sh -m shape_study.verify | tee "$STUDY_OUT/verify.log"
bash cv/launch.sh -m shape_study.evaluate | tee "$STUDY_OUT/evaluate.log"
bash cv/launch.sh -m shape_study.figure /out/summary.json /out/comparison.png
bash cv/launch.sh -m shape_study.curvature_metric
