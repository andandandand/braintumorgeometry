#!/usr/bin/env bash
# From the split-loss directory, only the replay sees the previous pilot.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${BRATS_DIR:?set the development input directory}"
: "${STUDY_OUT:?set a fresh private output directory}"
mkdir -p "$STUDY_OUT"
if [[ -e "$STUDY_OUT/config.json" ]]; then echo "Use a fresh output directory" >&2; exit 1; fi
previous="${PRIOR_PILOT:-}"
unset PRIOR_PILOT
bash cv/launch.sh -m pytest -q -p no:cacheprovider combined/test_train.py shape_study/test_losses.py boundary/test_train.py
bash cv/launch.sh -m combined.train | tee "$STUDY_OUT/train.log"
PRIOR_PILOT="$previous" bash cv/launch.sh -m combined.verify | tee "$STUDY_OUT/verify.log"
bash cv/launch.sh -m combined.evaluate | tee "$STUDY_OUT/evaluate.log"
bash cv/launch.sh -m combined.figure /out/summary.json /out/comparison.png
