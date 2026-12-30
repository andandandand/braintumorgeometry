#!/usr/bin/env bash
# Only the replay and optional sensitivity analysis see the previous pilot.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${BRATS_DIR:?set the development input directory}"
: "${STUDY_OUT:?set a fresh private output directory}"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--weak" ) ]]; then
  echo "Usage: bash combined/run.sh [--weak]" >&2
  exit 2
fi
if [[ $# -eq 1 ]]; then
  : "${PRIOR_PILOT:?--weak requires the previous balanced run}"
  for file in config.json summary.json paired.json; do
    test -f "$PRIOR_PILOT/$file" || { echo "Missing balanced run file $file" >&2; exit 1; }
  done
fi
mkdir -p "$STUDY_OUT"
if [[ -e "$STUDY_OUT/config.json" ]]; then echo "Use a fresh output directory" >&2; exit 1; fi
previous="${PRIOR_PILOT:-}"
unset PRIOR_PILOT
bash cv/launch.sh -m pytest -q -p no:cacheprovider combined/test_train.py shape_study/test_losses.py boundary/test_train.py
bash cv/launch.sh -m combined.train "$@" | tee "$STUDY_OUT/train.log"
PRIOR_PILOT="$previous" bash cv/launch.sh -m combined.verify "$@" | tee "$STUDY_OUT/verify.log"
bash cv/launch.sh -m combined.evaluate | tee "$STUDY_OUT/evaluate.log"
bash cv/launch.sh -m combined.figure /out/summary.json /out/comparison.png "$@"
if [[ $# -eq 1 ]]; then
  PRIOR_PILOT="$previous" bash cv/launch.sh -m combined.sensitivity
fi
