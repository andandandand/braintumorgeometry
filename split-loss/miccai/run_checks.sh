#!/usr/bin/env bash
# Run only on the private development cohort. Each launch starts a new process.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${DEV:?absolute path to the development directory}"
: "${WORK:?new private job directory on the same filesystem as DEV}"
[[ "$DEV" == /* && "$WORK" == /* && ! -e "$WORK" ]]
mkdir -m 700 "$WORK"
export BRATS_DIR="$DEV" STUDY_OUT="$WORK/run"
unset M06_CHECKPOINT
bash miccai/launch.sh -m pytest -q -p no:cacheprovider miccai | tee "$WORK/tests.log"
for config in 'overfit 800' 'continuous 12' 'interrupted 6' 'resumed 12'; do
  set -- $config
  bash miccai/launch.sh -m miccai.train "$1" --until "$2" | tee "$WORK/$1.log"
done
bash miccai/launch.sh -m miccai.verify --resume-only
python3 -m miccai.views "$DEV" "$WORK/mri"
export M06_CHECKPOINT="$WORK/run/overfit/state.pt"
bash miccai/launch.sh -m miccai.inference inference | tee "$WORK/inference.log"
BRATS_DIR="$WORK/mri" STUDY_OUT="$WORK/blind" \
  bash miccai/launch.sh -m miccai.inference images_only | tee "$WORK/images_only.log"
mv "$WORK/blind/images_only" "$STUDY_OUT/images_only"
unset M06_CHECKPOINT
bash miccai/launch.sh -m miccai.verify | tee "$WORK/verification.log"
