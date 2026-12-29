#!/usr/bin/env bash
# The original T1 is B01. Generate the next nine T1s without any BraTS mount.
set -euo pipefail
umask 077
runtime=$(cd "${TWIN_RUNTIME:?set TWIN_RUNTIME to the original pilot job}" && pwd -P)
job=$(cd "${1:?supply an existing private job directory}" && pwd -P)
cd "$job"
image=$(docker image inspect --format '{{.Id}}' nvcr.io/nvidia/pytorch:25.11-py3)
echo "$image" > image.txt
gen=da438fec6484cdb6f421f8c7051d954ebefff730
base=(docker run --rm --pull=never --gpus all --user "$(id -u):$(id -g)"
      --cap-drop ALL --security-opt=no-new-privileges -e HOME=/tmp
      -e OMP_NUM_THREADS=4 -e PYTHONDONTWRITEBYTECODE=1)
(
    cd "$runtime"
    test "$(git -C NV-Generate-CTMR rev-parse HEAD)" = "$gen"
    sha256sum -c - <<'HASH'
04501d61d96cf14a323dadaec7d8dafa73ad7534515bef38f18a08b9aedb1be9  nv-generate-mr-brain/scripts/run_mr_brain.py
1f8a7a056d0ebc00486edc43c26768bf1c12eaa6df9dd172e34598003be95eb3  NV-Generate-CTMR/models/autoencoder_v1.pt
90c4a015879d4f2caa3f398ea85a7e14af208ad5404bd62d54b4b59327c73b36  NV-Generate-CTMR/models/diff_unet_3d_rflow-mr-brain_v1.pt
HASH
)
for i in {2..10}; do
    brain=$(printf 'B%02d' "$i")
    seed=$((1233+i))
    dest="$job/generation/$brain"
    mkdir -p "$dest"
    echo "$brain seed $seed start $(date -Is)"
offline=("${base[@]}" --network none --read-only --tmpfs /tmp:rw,size=2g --shm-size=2g
         -v "$runtime/deps:/work/deps:ro" -v "$dest:/out")
"${offline[@]}" -v "$runtime/NV-Generate-CTMR:/work/NV-Generate-CTMR:ro" \
    -v "$runtime/nv-generate-mr-brain:/work/skills/nv-generate-mr-brain:ro" \
    -w /work -e SEED="$seed" -e NV_GENERATE_ROOT=/work/NV-Generate-CTMR --entrypoint bash "$image" -ec '
    . /work/deps/gen/bin/activate
    python skills/nv-generate-mr-brain/scripts/run_mr_brain.py default --output-dir /out/generation \
        --modality mri_t1_skull_stripped --random-seed "$SEED" --yes' > "$dest/generate.log" 2>&1
    scans=("$dest"/generation/*.nii.gz)
    [[ ${#scans[@]} == 1 && -s "${scans[0]}" ]] || exit 1
    touch "$dest/ready"
    echo "$brain finished $(date -Is)"
done
