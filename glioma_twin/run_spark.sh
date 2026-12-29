#!/usr/bin/env bash
# Run on a DGX Spark. Only the offline annotation step mounts BraTS.
set -euo pipefail
umask 077
: "${BRATS_DIR:?set BRATS_DIR to the locked training-input view}"
view=$(cd "$BRATS_DIR" && pwd -P)
for name in test.json training.zip splits; do
    if [[ -e "$view/$name" ]]; then echo "Mount only training-input" >&2; exit 1; fi
done
[[ -f "$view/train.json" && -f "$view/validation.json" ]] || {
    echo "Missing training-input manifests" >&2; exit 1;
}
root=$(cd "$(dirname "$0")/.." && pwd -P)
job=$(mktemp -d "${RUN_PARENT:-$HOME}/glioma-twin.XXXXXXXX")
cd "$job"
job=$PWD
echo "Private run: $job"
mkdir -p src/{glioma_twin,glioma_inverse} out/omniverse
cp "$root"/glioma_twin/*.py "$root"/glioma_twin/run_spark.sh src/glioma_twin/
cp "$root/glioma_inverse/brats_masks.py" src/glioma_inverse/
sha256sum src/*/*.py src/glioma_twin/run_spark.sh > source.sha256
image=$(docker image inspect --format '{{.Id}}' nvcr.io/nvidia/pytorch:25.11-py3)
echo "$image" > image.txt
uv=${UV:-uv}
gen=da438fec6484cdb6f421f8c7051d954ebefff730
skill=6082b69f5fc93f713e7a5a59f6a54708e34bb82d
base=(docker run --rm --pull=never --gpus all --user "$(id -u):$(id -g)"
      --cap-drop ALL --security-opt=no-new-privileges -e HOME=/tmp
      -e OMP_NUM_THREADS=4 -e PYTHONDONTWRITEBYTECODE=1)
# A host venv for Omniverse, a container venv for MONAI and the GB10 PyTorch build.
# Point TWIN_RUNTIME at a previously created private job to reuse its installations.
runtime=${TWIN_RUNTIME:-$job}
runtime=$(cd "$runtime" && pwd -P)
if [[ "$runtime" == "$job" ]]; then
    git init -q NV-Generate-CTMR
    git -C NV-Generate-CTMR fetch --depth=1 https://github.com/NVIDIA-Medtech/NV-Generate-CTMR.git "$gen"
    git -C NV-Generate-CTMR checkout -q --detach FETCH_HEAD
    mkdir -p nv-generate-mr-brain/scripts NV-Generate-CTMR/models deps
    curl -fsSL --retry 3 "https://raw.githubusercontent.com/NVIDIA/skills/$skill/skills/nv-generate-mr-brain/scripts/run_mr_brain.py" \
        -o nv-generate-mr-brain/scripts/run_mr_brain.py
    curl -fsSL --retry 3 https://huggingface.co/nvidia/NV-Generate-CT/resolve/75ac080fb1083c403793563477724c038e7d430c/models/autoencoder_v1.pt \
        -o NV-Generate-CTMR/models/autoencoder_v1.pt
    curl -fsSL --retry 3 https://huggingface.co/nvidia/NV-Generate-MR-Brain/resolve/ef9759bf221265b2704569cdeeac20bbf03b62ee/models/diff_unet_3d_rflow-mr-brain_v1.pt \
        -o NV-Generate-CTMR/models/diff_unet_3d_rflow-mr-brain_v1.pt
    "${base[@]}" -v "$job/deps:/work/deps" -v "$job/NV-Generate-CTMR:/work/NV-Generate-CTMR:ro" \
        --entrypoint bash "$image" -ec '
        python -m venv --system-site-packages /work/deps/gen
        . /work/deps/gen/bin/activate
        python -m pip install --no-cache-dir -r /work/NV-Generate-CTMR/requirements.txt \
          monai==1.5.2 nibabel==5.5.0 scikit-image==0.25.2 termcolor'
    "$uv" venv --python 3.12 renderenv
    "$uv" pip install --python renderenv/bin/python ovrtx==0.7.0.1794596436 ovstage==0.4.0.1794520352 \
        usd-core==26.11 numpy==2.6.0 scikit-image==0.26.0 matplotlib==3.11.2 scipy==1.18.1 \
        pillow==13.0.0 nibabel==5.5.0 pytest
fi
(
    cd "$runtime"
    test "$(git -C NV-Generate-CTMR rev-parse HEAD)" = "$gen"
    sha256sum -c - <<'HASH'
04501d61d96cf14a323dadaec7d8dafa73ad7534515bef38f18a08b9aedb1be9  nv-generate-mr-brain/scripts/run_mr_brain.py
1f8a7a056d0ebc00486edc43c26768bf1c12eaa6df9dd172e34598003be95eb3  NV-Generate-CTMR/models/autoencoder_v1.pt
90c4a015879d4f2caa3f398ea85a7e14af208ad5404bd62d54b4b59327c73b36  NV-Generate-CTMR/models/diff_unet_3d_rflow-mr-brain_v1.pt
HASH
)
offline=("${base[@]}" --network none --read-only --tmpfs /tmp:rw,size=2g --shm-size=2g
         -v "$runtime/deps:/work/deps:ro" -v "$job/out:/out")
"${offline[@]}" -v "$runtime/NV-Generate-CTMR:/work/NV-Generate-CTMR:ro" \
    -v "$runtime/nv-generate-mr-brain:/work/skills/nv-generate-mr-brain:ro" \
    -w /work -e NV_GENERATE_ROOT=/work/NV-Generate-CTMR --entrypoint bash "$image" -ec '
    . /work/deps/gen/bin/activate
    python skills/nv-generate-mr-brain/scripts/run_mr_brain.py default --output-dir /out/generation \
        --modality mri_t1_skull_stripped --random-seed 1234 --yes' > generate.log 2>&1
brains=(out/generation/*.nii.gz)
[[ ${#brains[@]} == 1 && -s "${brains[0]}" ]] || { echo "Check generate.log" >&2; exit 1; }
solve=("${offline[@]}" -e OPENBLAS_NUM_THREADS=1 -w /work/src -v "$job/src:/work/src:ro"
       --entrypoint /work/deps/gen/bin/python)
"${solve[@]}" "$image" -m pytest -p no:cacheprovider -q glioma_twin/test_{prepare,growth}.py
"${solve[@]}" -v "$view:/input:ro" "$image" -m glioma_twin.prepare \
    --brain "/${brains[0]}" --brats /input --out /out/case.npz
"${solve[@]}" "$image" -m glioma_twin.growth --input /out/case.npz --out /out/comparison.npz \
    --device cuda --ensemble 8 --seed 42
py="$runtime/renderenv/bin/python"
export XDG_CACHE_HOME="$runtime/render-cache"
mkdir -p "$XDG_CACHE_HOME"
(
    cd src
    "$py" -m pytest -q glioma_twin/test_{scene,runner,verify,render}.py
)
"$py" src/glioma_twin/verify.py --case out/case.npz --run out/comparison.npz --out out/checks.json
"$py" src/glioma_twin/scene.py --input out/comparison.npz --out out/omniverse/scene.usdc
"$py" -u src/glioma_twin/render.py --scene out/omniverse/scene.usdc --out out/frames --passes 16 > rtx.log 2>&1
echo "Private Omniverse stage: $job/out/omniverse/scene.usdc"
if command -v ffmpeg >/dev/null; then
    ffmpeg -nostdin -loglevel error -framerate 1/2 -pattern_type glob -i 'out/frames/day-*.png' \
        -vf 'fps=24,format=yuv420p' -c:v libx264 -crf 15 -movflags +faststart out/comparison.mp4
fi
