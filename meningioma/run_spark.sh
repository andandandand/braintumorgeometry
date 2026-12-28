#!/usr/bin/env bash
# DGX Spark with Docker, NVIDIA Container Toolkit, uv and the cached NGC image.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
job=$(mktemp -d "${RUN_PARENT:-$HOME}/meningioma-fno.XXXXXXXX")
echo "Workspace $job"
mkdir "$job/src" "$job/out"
cp simulate.py cases.py spark_fno.py spark_replay.py "$job/src/"
cd "$job"
image=$(docker image inspect --format '{{.Id}}' nvcr.io/nvidia/pytorch:25.11-py3)
echo "$image" > image.txt
uv="${UV:-uv}"
# Use the CUDA PyTorch shipped in the image. Only add the wheels needed by FNO.
install_args=(pip install --only-binary=:all: --python-version 3.12 --target "$job/deps")
"$uv" "${install_args[@]}" --no-deps nvidia-physicsnemo==1.3.0 timm==1.0.22 \
    treelib==1.8.0 safetensors==0.8.0
"$uv" "${install_args[@]}" s3fs==2025.10.0 huggingface-hub==0.36.2
for stage in cases spark_fno spark_replay; do
    target=/out
    if [[ "$stage" == cases ]]; then target=/out/pairs.npz; fi
    docker run --rm --pull=never --gpus all --network none --read-only \
        --tmpfs /tmp:rw,size=2g --user "$(id -u):$(id -g)" --cap-drop ALL \
        --security-opt=no-new-privileges -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
        -e OMP_NUM_THREADS=3 -e OPENBLAS_NUM_THREADS=1 -e PYTHONPATH=/deps \
        -e CUBLAS_WORKSPACE_CONFIG=:4096:8 -v "$job/deps:/deps:ro" \
        -v "$job/src:/work:ro" -v "$job/out:/out" -w /work \
        --entrypoint python "$image" -u "$stage.py" "$target" 2>&1 | tee "$stage.log"
done
