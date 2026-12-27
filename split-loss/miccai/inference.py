"""Two independent native-grid inference jobs, one without any reference files."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from miccai import data, model, train


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def evaluate(stage, output):
    train.seed_all(train.SEED)
    root = Path("/input")
    cohort = data.Cohort(root)
    with_reference = stage == "inference"
    if not with_reference:
        paths = {root / f["path"] for group in cohort.files for f in group.values()}
        present = {p for p in root.rglob("*") if p.is_file()}
        if (len(paths) != 80 or any("seg" in row for row in cohort.files)
                or present != paths | {root / "manifest.json"}):
            raise ValueError("Mask-free input contract violated")
    if not os.statvfs(root).f_flag & os.ST_RDONLY:
        raise ValueError("Read-only input required")
    state = train.read(Path("/model/state.pt"))
    if state["config"]["code"] != train.code_hash() or state["config"]["augment"]:
        raise ValueError("Expected the pipeline's fixed-batch checkpoint")
    net = model.UNet().to("cuda", memory_format=torch.channels_last_3d)
    net.load_state_dict(state["model"])
    net.eval()
    signatures = []
    scores = []
    for i in range(len(cohort)):
        scan = cohort.get(i, labels=False)
        p = model.infer(net, scan.image.cuda()).cpu()
        pred = p >= .50
        native = data.to_native(pred, scan.affine)
        if (native.shape != data.SHAPE or not np.array_equal(native.affine, scan.affine)
                or not np.array_equal(np.asarray(native.dataobj).transpose(2, 1, 0), pred.numpy())):
            raise ValueError("Prediction changed grid")
        signatures.append(dict(prob=digest(p.numpy()), mask=digest(native.dataobj),
                               affine=digest(native.affine)))
        if with_reference:
            # First read of a reference occurs after reconstruction and hashing.
            y = cohort.get(i).label
            scores.append(train.dice(p[None, None], y[None]).item())
        if (i + 1) % 5 == 0:
            print("Reconstructed", i + 1, "of", len(cohort), flush=True)
    train.record(output / "signatures.json", signatures)
    metrics = dict(reconstructed=len(cohort), native_voxels=int(np.prod(data.SHAPE)))
    if scores:
        metrics["development_dice"] = float(np.mean(scores))
    return dict(params=dict(window_batch=2, overlap=.5, threshold=.5),
                metrics=metrics, history=[])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("inference", "images_only"))
    stage = cli.parse_args().stage
    folder = Path("/out") / stage
    train.run(stage, folder, lambda: evaluate(stage, folder))
