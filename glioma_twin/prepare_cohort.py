"""Reproduce the pilot placement, then take ten new, distinct training lesions."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from .prepare import _candidate, _initial_density, _manifest, _place, _read


def select(root, mask, pilot, count):
    """Manifest enforces unique subjects. Also reject repeated lesion shapes."""
    records = _manifest(root, "train")
    seen = set()
    for i in np.random.default_rng(2027).permutation(len(records)):
        candidate = _candidate(*_read(root, records[i]["seg"]))
        if candidate is None:
            continue
        patch = candidate[0]
        key = patch.shape, patch.tobytes()
        if key in seen:
            continue
        placed = _place(mask, *candidate)
        if placed is None:
            continue
        if not seen and not np.array_equal(placed[0], pilot):
            raise ValueError("First eligible placement does not reproduce pilot")
        seen.add(key)
        if len(seen) == 1:
            continue
        yield placed
        if len(seen) == count + 1:
            return
    raise ValueError("Insufficient distinct eligible training lesions")


def prepare(pilot, root, out):
    with np.load(pilot, allow_pickle=False) as archive:
        base = {k: archive[k] for k in ("brain", "mask", "diffusion", "spacing")}
        original = archive["labels"]
    mask = base["mask"]
    if base["spacing"] != 1 or mask.dtype != bool or mask.shape != original.shape:
        raise ValueError("Expected the original 1 mm pilot grid")
    cases = list(select(root.resolve(), mask, original, 10))
    for index, (labels, shift) in enumerate(cases, 1):
        case = out / f"C{index:02d}"
        case.mkdir(mode=0o700, parents=True, exist_ok=False)
        if np.any(labels[~mask]):
            raise ValueError("Lesion crosses the synthetic support")
        np.savez_compressed(case / "case.npz", **base, labels=labels,
                            c0=_initial_density(labels, mask))
        qc = dict(private=True, split="train", coverage=1, translation_zyx_mm=shift,
                  label_voxels_123=np.bincount(labels.ravel())[1:].tolist())
        (case / "case.qc.json").write_text(json.dumps(qc, indent=2))
        print(case.name, "prepared", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "brats", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    prepare(args.pilot, args.brats, args.out)
