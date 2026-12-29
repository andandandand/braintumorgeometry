"""Cross the original ten anonymous label maps with generated 1 mm host volumes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import ndimage as ndi

from .prepare import _anatomy


def place(labels, mask, start=None):
    """Minimize translation with intact containment and fixed 4 mm CA phase."""
    if (labels.ndim != 3 or labels.shape != mask.shape or mask.dtype != bool or
            labels.dtype != np.uint8 or not np.array_equal(np.unique(labels), [0, 1, 2, 3])):
        raise ValueError("Expected matched grids and the three original lesion labels")
    support = labels > 0
    if start is not None:
        if start.shape != mask.shape or not np.isfinite(start).all() or start.min() < 0:
            raise ValueError("Invalid initial density")
        support |= start > 0
    coords = np.array(np.nonzero(support))
    if mask[tuple(coords)].all():
        return labels, [0, 0, 0]
    if not mask.any():
        raise ValueError("No intact placement")
    # Search all lattice translations in order of squared distance. Bounding
    # boxes and a small set of probes accelerate rejection without excluding a fit.
    bounds = ndi.find_objects(mask.astype('u1'), max_label=1)[0]
    lo = np.array([s.start for s in bounds]) - coords.min(axis=1)
    hi = np.array([s.stop-1 for s in bounds]) - coords.max(axis=1)
    grid = np.meshgrid(*(np.arange(-(-l//4), h//4+1)*4 for l,h in zip(lo,hi)), indexing='ij')
    shifts = np.stack(grid, axis=-1).reshape(-1, 3)
    probes = coords[:, ::max(1,coords.shape[1]//64)]
    for i in np.argsort((shifts**2).sum(axis=1), kind='stable'):
        shift = shifts[i, :, None]
        if not mask[tuple(probes+shift)].all():
            continue
        moved = tuple(coords+shift)
        if mask[moved].all():
            result = np.zeros_like(labels)
            result[moved] = labels[tuple(coords)]
            return result, shifts[i].tolist()
    raise ValueError("No intact placement on the original CA lattice")


def fingerprint(a):
    indices = np.nonzero(a)
    trimmed = a[tuple(slice(q.min(), q.max()+1) for q in indices)]
    return trimmed.shape, hashlib.sha256(trimmed.tobytes()).digest()


def prepare(reference, generation, root):
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    with np.load(reference/"C01/case.npz") as base:
        baseline = {k:base[k] for k in ("brain", "mask", "diffusion")}
    hosts = [tuple(baseline.values())]
    paths = []
    for index in range(2, 11):
        path, = (generation/f"B{index:02d}"/"generation").glob("*.nii.gz")
        if f"seed{1233+index}_" not in path.name:
            raise ValueError("Unexpected generation seed")
        paths.append(path)
    grid = None
    for path in paths:
        image, mask, d, affine = _anatomy(path)
        if grid is None:
            grid = affine
        if image.shape != baseline["brain"].shape or not np.array_equal(grid, affine):
            raise ValueError("Grid changed")
        if any(np.array_equal(old, image) or np.array_equal(brain, mask) for old, brain, _ in hosts):
            raise ValueError("Duplicate synthetic host")
        hosts.append((image, mask, d))
    common = np.logical_and.reduce([m for _, m, _ in hosts])
    # Compute one position per lesion before any outcomes are available. The
    # intersection constrains placement only. Each solve uses its own full mask.
    seen, inputs = set(), []
    for n in range(1,11):
        case = f"C{n:02d}"
        with np.load(reference/case/"case.npz",allow_pickle=False) as src:
            labels, original = src["labels"], src["c0"]
            if float(src["spacing"]) != 1 or any(not np.array_equal(src[k],v) for k,v in baseline.items()):
                raise ValueError("Unmatched original inputs")
        identity = fingerprint(labels)
        if identity in seen:
            raise ValueError("Repeated input lesion")
        seen.add(identity)
        a, shift = place(labels, common, original)
        start = np.roll(original, shift, axis=(0,1,2))
        if (fingerprint(a) != identity or a[~common].any() or start[~common].any()
                or fingerprint(start) != fingerprint(original)):
            raise ValueError("Transplant lost geometry or density")
        inputs.append((case, a, start, shift))
        print(case, shift,flush=True)
    for index,(image,mask,d) in enumerate(hosts,1):
        host = root/f"B{index:02d}"
        audit = []
        for case, a, start, shift in inputs:
            folder = host/case
            folder.mkdir(mode=0o700,parents=True,exist_ok=True)
            if (folder/"comparison.npz").exists():
                raise ValueError("Refusing to overwrite a solved pairing")
            with NamedTemporaryFile(dir=folder, delete=False) as f:
                np.savez_compressed(f, brain=image, mask=mask, diffusion=d, c0=start, labels=a,
                                    spacing=np.float32(1))
            Path(f.name).replace(folder/"case.npz")
            qc = dict(brain=host.name, case=case, coverage=1, shift_zyx_mm=shift,
                      distance_mm=float(np.linalg.norm(shift)), label_voxels=np.bincount(a.ravel())[1:].tolist(),
                      active_ml=int((start>=.20).sum())/1000, initial_integral_ml=float(start.sum(dtype='f8')/1000),
                      mean_lesion_d=float(d[a>0].mean(dtype='f8')))
            (folder/"case.qc.json").write_text(json.dumps(qc, indent=2))
            audit.append(qc)
        report = dict(brain=host.name, generation_seed=1233+index, support_ml=mask.sum().item()/1000,
                      common_support_ml=int(common.sum())/1000, cases=audit)
        (host/"placements.json").write_text(json.dumps(report,indent=2))
        print(host.name, "ready",flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "generation", "root"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    prepare(args.reference,args.generation,args.root)
