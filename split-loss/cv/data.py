"""Private, scan-local preprocessing and patient-disjoint fold generation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json

import numpy as np

ROOT = Path("/out")
CACHE = ROOT / "cache"


def folds():
    order = np.random.default_rng(2027).permutation(20).tolist()
    return [(sorted(set(order) - set(order[j:j+4])), sorted(order[j:j+4]))
            for j in range(0, 20, 4)]


def reduce_volume(a, *, label=False):
    b = np.pad(a, [(0, n % 2) for n in a.shape])
    if label:
        return b[1::2, 1::2, 1::2]
    z, y, x = b.shape
    return b.reshape(z//2, 2, y//2, 2, x//2, 2).mean((1, 3, 5), dtype=np.float32)


def restore(p, native):
    import torch.nn.functional as F
    up = F.interpolate(p[None, None].float(), scale_factor=2, mode="trilinear",
                       align_corners=False)
    return up[0, 0, :native[0], :native[1], :native[2]]


def prepare(pair):
    import nibabel as nib
    i, case = pair
    mods = {f["modality"]: f for f in case["files"]}
    images = []
    affine = None
    for name in ("t1n", "t1c", "t2w", "t2f", "seg"):
        record = mods[name]
        path = Path("/input") / record["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Hash mismatch in scan {i}")
        im = nib.load(path)
        if affine is None:
            affine = im.affine
        if not (im.shape == (240, 240, 155) and np.allclose(im.affine, affine)
                and np.allclose(im.header.get_zooms(), 1)):
            raise ValueError(f"Unexpected image grid in scan {i}")
        a = np.asarray(im.dataobj, dtype=np.float32).transpose(2, 1, 0).copy()
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite scan")
        if name != "seg":
            brain = a != 0
            v = a[brain]
            if not v.size or v.std() == 0:
                raise ValueError("Degenerate scan")
            a[brain] = np.clip((v - v.mean()) / v.std(), -5, 5)
            images.append(reduce_volume(a))
        else:
            native = a > 0
            target = reduce_volume(native, label=True)
            if not target.any():
                raise ValueError("Empty reference")
            np.save(CACHE / f"{i:02d}_native.npy", native)
            np.save(CACHE / f"{i:02d}_target.npy", target)
    np.save(CACHE / f"{i:02d}_image.npy", np.stack(images).astype(np.float16))
    return i


def main():
    raw = Path("/input/manifest.json").read_bytes()
    records = json.loads(raw)["cases"]
    subjects = [r["case_id"].rsplit("-", 1)[0] for r in records]
    if len(subjects) != 20 or len(set(subjects)) != 20 or len({
            f["sha256"] for r in records for f in r["files"]}) != 100:
        raise ValueError("Expected 20 independent subjects and 100 distinct files")
    CACHE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        for i in pool.map(prepare, enumerate(records)):
            print("Verified", i+1, "of 20")
    audit = dict(manifest_sha256=hashlib.sha256(raw).hexdigest(),
                 split_sha256=hashlib.sha256(json.dumps([subjects, folds()]).encode()).hexdigest(),
                 folds=folds(), cases=20, files=100)
    (ROOT / "audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
