"""Private BraTS 2023 GLI masks from the verified, read-only training-input view.

The simulation grid is ZYX, 64³ cells at 3 mm. Outputs contain no identifiers
but are still private medical images. Do not publish or log individual fields.
"""
from dataclasses import dataclass
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
import re

import numpy as np


SHAPE = (240, 240, 155)  # Native NIfTI XYZ, 1 mm isotropic.
SIZE = 64
SPACING_MM = 3
MRI = ("t1n", "t1c", "t2w", "t2f")


@dataclass(frozen=True, repr=False)
class Masks:
    tc: np.ndarray
    wt: np.ndarray
    truncated: bool
    brain_fraction: np.ndarray | None = None

    @property
    def brain(self):
        """Conservative skull-stripped MRI support, including partially filled cells."""
        return None if self.brain_fraction is None else self.brain_fraction > 0


def _pool(binary):
    """Fixed central crop in XY, pad Z by 18/19 mm, then average 3³ blocks."""
    side = SIZE * SPACING_MM
    cube = np.zeros((side,)*3, bool)
    src, dst = [], []
    for n in binary.shape:
        width = min(n, side)
        i, j = (n - width)//2, (side - width)//2
        src.append(slice(i, i + width))
        dst.append(slice(j, j + width))
    cube[tuple(dst)] = binary[tuple(src)]
    lost = np.count_nonzero(cube) != np.count_nonzero(binary)
    return cube.reshape((SIZE, SPACING_MM)*3).mean((1, 3, 5), dtype=np.float32), lost


def preprocess(seg_zyx, support_zyx=None):
    """Pool tumor core (1, 3), whole tumor (1, 2, 3), and optional MRI support.

    A truncated case lost one or more tumor voxels to the fixed crop. Callers
    can count and exclude it without silently changing the sampling sequence.
    """
    a = np.asarray(seg_zyx)
    if (a.shape != SHAPE[::-1] or not (0 <= a.min() and 0 < a.max() <= 3)
            or not np.array_equal(a, a.astype(np.uint8))):
        raise ValueError("Invalid native BraTS annotation")
    tc, _ = _pool((a == 1) | (a == 3))
    wt, lost = _pool(a > 0)
    brain = None
    if support_zyx is not None:
        if support_zyx.shape != a.shape or support_zyx.dtype != np.bool_:
            raise ValueError("Invalid native MRI support")
        brain, _ = _pool(support_zyx)
    return Masks(tc, wt, lost, brain)


def _manifest(root, split):
    if split not in ("train", "validation"):
        raise ValueError("Only training and validation are permitted")
    path = root / f"{split}.json"
    if path.is_symlink() or any((root / p).exists() for p in ("test.json", "splits", "training.zip")):
        raise ValueError("Mount only the verified training-input view")
    try:
        doc = json.loads(path.read_bytes())
        if doc["split"] != split or doc["seed"] != 2027 or not doc["cases"]:
            raise ValueError
        subjects, records = set(), []
        for row in doc["cases"]:
            match = re.fullmatch(r"(BraTS-GLI-[0-9]+)-[0-9]{3}", row["case_id"])
            if (not match or match[1] in subjects or row.get("errors")
                    or row.get("subject_id", match[1]) != match[1]):
                raise ValueError
            subjects.add(match[1])
            files = {f["modality"]: f for f in row["files"]}
            if len(row["files"]) != 5 or set(files) != {*MRI, "seg"}:
                raise ValueError
            records.append(files)
        return records
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        raise ValueError("Invalid or unavailable locked split manifest") from None


def _read(root, rec, reference=None):
    import nibabel as nib

    try:
        rel = Path(rec["path"])
        if (len(rel.parts) != 3 or rel.parts[0] != "images" or ".." in rel.parts
                or not rel.name.endswith(".nii.gz") or (root / rel).resolve() != root / rel):
            raise ValueError
        blob = (root / rel).read_bytes()
        if hashlib.sha256(blob).hexdigest() != rec["sha256"]:
            raise ValueError
        im = nib.Nifti1Image.from_bytes(gzip.decompress(blob))
        grid = im.affine
        a = np.asarray(im.dataobj, dtype=np.float32).transpose(2, 1, 0)
    except Exception:
        # Library and I/O errors can include a private path or header contents.
        raise ValueError("Invalid NIfTI file, path, or checksum") from None
    if (im.shape != SHAPE or not np.isfinite(grid).all() or not np.isfinite(a).all()
            or not np.allclose(im.header.get_zooms(), 1, rtol=0, atol=1e-5)
            or not np.allclose(grid[:3, :3].T @ grid[:3, :3], np.eye(3), rtol=0, atol=1e-5)):
        raise ValueError("Expected finite values on the native 1 mm grid")
    if reference is not None:
        corners = np.array([(*v, 1) for v in product(*[(0, n-1) for n in SHAPE])])
        delta = (corners @ (grid - reference).T)[:, :3]
        if np.max(np.linalg.norm(delta, axis=1)) > 0.01:
            raise ValueError("Mismatched MRI and segmentation grids")
    return a, grid


def iter_masks(root, split="train", limit=None, seed=2027, *, include_brain=False):
    """Yield anonymous masks in a seeded permutation of one locked split.

    Limit is applied before checking truncation. By default only segmentation
    files are opened. Enable include_brain to also pool the union of nonzero
    voxels across the four MRI channels as a simulation domain.
    """
    if limit is not None and (not isinstance(limit, (int, np.integer)) or limit < 0):
        raise ValueError("Expected a nonnegative case limit")
    root = Path(root).resolve()
    records = _manifest(root, split)
    for i in np.random.default_rng(seed).permutation(len(records))[:limit]:
        files = records[i]
        seg, grid = _read(root, files["seg"])
        support = None
        if include_brain:
            support = np.zeros(seg.shape, bool)
            for name in MRI:
                a, _ = _read(root, files[name], grid)
                mask = a != 0
                values = a[mask]
                if not values.size or values.min() == values.max():
                    raise ValueError("Missing or constant MRI channel")
                support |= mask
                del a, mask, values
        yield preprocess(seg, support)
