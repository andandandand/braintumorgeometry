"""Private 1 mm BraTS inputs and a replayable, step-indexed training stream."""
from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch


MRI = ("t1n", "t1c", "t2w", "t2f")
SHAPE = (240, 240, 155)
DEVELOPMENT_SIZE = 20


@dataclass(frozen=True)
class Scan:
    image: torch.Tensor       # CZYX
    label: torch.Tensor | None  # 1ZYX
    affine: np.ndarray        # XYZ voxel to physical coordinates
    brain: torch.Tensor       # ZYX raw nonzero support


def to_native(volume_zyx, affine):
    """Undo the tensor axis permutation without resampling or changing the affine."""
    import nibabel as nib

    if volume_zyx.ndim != 3:
        raise ValueError("Expected one ZYX field")
    dtype = torch.uint8 if volume_zyx.dtype == torch.bool else torch.float32
    xyz = volume_zyx.detach().to(device="cpu", dtype=dtype).numpy().transpose(2, 1, 0)
    return nib.Nifti1Image(xyz, affine)


def _read(root, rec, reference=None):
    """Check the compressed bytes and decode exactly those bytes in memory."""
    import nibabel as nib

    rel = Path(rec["path"])
    path = root / rel
    if (rel.is_absolute() or ".." in rel.parts or not path.name.endswith(".nii.gz")
            or not path.resolve().is_relative_to(root)):
        raise ValueError("Unsafe MRI path")
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != rec["sha256"]:
        raise ValueError("NIfTI checksum mismatch")
    im = nib.Nifti1Image.from_bytes(gzip.decompress(blob))
    if (im.shape != SHAPE or not np.isfinite(im.affine).all()
            or not np.allclose(im.header.get_zooms(), 1, rtol=0, atol=1e-5)
            or not np.allclose(im.affine[:3, :3].T @ im.affine[:3, :3],
                               np.eye(3), rtol=0, atol=1e-5)):
        raise ValueError("Expected the native 1 mm image grid")
    if reference is not None:
        corners = np.array([(*v, 1) for v in product(*[(0, n-1) for n in SHAPE])])
        delta = (corners @ (im.affine - reference).T)[:, :3]
        if np.max(np.linalg.norm(delta, axis=1)) > 0.01:
            raise ValueError("Mismatched MRI grids")
    a = np.asarray(im.dataobj, dtype=np.float32).transpose(2, 1, 0)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite NIfTI")
    return a, im.affine


class Cohort:
    """Load only the pilot or a restricted training view. Cache images and masks separately."""

    def __init__(self, root, split="development", cache_size=3):
        self.root = Path(root).resolve()
        self.split = split
        if split not in ("development", "train", "validation"):
            raise ValueError("Unsupported cohort")
        if any((self.root / p).exists() for p in ("test.json", "splits", "training.zip")):
            raise ValueError("Mount only the development cohort or the training view")
        manifest = self.root / ("manifest.json" if split == "development" else f"{split}.json")
        if manifest.is_symlink() or cache_size < 0:
            raise ValueError("Invalid manifest or cache configuration")
        raw = manifest.read_bytes()
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        doc = json.loads(raw)
        rows = doc["cases"]
        if split == "development":
            if len(rows) != DEVELOPMENT_SIZE or doc.get("split") in ("test", "validation"):
                raise ValueError("Expected the development cohort")
        elif doc.get("split") != split or not rows:
            raise ValueError("Unexpected split header")

        self.files = []
        subjects = set()
        for row in rows:
            subject = row["case_id"].rsplit("-", 1)[0]
            if subject in subjects or row.get("subject_id", subject) != subject or row.get("errors"):
                raise ValueError("Duplicate subject or ineligible scan")
            subjects.add(subject)
            records = {r["modality"]: r for r in row["files"]}
            if (len(records) != len(row["files"])
                    or set(records) not in (set(MRI), {*MRI, "seg"})):
                raise ValueError("Unexpected modality set")
            self.files.append(records)
        self._images = lru_cache(maxsize=cache_size)(self._load_images)
        self._labels = lru_cache(maxsize=cache_size)(self._load_label)

    def __len__(self):
        return len(self.files)

    def _load_images(self, index):
        images = np.zeros((4, *SHAPE[::-1]), np.float32)
        brain = np.zeros(SHAPE[::-1], bool)
        affine = None
        for i, mod in enumerate(MRI):
            a, grid = _read(self.root, self.files[index][mod], affine)
            if affine is None:
                affine = grid
            mask = a != 0
            values = a[mask]
            if not values.size or values.min() == values.max():
                raise ValueError("Missing or constant MRI channel")
            brain |= mask
            images[i, mask] = (values - values.mean(dtype=np.float64)) / values.std(dtype=np.float64)
        return torch.from_numpy(images), affine, torch.from_numpy(brain)

    def _load_label(self, index):
        if "seg" not in self.files[index]:
            raise ValueError("Reference unavailable")
        _, affine, _ = self._images(index)
        a, _ = _read(self.root, self.files[index]["seg"], affine)
        if not np.isin(a, (0, 1, 2, 3)).all() or not a.any():
            raise ValueError("Invalid whole-tumor annotation")
        return torch.from_numpy((a > 0).astype(np.float32))[None]

    def get(self, index, *, labels=True):
        if not 0 <= index < len(self):
            raise IndexError("Scan outside cohort")
        x, affine, brain = self._images(index)
        y = self._labels(index) if labels else None
        return Scan(x, y, affine, brain)


def batch(cohort, seed, step, *, patch=96, augment=True):
    """Two distinct subjects per update. Keep the returned crop trace private."""
    if cohort.split not in ("train", "development"):
        raise ValueError("Label-guided sampling is training-only")
    if patch <= 0 or patch > min(SHAPE) or step < 0:
        raise ValueError("Invalid patch size or step")
    rng = np.random.default_rng([seed, step])
    subjects = rng.choice(len(cohort), size=2, replace=False).tolist()
    images, targets, trace = [], [], []
    for i, index in enumerate(subjects):
        scan = cohort.get(index)
        support = scan.label[0] if i == 0 else scan.brain
        flat = rng.choice(np.flatnonzero(support.numpy()))
        center = [int(v) for v in np.unravel_index(flat, support.shape)]
        origin = [max(0, min(c - patch // 2, n - patch)) for c, n in zip(center, support.shape)]
        box = (slice(None),) + tuple(slice(o, o + patch) for o in origin)
        # Draw even for unaugmented batches, preserving the second patch's center.
        flips = [dim for dim in (1, 2, 3) if rng.integers(2)]
        rotation = int(rng.integers(4))
        if not augment:
            flips, rotation = [], 0
        for volume, dest in ((scan.image, images), (scan.label, targets)):
            field = volume[box]
            if flips:
                field = field.flip(flips)
            if rotation:
                field = field.rot90(rotation, (2, 3))
            dest.append(field)
        trace.append(dict(index=index, center=center, origin=origin, flips=flips, rotation=rotation))
    return torch.stack(images), torch.stack(targets), trace
