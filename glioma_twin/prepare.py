"""Transplant one verified training annotation into a generated skull-stripped T1.

The output is private and retains real tumour geometry. This is a composite
research phantom, with illustrative intensity-based tissue and viability priors.
XYZ axes increase toward R, A, S. Arrays are stored in ZYX order at 1 mm.
"""
import argparse
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import nibabel as nib
from nibabel.processing import resample_to_output
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

if __package__ in (None, ""):  # Also support python glioma_twin/prepare.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glioma_inverse.brats_masks import _manifest, _read


def _anatomy(path):
    im = nib.squeeze_image(nib.load(path))
    if len(im.shape) != 3 or im.header.get_xyzt_units()[0] not in ("unknown", "mm"):
        raise ValueError("Expected a single 3D T1 with millimeter coordinates")
    values = im.get_fdata(dtype=np.float32)
    if not np.isfinite(values).all() or not np.isfinite(im.affine).all():
        raise ValueError("Nonfinite T1 data or geometry")
    # Linear interpolation of float intensities, even when stored as integers.
    canonical = resample_to_output(nib.Nifti1Image(values, im.affine), 1.0, order=1)
    a = np.ascontiguousarray(canonical.get_fdata(dtype=np.float32).T)
    # Estimate the background from the eight corners, allowing a noisy pedestal.
    corners = np.ix_(*(np.r_[:n//10, n-n//10:n] for n in a.shape))
    background, noise = np.percentile(a[corners], [50, 99.5])
    bright = np.percentile(a, 99.8)
    if bright <= noise:
        raise ValueError("Insufficient T1 foreground contrast")
    threshold = max(noise, background + 0.12 * (bright - background))
    foreground = ndi.binary_opening(a > threshold)
    components, n = ndi.label(foreground)
    if not n:
        raise ValueError("No brain foreground")
    mask = components == 1 + np.argmax(np.bincount(components.ravel())[1:])
    del components
    mask = ndi.binary_fill_holes(ndi.binary_closing(mask, iterations=2))
    if mask.sum() < 12_000 or mask.mean() > 0.85:
        raise ValueError("Implausible brain support")
    white = np.percentile(a[mask], 99.5)
    a -= np.float32(background)
    a /= np.float32(white - background)
    np.clip(a, 0, 1, out=a)
    a[~mask] = 0
    # Dark enclosed regions remain in this coarse domain. They are not a
    # validated CSF segmentation. Favor higher diffusivity in bright tissue.
    low, high = np.percentile(a[mask], [35, 75]).astype(np.float32)
    if high <= low:
        raise ValueError("Insufficient T1 tissue contrast")
    diffusion = 0.03 + 0.09 * np.clip((a - low) / (high - low), 0, 1)
    diffusion[~mask] = 0
    return a, mask, diffusion, canonical.affine


def _candidate(seg, affine):
    if seg.min() < 0 or seg.max() > 3 or not np.array_equal(seg, seg.astype(np.uint8)):
        raise ValueError("Invalid training annotation")
    volume = np.count_nonzero(seg)
    if not 12_000 <= volume <= 55_000:
        return None
    # Flip or permute native 1 mm axes only. Never resize the lesion.
    im = nib.as_closest_canonical(nib.Nifti1Image(seg.T, affine))
    if not np.allclose(im.affine[:3, :3], np.eye(3), atol=1e-5, rtol=0):
        return None
    a = np.asarray(im.dataobj, dtype=np.uint8).T
    bounds = ndi.find_objects(a > 0, max_label=1)[0]
    if any(s.start == 0 or s.stop == n for s, n in zip(bounds, a.shape)):
        return None
    patch = a[bounds].copy()
    if np.bincount(patch.ravel(), minlength=4)[1:].min() < 100:
        return None
    if ndi.label(patch > 0, structure=np.ones((3, 3, 3), bool))[1] != 1:
        return None
    return patch, np.array([s.start for s in bounds]), np.array(a.shape)


def _place(mask, patch, origin, source_shape):
    """Find a complete integer translation close to the original relative site."""
    size = np.array(patch.shape)
    if np.any(size > mask.shape):
        return None
    desired = (origin + size / 2) / source_shape * mask.shape - size / 2
    occupied = patch > 0
    # All valid translations at once. A half-voxel tolerance absorbs FFT
    # roundoff only. Recheck exact containment before copying any labels.
    overlaps = fftconvolve(mask.astype("f4"), occupied[::-1, ::-1, ::-1].astype("f4"),
                           mode="valid")
    starts = np.argwhere(overlaps > occupied.sum() - 0.5)
    if not len(starts):
        return None
    offset = starts[np.argmin(np.sum((starts - desired)**2, axis=1))]
    box = tuple(slice(i, i + n) for i, n in zip(offset, size))
    if not mask[box][occupied].all():
        raise ValueError("Incomplete tumour placement")
    labels = np.zeros(mask.shape, np.uint8)
    labels[box] = patch
    return labels, (offset - origin).tolist()


def _transplant(root, mask):
    records = _manifest(root, "train")
    for i in np.random.default_rng(2027).permutation(len(records)):
        candidate = _candidate(*_read(root, records[i]["seg"]))
        if candidate is not None:
            result = _place(mask, *candidate)
            if result is not None:
                return result
    raise ValueError("No intact moderate training lesion fits the generated brain")


def _initial_density(labels, mask):
    # One mutually exclusive prior per voxel, then soft interfaces and a short
    # tail outside the annotation. Label 1 is necrosis, 2 edema and 3 enhancing.
    prior = np.array([0, 0.025, 0.18, 0.80], dtype=np.float32)[labels]
    c0 = ndi.gaussian_filter(prior, sigma=1.25, mode="constant")
    c0[labels == 1] = 0.025
    c0[~mask] = 0
    return c0


def prepare(brain, brats, out):
    out = Path(out)
    if out.suffix != ".npz":
        raise ValueError("Expected an .npz output")
    image, mask, diffusion, affine = _anatomy(brain)
    labels, shift = _transplant(Path(brats).resolve(), mask)
    c0 = _initial_density(labels, mask)
    qc = dict(private=True, split="train", coverage=float(mask[labels > 0].mean()),
              shape_zyx=list(mask.shape), affine_xyz_to_ras_mm=affine.tolist(),
              translation_zyx_mm=shift, brain_ml=int(mask.sum()) / 1000,
              label_voxels_123=np.bincount(labels.ravel())[1:].tolist(),
              description="Generated T1 with translated real labels and illustrative priors")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Keep both the volume and its QC owner-only, even with a permissive umask.
    with NamedTemporaryFile(dir=out.parent, delete=False) as archive:
        np.savez_compressed(archive, brain=image, mask=mask, diffusion=diffusion,
                            c0=c0, labels=labels, spacing=np.float32(1))
    Path(archive.name).replace(out)
    with NamedTemporaryFile("w", dir=out.parent, delete=False) as sidecar:
        json.dump(qc, sidecar, indent=2)
    Path(sidecar.name).replace(out.with_suffix(".qc.json"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brain", type=Path, required=True)
    parser.add_argument("--brats", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    prepare(args.brain, args.brats, args.out)


if __name__ == "__main__":
    main()
