"""Private 1 mm training pairs. Keep the lesion and MRI in the same physical frame."""
import argparse
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np

from glioma_inverse.brats_masks import MRI, _manifest, _read
from .anatomy_stats import LESIONS
from .native_stats import verify_reference
from .prepare import _initial_density
from .prepare_anatomy import fingerprint


def orient(a, affine):
    """RAS axis order by integer permutation and flips only. Arrays are ZYX."""
    image = nib.as_closest_canonical(nib.Nifti1Image(a.T, affine))
    if not np.allclose(image.affine[:3, :3], np.eye(3), rtol=0, atol=1e-5):
        raise ValueError("Expected orthogonal RAS axes at 1 mm")
    return np.ascontiguousarray(np.asarray(image.dataobj).T), image.affine


def tissue(t1, mask, labels):
    """Estimate the diffusion proxy without using signal from the annotated lesion."""
    lesion = labels > 0
    valid = mask & ~lesion & (t1 > 0)
    if not valid.any() or not lesion.any() or np.any(lesion & ~mask):
        raise ValueError("Missing signal or incomplete native lesion support")
    if np.any(t1[lesion] <= 0):
        raise ValueError("Missing T1 signal for observed-lesion sensitivity analysis")
    brain = np.clip(t1 / np.float32(np.percentile(t1[valid], 99.5)), 0, 1)
    brain[~mask] = 0
    low, high = np.percentile(brain[valid], [35, 75]).astype('f4')
    if high <= low:
        raise ValueError("Insufficient nonlesional tissue contrast")
    direct = .03 + .09 * np.clip((brain - low) / (high - low), 0, 1)
    direct[~mask] = 0
    median = np.median(direct[valid])
    direct[mask & ~lesion & ~valid] = median
    # Reflect about the centre of the aligned field of view along RAS left-right.
    # This is an explicit prior, not an estimate of individual tract directions.
    reflected = lesion & valid[:, :, ::-1]
    d = direct.copy()
    d[lesion] = median
    d[reflected] = direct[:, :, ::-1][reflected]
    return brain, d, direct, dict(reflected_fraction=float(reflected.sum()/lesion.sum()),
                                 median_diffusion=float(median),
                                 missing_t1_outside=int((mask & ~lesion & ~valid).sum()))


def baseline(labels, density, reference, start):
    """Compare sparse values relative to the lesion, leaving native arrays untouched."""
    if fingerprint(labels) != fingerprint(reference):
        raise ValueError("Lesion shape or subregions changed")
    origin, old = (np.min(np.nonzero(a), axis=1) for a in (labels, reference))
    def relative(a, offset):
        idx = np.nonzero(a)
        return np.asarray(idx).T - offset, a[idx]
    x, u = relative(density, origin)
    y, v = relative(start, old)
    lo = np.minimum(x.min(0), y.min(0))
    shape = np.maximum(x.max(0), y.max(0)) - lo + 1
    delta = np.zeros(shape, dtype='f4')
    delta[tuple((x-lo).T)] = u
    delta[tuple((y-lo).T)] -= v
    if not np.array_equal(density[labels>0], start[reference>0]):
        raise ValueError("Density changed inside the annotation")
    return dict(native_day0_ml=int((density>=.2).sum())/1000,
                reference_day0_ml=int((start>=.2).sum())/1000,
                changed_density_voxels=int(np.count_nonzero(delta)),
                absolute_density_change_ml=float(np.abs(delta).sum(dtype='f8')/1000),
                lattice_offset_mod4=((origin-old) % 4).tolist())


def matches(root, cross):
    """Follow the locked selection order and match complete labelled patches exactly."""
    records = _manifest(root, 'train')
    wanted = {}
    for case in LESIONS:
        with np.load(cross/'B01'/case/'case.npz', allow_pickle=False) as f:
            wanted[fingerprint(f['labels'])] = case
    if len(wanted) != len(LESIONS):
        raise ValueError("Repeated synthetic reference lesion")
    for i in np.random.default_rng(2027).permutation(len(records)):
        row = records[i]
        seg, affine = _read(root, row['seg'])
        if not (seg.min() == 0 and seg.max() == 3 and np.array_equal(seg, seg.astype('u1'))):
            continue
        labels, grid = orient(seg.astype('u1'), affine)
        case = wanted.pop(fingerprint(labels), None)
        if case is None:
            continue
        # Independently map back to the original voxel grid, including its origin.
        transform = nib.orientations.io_orientation(affine)
        inverse = nib.orientations.ornt_transform(nib.orientations.io_orientation(grid), transform)
        if not np.array_equal(nib.orientations.apply_orientation(labels.T, inverse), seg.T):
            raise ValueError("Original annotation did not round-trip")
        mask = np.zeros(labels.shape, bool)
        for name in MRI:
            a, channel_affine = _read(root, row[name], affine)
            image, world = orient(a, channel_affine)
            if image.shape != labels.shape or not np.allclose(world, grid, atol=.01, rtol=0):
                raise ValueError("Native axes disagree")
            if np.ptp(image[image != 0]) <= 0:
                raise ValueError("Unusable MRI channel")
            mask |= image != 0
            if name == 't1n':
                t1 = image
        yield case, labels, grid, mask, t1
        if not wanted:
            return
    raise ValueError("Unable to recover all original training pairs")


def prepare(root, cross, out):
    verify_reference(cross/'anatomy.csv')
    for case, labels, grid, mask, t1 in matches(root.resolve(), cross):
        brain, diffusion, observed, info = tissue(t1, mask, labels)
        c0 = _initial_density(labels, mask)
        with np.load(cross/'B01'/case/'case.npz', allow_pickle=False) as f:
            info.update(baseline(labels, c0, f['labels'], f['c0']))
        info.update(case=case, split='train', coverage=1, affine_xyz_to_ras_mm=grid.tolist(),
                    mask_ml=int(mask.sum())/1000, label_voxels=np.bincount(labels.ravel())[1:].tolist(),
                    shape_zyx=list(labels.shape), position='native', private=True)
        for method, d in [('native', diffusion), ('observed', observed)]:
            folder = out/method/case
            folder.mkdir(mode=0o700, parents=True, exist_ok=False)
            np.savez_compressed(folder/'case.npz', brain=brain, mask=mask, labels=labels,
                                diffusion=d, c0=c0, spacing=np.float32(1))
            (folder/'case.qc.json').write_text(json.dumps(dict(**info, method=method),
                                                          allow_nan=False, indent=2))
        print(case, "original 1 mm grid and all four channels verified", flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root','cross','out'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    prepare(args.root, args.cross, args.out)
