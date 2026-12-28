"""Post hoc symmetric curvature error on hard, native 1 mm boundary voxels.

The 2 mm Gaussian and regularized normal match the curvature training arm.
This diagnostic uses complete masks with outside background, both directions
of nearest-point correspondence, and each mask's own exposed-face weights.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from boundary.evaluate import read_mask
from cv.data import folds
from cv.metrics import _surface
from cv.morphology import _nearest
from cv.report import _describe

ARMS = ("split", "curvature", "roughness")


def features(mask):
    """Return scan coordinates, exposed faces and signed mean curvature in mm⁻¹."""
    if mask.ndim != 3 or mask.dtype != np.bool_:
        raise ValueError("Expected a 3D boolean mask")
    if not mask.any():
        return None
    box = ndi.find_objects(mask, max_label=1)[0]
    crop = mask[box]
    surface, weights = _surface(crop)
    points = np.argwhere(surface)
    # Eight voxels for the truncated Gaussian and two for centered differences.
    field = ndi.gaussian_filter(np.pad(crop, 10), 2., output=np.float64,
                                mode="constant", truncate=4.)
    # Sample normals only at the six neighbors needed for the divergence.
    axes = np.eye(3, dtype=int)[:, :, None]
    centers = points.T + 10

    def normal_component(pos, axis):
        grad = np.array([.5 * (field[tuple(pos + e)] - field[tuple(pos - e)])
                         for e in axes])
        return grad[axis] / np.sqrt((grad**2).sum(axis=0) + .01**2)

    h = -.25 * sum(normal_component(centers + e, j) - normal_component(centers - e, j)
                   for j, e in enumerate(axes))
    return points + [s.start for s in box], weights, h


def _directed(src, dst):
    points, weights, h = src
    other, _, g = dst
    return np.average(np.abs(h - g[_nearest(points, other)]), weights=weights)


def curvature_error(pred, target, *, reference=None):
    """Mean of the two area-weighted absolute errors. Empty predictions are undefined."""
    if pred.shape != target.shape:
        raise ValueError("Mask grids must match")
    ref = features(target) if reference is None else reference
    if ref is None:
        raise ValueError("Expected nonempty reference")
    p = features(pred)
    if p is None:
        return None
    return float(.5 * (_directed(p, ref) + _directed(ref, p)))


def _aggregate(scores, direction=None):
    stats = _describe(scores, direction)
    return {k: stats[k] for k in ("n", "mean", "ci95", "wins", "ties", "losses") if k in stats}


def run(root):
    audit = json.loads((root / "verification.json").read_text())
    if (audit.get("held_out_patients") != 20 or audit.get("replayed_masks") != 60
            or audit.get("exact_mask_match") is not True):
        raise ValueError("Verify all 60 out-of-fold predictions before computing curvature")

    def score(key):
        fold, i = key
        target = np.load(root / f"target_{i:02d}.npy")
        ref = features(target)
        return [curvature_error(read_mask(root, fold, a, i), target, reference=ref)
                for a in ARMS]

    keys = [(fold, i) for fold, (_, hold) in enumerate(folds(), 1) for i in hold]
    with ThreadPoolExecutor(4) as pool:
        values = np.asarray(list(pool.map(score, keys)), dtype=float).reshape(5, 4, len(ARMS))
    scores = {a: values[..., j] for j, a in enumerate(ARMS)}
    result = {"arms": {a: _aggregate(v) for a, v in scores.items()}}
    for first, second in (("curvature", "split"), ("roughness", "split"),
                          ("roughness", "curvature")):
        result[f"{first}_minus_{second}"] = _aggregate(scores[first] - scores[second], -1)
    summary = json.dumps(result, indent=2, allow_nan=False)
    (root / "curvature_summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    run(Path("/out"))
