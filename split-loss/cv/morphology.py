"""Exploratory whole-tumor diagnostics on 1 mm isotropic binary volumes.

The ball scores are voxel proxies independent of training grids. They sample
integer lattice balls at boundary voxel centers and approximate area by counts
of exposed faces. They can depend on grid orientation, do not use mesh
centroids or interpolation, and do not penalize distance itself. For instance,
two separated single voxels have equal local occupancy at both radii.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from cv.metrics import _surface


def _components(mask, other):
    """Count all 26-connected foreground components and those with no overlap."""
    labels, count = ndi.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    disjoint = np.ones(count + 1, dtype=bool)
    disjoint[0] = False
    disjoint[labels[other]] = False
    return int(count), int(np.count_nonzero(disjoint)), int(np.count_nonzero(disjoint[labels]))


def _occupancy(mask, centers, radii):
    """Exact fraction of occupied lattice sites in each closed Euclidean ball."""
    values = np.empty((len(centers), len(radii)))
    if not len(centers):
        return values
    # Each (z, y) slice of a ball is a contiguous x interval. Prefix sums
    # give its count in two reads. Chunk the queries to bound temporary memory.
    pad = max(radii) + 1
    prefix = np.pad(mask, pad).cumsum(axis=2, dtype=np.int32)
    positions = np.ravel_multi_index((centers + pad).T, prefix.shape)
    _, ny, nx = prefix.shape
    prefix = prefix.ravel()
    for j, r in enumerate(radii):
        z, y = np.mgrid[-r:r+1, -r:r+1]
        remaining = r*r - z*z - y*y
        inside = remaining >= 0
        half = np.sqrt(remaining[inside]).astype(np.intp)
        offset = (z[inside] * ny + y[inside]) * nx
        left, right = offset - half - 1, offset + half
        size = (2 * half + 1).sum()
        for start in range(0, len(centers), 2048):
            batch = slice(start, start + 2048)
            p = positions[batch, None]
            counts = prefix[p + right] - prefix[p + left]
            values[batch, j] = counts.sum(axis=1) / size
    return values


def _nearest(src, dst):
    """Break equal-distance ties by the first (z, y, x) in array order."""
    tree = cKDTree(dst)
    dist, idx = tree.query(src, k=2)
    tied = dist[:, 0] == dist[:, 1]
    if tied.any():
        # Integer coordinates ensure a gap larger than roundoff at this scale.
        candidates = tree.query_ball_point(src[tied], dist[tied, 0] + 1e-10)
        idx[tied, 0] = [min(indices) for indices in candidates]
    return idx[:, 0]


def _boundary_features(mask):
    boundary, area = _surface(mask)
    points = np.argwhere(boundary)
    return points, area, _occupancy(mask, points, (4, 8))


def _ball_errors(pred, target):
    p, p_area, p_values = _boundary_features(pred)
    t, t_area, t_values = _boundary_features(target)
    pt = np.abs(p_values - t_values[_nearest(p, t)])
    tp = np.abs(t_values - p_values[_nearest(t, p)])
    return .5 * (np.average(pt, axis=0, weights=p_area) +
                 np.average(tp, axis=0, weights=t_area))


def describe(pred: np.ndarray, target: np.ndarray) -> dict[str, int | float]:
    """Compare aligned [z, y, x] masks, with background outside the image.

    Volumes are in mL. Entire components are detached or missed only if
    they have no shared voxel with the other mask. Far FP and deep FN use
    strictly greater than 5 mm center-to-center distance to target foreground
    and background respectively. These categories can overlap component errors.

    ball4 and ball8 average the two directional, exposed-face-weighted mean
    absolute differences in occupancy at nearest opposite boundary voxels.
    Each ranges from 0 to 1. An empty prediction receives 1 for both.
    """
    if pred.ndim != 3 or target.ndim != 3 or pred.shape != target.shape:
        raise ValueError("pred and target must have the same 3D shape")
    if pred.dtype != np.bool_ or target.dtype != np.bool_:
        raise TypeError("pred and target must be boolean masks")
    if not target.any():
        raise ValueError("whole-tumor diagnostics require a nonempty target")
    box = ndi.find_objects(pred | target, max_label=1)[0]
    pred, target = pred[box], target[box]
    pred_count, detached, detached_size = _components(pred, target)
    ref_count, missed, missed_size = _components(target, pred)

    errors = pred ^ target
    is_fp = pred[errors]
    fp = int(np.count_nonzero(is_fp))
    # A closed 5 mm ball outside (inside) the target contains zero (all)
    # foreground sites exactly when its center is farther than 5 mm away.
    occupancy = _occupancy(target, np.argwhere(errors), (5,))[:, 0]
    far = int(np.count_nonzero(is_fp & (occupancy == 0)))
    deep = int(np.count_nonzero(~is_fp & (occupancy == 1)))
    ball4, ball8 = _ball_errors(pred, target) if pred_count else (1., 1.)
    return {
        "pred_count": pred_count, "ref_count": ref_count,
        "pred_ml": int(np.count_nonzero(pred)) / 1000,
        "ref_ml": int(np.count_nonzero(target)) / 1000,
        "fp_ml": fp / 1000, "fn_ml": (is_fp.size - fp) / 1000,
        "detached_count": detached, "missed_count": missed,
        "detached_fp_ml": detached_size / 1000, "attached_fp_ml": (fp - detached_size) / 1000,
        "missed_component_ml": missed_size / 1000,
        "far_fp_ml": far / 1000, "deep_fn_ml": deep / 1000,
        "ball4": float(ball4), "ball8": float(ball8),
    }
