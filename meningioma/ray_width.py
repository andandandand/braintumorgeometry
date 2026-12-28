"""Radial 90% to 10% widths for the centered, dural-based synthetic lesions."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates


@lru_cache(maxsize=4)
def _paths(shape):
    """Uniform solid-angle sampling on the inward hemisphere in ZYX coordinates."""
    i = np.arange(128)
    z = (i + 0.5) / len(i)
    angle = i * np.pi * (3 - np.sqrt(5))
    radius = np.sqrt(1 - z*z)
    directions = np.stack((z, radius*np.sin(angle), radius*np.cos(angle)))
    nz, ny, nx = shape
    origin = np.array([-0.5, (ny-1)/2, (nx-1)/2])
    # Stop at the first face of the physical box. All distances here are in voxels.
    extent = np.array([nz, ny/2, nx/2])
    end = 1 / np.max(abs(directions) / extent[:, None], axis=0)
    intervals = int(np.ceil(4 * end.max()))
    distance = end[:, None] * np.linspace(0, 1, intervals+1)
    coords = origin[:, None, None] + directions[:, :, None] * distance
    return coords, end / intervals


def _widths(field):
    coords, step = _paths(field.shape)
    # Reflect the outer half voxel at each face for the cell-centered grid.
    lines = map_coordinates(field, coords, order=1, mode="reflect", output=np.float64)
    depths = []
    for level in (0.9, 0.1):
        crossings = np.diff(lines >= level, axis=1)
        valid = (lines[:, 0] >= level) & (crossings.sum(axis=1) == 1)
        rows = np.flatnonzero(valid)
        k = crossings[rows].argmax(axis=1)
        left, right = lines[rows, k], lines[rows, k+1]
        depth = np.full(len(lines), np.nan)
        depth[rows] = step[rows] * (k + (level-left)/(right-left))
        depths.append(depth)
    return depths[1] - depths[0]


def ray_stats(pred, ref, h):
    """Compare radial widths in mm. Positive bias means the predicted edge is wider.

    Rays start at the center of the dural face. Along each, sample both fractions
    every h/4 or finer, then interpolate each crossing linearly. Exclude a ray
    from both means if either field lacks a unique downward crossing at either
    level. Directions carry equal weight, irrespective of local surface area.
    """
    pred, ref = np.asarray(pred), np.asarray(ref)
    if pred.ndim != 3 or pred.shape != ref.shape or min(pred.shape) < 2:
        raise ValueError("expected matching 3D fields on a cell-centered grid")
    if not np.isfinite(h) or h <= 0 or not np.isfinite(pred).all() or not np.isfinite(ref).all():
        raise ValueError("need finite fields and finite positive isotropic spacing")
    p, r = h*_widths(pred), h*_widths(ref)
    valid = np.isfinite(p) & np.isfinite(r)
    diff = p[valid] - r[valid]
    return dict(rays=len(p), valid_rays=len(diff),
                ray_mae_mm=float(abs(diff).mean()) if len(diff) else None,
                ray_bias_mm=float(diff.mean()) if len(diff) else None,
                ray_pred_mm=float(p[valid].mean()) if len(diff) else None,
                ray_ref_mm=float(r[valid].mean()) if len(diff) else None)
