"""Exploratory whole-surface roughness on 1 mm isotropic binary tumor masks.

At each Gaussian standard deviation s, A_s is the integrated gradient
magnitude of the smoothed indicator. A_s averages the areas of its level sets.
Report the percentage of A_1 that disappears at 2 mm and 4 mm. Smoothing
suppresses small undulations, thin structures and small detached components.
Size and fragmentation also affect this statistic. It has no correspondence
term, clinical threshold or dependence on the loss's box grid.
"""
import math

import numpy as np
from scipy import ndimage as ndi


def _area(mask: np.ndarray, sigma: int) -> float:
    """Approximate area in mm², summing over the entire Gaussian support."""
    # Include the 4-sigma Gaussian support, one voxel for the central
    # derivative and one more so that its outermost sample has zero gradient.
    field = np.pad(mask, 4*sigma + 2).astype(np.float32)
    ndi.gaussian_filter(field, sigma, mode="constant", truncate=4., output=field)
    # Keep one derivative in memory at a time and accumulate totals in FP64.
    total = np.zeros_like(field)
    for axis in range(3):
        diff = np.gradient(field, axis=axis)
        np.square(diff, out=diff)
        total += diff
    return float(np.sqrt(total, out=total).sum(dtype=np.float64))


def roughness(mask_zyx_bool: np.ndarray) -> dict[str, float | None]:
    """Describe all components with background beyond the image boundary.

    The roughness fields are percentages. The secondary surface factor is
    A_1 divided by the equal-volume sphere area using the raw voxel volume.
    It is a smoothed voxel proxy and can be below one. Numbers for an empty
    prediction are undefined and must be counted separately.
    """
    mask = mask_zyx_bool
    if mask.ndim != 3:
        raise ValueError("expected a 3D volume with 1 mm isotropic voxels")
    if mask.dtype != np.bool_:
        raise TypeError("expected a thresholded boolean mask")
    volume = int(np.count_nonzero(mask))
    if not volume:
        return dict(roughness=None, roughness_2mm=None, roughness_4mm=None,
                    surface_factor_1mm=None)

    # Tight cropping before padding is equivalent to zero extension of the
    # full volume and keeps memory bounded for localized foreground regions.
    crop = mask[ndi.find_objects(mask, max_label=1)[0]]
    a1, a2, a4 = (_area(crop, s) for s in (1, 2, 4))
    r2, r4 = 100*(1 - a2/a1), 100*(1 - a4/a1)
    return dict(roughness=(r2 + r4)/2, roughness_2mm=r2, roughness_4mm=r4,
                surface_factor_1mm=a1 / (36*math.pi*volume**2)**(1/3))


def roughness_error(pred: dict, reference: dict) -> float | None:
    """Mean of the two absolute scale errors in percentage points."""
    errors = []
    for key in ("roughness_2mm", "roughness_4mm"):
        if pred[key] is None or reference[key] is None:
            return None
        errors.append(abs(pred[key] - reference[key]))
    return sum(errors)/2
