"""Independent whole-tumor metrics for the exploratory 1 mm pilot."""

import numpy as np
from scipy import ndimage as ndi


def _surface(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return boundary voxels and their exposed area in square millimeters."""
    # Each face-adjacent background neighbor contributes one square millimeter.
    # The center of the stencil is foreground at every retained voxel.
    faces = ndi.correlate(
        ~mask, ndi.generate_binary_structure(3, 1), output=np.uint8, mode="constant", cval=1
    )
    boundary = mask & (faces > 0)
    return boundary, faces[boundary]


def evaluate(pred: np.ndarray, target: np.ndarray) -> dict[str, float | int | None]:
    """Score aligned 3D boolean masks at 1 mm isotropic spacing.

    Distances use boundary voxel centers. HD95 is the larger directional
    95th percentile and ASSD pools both sets of distances. Surface Dice
    counts exposed voxel faces within 2 mm, using their voxel's distance.
    This is a grid-based area approximation for the pilot.

    Empty predictions score zero overlap and have undefined distances
    (None). Report the empty count and distance denominators separately.
    Negative reference scans require a separate false-positive analysis.
    """
    if pred.ndim != 3 or target.ndim != 3 or pred.shape != target.shape:
        raise ValueError("pred and target must have the same 3D shape")
    if pred.dtype != np.bool_ or target.dtype != np.bool_:
        raise TypeError("pred and target must be boolean masks")
    n_target = np.count_nonzero(target)
    if not n_target:
        raise ValueError("whole-tumor evaluation requires a nonempty target")
    n_pred = np.count_nonzero(pred)
    if not n_pred:
        return {
            "dice": 0.0,
            "hd95_mm": None,
            "assd_mm": None,
            "surface_dice_2mm": 0.0,
            "volume_error_pct": 100.0,
            "empty": 1,
        }

    # Keep every component and limit each distance transform to the union box.
    box = ndi.find_objects(pred | target, max_label=1)[0]
    pred, target = pred[box], target[box]
    p, p_area = _surface(pred)
    t, t_area = _surface(target)
    pt = ndi.distance_transform_edt(~t)[p]
    tp = ndi.distance_transform_edt(~p)[t]
    matched_area = p_area[pt <= 2].sum() + t_area[tp <= 2].sum()
    return {
        "dice": 2 * np.count_nonzero(pred & target) / (n_pred + n_target),
        "hd95_mm": float(max(np.percentile(pt, 95), np.percentile(tp, 95))),
        "assd_mm": float((pt.sum() + tp.sum()) / (pt.size + tp.size)),
        "surface_dice_2mm": float(matched_area / (p_area.sum() + t_area.sum())),
        "volume_error_pct": 100 * abs(n_pred - n_target) / n_target,
        "empty": 0,
    }
