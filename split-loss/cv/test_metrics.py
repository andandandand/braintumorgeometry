"""Exact 1 mm phantoms for the exploratory whole-tumor metrics."""

import numpy as np
import pytest

from cv.metrics import evaluate


def test_identical_mask_including_image_edges():
    mask = np.ones((3, 5, 7), dtype=bool)
    assert evaluate(mask, mask) == {
        "dice": 1.0,
        "hd95_mm": 0.0,
        "assd_mm": 0.0,
        "surface_dice_2mm": 1.0,
        "volume_error_pct": 0.0,
        "empty": 0,
    }


@pytest.mark.parametrize("shift, distance, surface_dice", [((0, 0, 2), 2, 1), ((0, 3, 4), 5, 0)])
def test_euclidean_distance_and_inclusive_tolerance(shift, distance, surface_dice):
    target = np.zeros((2, 4, 5), dtype=bool)
    pred = np.zeros_like(target)
    target[0, 0, 0] = pred[shift] = True
    score = evaluate(pred, target)
    assert score["dice"] == 0.0
    assert score["hd95_mm"] == score["assd_mm"] == distance
    assert score["surface_dice_2mm"] == surface_dice
    assert score["volume_error_pct"] == 0.0


def test_disconnected_false_positive_and_directional_percentiles():
    target = np.zeros((4, 5, 8), dtype=bool)
    target[1, 1, 1:3] = True
    pred = target.copy()
    pred[1, 1, 6] = True
    extra, missed = evaluate(pred, target), evaluate(target, pred)
    for score in (extra, missed):
        assert score["dice"] == pytest.approx(4 / 5)
        # Directed distances [0, 0, 4] and [0, 0]. Pool only for ASSD.
        assert score["hd95_mm"] == pytest.approx(3.6)
        assert score["assd_mm"] == pytest.approx(4 / 5)
        # Two adjacent voxels expose ten faces, the isolated voxel six.
        assert score["surface_dice_2mm"] == pytest.approx(20 / 26)
    assert extra["volume_error_pct"] == 50
    assert missed["volume_error_pct"] == pytest.approx(100 / 3)


def test_interior_voxels_are_not_surface_samples():
    target = np.ones((5, 5, 5), dtype=bool)
    pred = np.zeros_like(target)
    pred[2, 2, 2] = True
    # Six cube face centers and all six isolated-voxel faces match.
    assert evaluate(pred, target)["surface_dice_2mm"] == pytest.approx(12 / 156)


def test_empty_prediction_is_a_miss_with_undefined_distances():
    target = np.ones((1, 1, 1), dtype=bool)
    assert evaluate(~target, target) == {
        "dice": 0.0,
        "hd95_mm": None,
        "assd_mm": None,
        "surface_dice_2mm": 0.0,
        "volume_error_pct": 100.0,
        "empty": 1,
    }


def test_require_aligned_boolean_volumes_and_nonempty_reference():
    mask = np.ones((3, 4, 5), dtype=bool)
    with pytest.raises(ValueError, match="nonempty"):
        evaluate(mask, ~mask)
    with pytest.raises(ValueError, match="shape"):
        evaluate(mask, mask[1:])
    with pytest.raises(ValueError, match="3D"):
        evaluate(mask[0], mask[0])
    with pytest.raises(TypeError, match="bool"):
        evaluate(mask.astype(float), mask)
