import numpy as np
import pytest

from geometry_eval import measure
from simulate import initial_field


def test_width_error_has_physical_units_and_no_sign_cancellation():
    ref = initial_field()
    exact = measure(ref, ref, 1)
    assert exact["width_abs_mm"] == exact["ray_mae_mm"] == 0
    c = ref ** 2 / (ref ** 2 + (1 - ref) ** 2)
    narrow = measure(c, ref, 1)
    assert narrow["width_bias_mm"] < 0
    assert narrow["width_abs_mm"] == -narrow["width_bias_mm"]
    assert measure(c, ref, 0.5)["width_abs_mm"] == pytest.approx(narrow["width_abs_mm"]/2)


def test_missing_width_is_explicit():
    ref = initial_field()
    record = measure(ref * 0.8, ref, 1)
    assert record["width_abs_mm"] is None and record["width_bias_mm"] is None
    assert record["valid_rays"] == 0 and record["dice"] > 0


def test_dice_uses_one_thresholded_3d_mask_and_counts_exactly_half():
    pred = np.array([[[0.5, 0.6], [0.1, 0.2]], [[0.8, 0.1], [0.1, 0.2]]])
    ref = np.array([[[0.5, 0.1], [0.5, 0.1]], [[0.9, 0.8], [0.2, 0.1]]])
    row = measure(pred, ref, 1)
    assert (row["pred_voxels"], row["ref_voxels"], row["overlap_voxels"]) == (3, 4, 2)
    assert row["dice"] == 4 / 7
