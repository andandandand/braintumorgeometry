"""Synthetic controls for native-grid component and occupancy diagnostics."""
import json

import numpy as np
import pytest

from cv.morphology import describe


def test_diagonal_connections_and_detached_components():
    pred = np.zeros((12, 12, 12), dtype=bool)
    target = np.zeros_like(pred)
    target[1, 1, 1:3] = target[8, 8, 8] = target[9, 9, 9] = target[8, 1, 8] = True
    pred[1, 1, 1] = pred[2, 2, 2] = pred[1, 1, 7:9] = pred[10, 2, 1] = True
    result = describe(pred, target)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert all(type(v) in (int, float) for v in result.values())
    assert result["pred_count"] == result["ref_count"] == 3
    assert result["detached_count"] == result["missed_count"] == 2
    assert result["pred_ml"] == result["ref_ml"] == .005
    assert result["fp_ml"] == result["fn_ml"] == .004
    assert result["attached_fp_ml"] == .001
    assert result["detached_fp_ml"] == result["missed_component_ml"] == .003
    # The detached pair is exactly 5 and 6 mm from the nearest target.
    assert result["far_fp_ml"] == .002
    assert result["deep_fn_ml"] == 0


def test_strict_depth_threshold_and_empty_prediction():
    target = np.ones((11, 11, 11), dtype=bool)
    pred = target.copy()
    pred[5, 5, 5:7] = False  # 6 and 5 mm from background, respectively
    result = describe(pred, target)
    assert result["deep_fn_ml"] == .001
    assert result["fn_ml"] == .002
    assert result["missed_component_ml"] == 0
    missed = describe(~target, target)
    assert missed["pred_count"] == missed["detached_count"] == 0
    assert missed["missed_count"] == missed["ref_count"] == 1
    assert missed["missed_component_ml"] == missed["fn_ml"] == 1.331
    assert missed["deep_fn_ml"] == .001
    assert missed["ball4"] == missed["ball8"] == 1


def test_face_weighting_directional_averaging_and_radius():
    target = np.zeros((1, 1, 8), dtype=bool)
    target[0, 0, :2] = True
    pred = target.copy()
    pred[0, 0, 7] = True
    for a, b in ((pred, target), (target, pred)):
        scores = describe(a, b)
        # At radius 4 only the isolated voxel differs by one occupied site.
        # Its six exposed faces have weight 6 / (10 + 6) in one direction.
        assert scores["ball4"] == pytest.approx(.5 * (6 / 16) / 257)
        # At radius 8 all centers see the extra site in the larger mask.
        assert scores["ball8"] == pytest.approx(1 / 2109)


def test_identity_common_translation_and_symmetry():
    z, y, x = np.ogrid[-7:8, -8:9, -9:10]
    target = z*z + y*y + x*x <= 36
    pred = target.copy()
    pred[6:9, 6:10, 10:] = False
    identical = describe(target, target)
    assert identical["ball4"] == identical["ball8"] == 0
    assert identical["fp_ml"] == identical["fn_ml"] == 0
    scores = describe(pred, target)
    assert scores == describe(np.pad(pred, 3), np.pad(target, 3))
    swapped = describe(target, pred)
    for metric in ("ball4", "ball8"):
        assert 0 < scores[metric] == swapped[metric] <= 1


def test_no_distance_penalty_for_equal_isolated_shapes():
    pred = np.zeros((4, 5, 10), dtype=bool)
    target = np.zeros_like(pred)
    pred[2, 2, 0] = target[2, 2, 9] = True
    scores = describe(pred, target)
    assert scores["ball4"] == scores["ball8"] == 0
    assert scores["far_fp_ml"] == scores["missed_component_ml"] == .001


def test_nearest_boundary_tie_prefers_first_voxel_in_array_order():
    pred = np.zeros((1, 1, 12), dtype=bool)
    target = np.zeros_like(pred)
    pred[0, 0, 5] = True
    target[0, 0, [0, 10, 11]] = True
    # The predicted center is equidistant from the singleton and the pair.
    # Matching the singleton gives zero error in the forward direction.
    # In reverse only the two adjacent voxels have excess occupancy.
    scores = describe(pred, target)
    assert scores["ball4"] == pytest.approx(.5 * (10 / 16) / 257)
    assert scores["ball8"] == pytest.approx(.5 * (10 / 16) / 2109)


def test_invalid_inputs():
    target = np.ones((2, 3, 4), dtype=bool)
    with pytest.raises(ValueError, match="nonempty"):
        describe(target, ~target)
    with pytest.raises(ValueError, match="shape"):
        describe(target, target[:1])
    with pytest.raises(TypeError, match="bool"):
        describe(target.astype(float), target)
