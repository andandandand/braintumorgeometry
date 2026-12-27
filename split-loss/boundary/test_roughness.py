"""Physical-scale controls for the exploratory roughness readout."""
import json

import numpy as np
import pytest

from boundary.roughness import roughness, roughness_error


def test_sphere_has_nearly_unit_surface_factor_and_small_area_loss():
    z, y, x = np.ogrid[-25:26, -25:26, -25:26]
    sphere = x*x + y*y + z*z <= 24**2
    score = roughness(sphere)
    assert score["surface_factor_1mm"] == pytest.approx(1, abs=.02)
    assert 0 < score["roughness_2mm"] < score["roughness_4mm"] < 5
    assert score["roughness"] == pytest.approx(
        (score["roughness_2mm"] + score["roughness_4mm"])/2)
    assert roughness_error(score, score) == 0
    assert json.loads(json.dumps(score, allow_nan=False)) == score


def test_equal_volume_corrugations_increase_roughness_at_both_scales():
    z, y, x = np.ogrid[:48, :48, :48]
    sides = (x >= 4) & (x < 44) & (y >= 4) & (y < 44)
    base = (z >= 4) & sides
    cube = base & (z < 36)
    corrugated = base & (z < 36 + np.where(x % 8 < 4, 4, -4))
    assert cube.sum() == corrugated.sum()
    a, b = roughness(cube), roughness(corrugated)
    for key in ("roughness_2mm", "roughness_4mm", "surface_factor_1mm"):
        assert b[key] > a[key]
    assert roughness_error(a, b) == pytest.approx(b["roughness"] - a["roughness"])


def test_translation_and_reflection_preserve_all_components():
    mask = np.zeros((25, 30, 40), bool)
    mask[:12, 4:18, 5:32] = True
    mask[19:24, 21:26, 34:39] = True
    shifted = np.pad(mask, ((7, 0), (3, 5), (1, 0)))
    assert roughness(shifted) == roughness(mask)
    assert roughness(mask[..., ::-1]) == pytest.approx(roughness(mask), abs=1e-8)
    # Losing a detached component should change the score.
    assert roughness(mask)["roughness"] != roughness(mask[:14])["roughness"]


def test_empty_is_undefined_and_tiny_tumor_is_finite():
    empty = roughness(np.zeros((7, 8, 9), bool))
    tiny = roughness(np.ones((1, 1, 1), bool))
    assert set(empty) == set(tiny) and all(v is None for v in empty.values())
    assert all(np.isfinite(v) for v in tiny.values())
    assert roughness_error(empty, tiny) is None
    assert roughness_error(tiny, empty) is None


def test_paired_error_cannot_cancel_opposite_scale_errors():
    a = {"roughness_2mm": 4., "roughness_4mm": 10.}
    b = {"roughness_2mm": 6., "roughness_4mm": 8.}
    assert roughness_error(a, b) == roughness_error(b, a) == 2.


def test_require_thresholded_3d_mask():
    with pytest.raises(TypeError):
        roughness(np.zeros((4, 4, 4), dtype=float))
    with pytest.raises(ValueError):
        roughness(np.zeros((4, 4), dtype=bool))
