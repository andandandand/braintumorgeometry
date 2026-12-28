import json

import numpy as np
import pytest
from scipy.special import expit

from ray_width import ray_stats


def _radius(h):
    n = round(24 / h)
    z = (np.arange(n) + 0.5) * h
    lateral = (np.arange(2 * n) + 0.5 - n) * h
    return np.sqrt(z[:, None, None]**2 + lateral[None, :, None]**2
                   + lateral[None, None, :]**2)


def test_logistic_width_and_grid_refinement():
    # A spherical logistic profile has the same exact width in every direction.
    errors = []
    for h in (1, 0.5, 0.25):
        radius = _radius(h)
        ref = expit((9 - radius)/1.2)
        pred = expit((9 - radius)/0.8)
        result = ray_stats(pred, ref, h)
        assert result["valid_rays"] == result["rays"] == 128
        assert result["ray_bias_mm"] == pytest.approx(-result["ray_mae_mm"])
        errors.append(abs(result["ray_pred_mm"] - 2*0.8*np.log(9)))
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.015
    assert result["ray_ref_mm"] == pytest.approx(2*1.2*np.log(9), abs=0.015)
    assert result["ray_mae_mm"] == pytest.approx(2*0.4*np.log(9), abs=0.015)


def test_multiple_or_missing_crossings_are_counted_and_excluded():
    r = _radius(1)
    ref = expit(9 - r)
    for pred in (ref * 0.8, np.where(r > 16, 0.6, ref), np.ones_like(ref)):
        stats = ray_stats(pred, ref, 1)
        assert stats["valid_rays"] == 0
        assert stats["ray_mae_mm"] is stats["ray_bias_mm"] is None
        json.dumps(stats, allow_nan=False)


def test_only_common_valid_rays_contribute():
    ref = expit(9 - _radius(1))
    pred = ref.copy()
    pred[:, :, -5:] = 0.6
    result = ray_stats(pred, ref, 1)
    assert 0 < result["valid_rays"] < result["rays"]
    assert result["ray_mae_mm"] == result["ray_bias_mm"] == 0
    assert result["valid_rays"] == ray_stats(ref, pred, 1)["valid_rays"]


def test_rejects_bad_grid_and_nonfinite_data():
    c = expit(9 - _radius(1))
    for bad, h in ((c[:, :, :-1], 1), (c, np.nan), (c, 0), (c*np.nan, 1)):
        with pytest.raises(ValueError):
            ray_stats(c, bad, h)
