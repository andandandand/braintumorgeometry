import numpy as np
import pytest
import torch

from geometry_fno import ARMS, geometry_term, calibrate, ramp
from simulate import initial_field


@pytest.mark.parametrize("arm", ARMS[1:])
def test_geometry_on_continuous_half_volume(arm):
    t = torch.tensor(initial_field(), dtype=torch.float32)[None, None]
    same = geometry_term(t, t, arm)
    assert abs(float(same)) < 1e-10
    wider = torch.sigmoid(0.65 * torch.logit(t, eps=1e-7)).requires_grad_()
    value = geometry_term(wider, t, arm)
    value.backward()
    assert value > 0 and torch.isfinite(wider.grad).all() and wider.grad.norm() > 0


def test_calibration_and_ramp():
    t = torch.tensor(initial_field(), dtype=torch.float32)[None, None]
    p = torch.sigmoid(torch.logit(t, eps=1e-6) + 1)
    state = torch.get_rng_state()
    weights = calibrate([(p, t, torch.ones_like(p))])
    assert torch.equal(torch.get_rng_state(), state)
    for arm in ARMS[1:]:
        assert np.isfinite(weights[arm]) and weights[arm] > 0
    assert ramp(64) == 0 and ramp(88) == 0.5 and ramp(112) == ramp(600) == 1
