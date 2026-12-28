import numpy as np
import torch

from variable import sampled_radii, thresholds
from fisher import contours


def test_variable_density_cutoffs_and_linear_interpolation():
    pairs = thresholds(500, 94)
    assert torch.equal(pairs, thresholds(500, 94))
    assert .50 <= pairs[:, 0].min() < pairs[:, 0].max() <= .85
    assert .05 <= pairs[:, 1].min() < pairs[:, 1].max() <= .50
    ct = torch.tensor([[.625, .125], [.75, .275]])
    rs = torch.arange(33).float()[None].repeat(2, 1)
    torch.testing.assert_close(sampled_radii(rs, ct), torch.tensor([[23., 3.], [28., 9.]]))


def test_arbitrary_solver_cutoffs():
    a = contours(np.array([2.]), np.array([10.]), levels=(.60, .65, .70))
    assert a.shape == (1, 1, 3) and np.all(np.diff(a[0, 0]) < 0)
