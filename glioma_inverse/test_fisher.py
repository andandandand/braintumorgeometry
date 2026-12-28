import numpy as np
import torch

from fisher import contours, radii, physical, normalized, center_metric, render


def test_dimensionless_fisher_and_ratio():
    # sqrt(D*T)=6 mm and sqrt(rho*T)=3 imply a 4 mm² ratio.
    mu = torch.tensor([[6., 3., 15., -5., 25.]])
    out = physical(normalized(mu))
    torch.testing.assert_close(out, mu)
    assert torch.allclose((out[:, 0]/out[:, 1])**2, torch.tensor([4.]))


def test_spherical_solver_converges_and_orders_contours():
    series = []
    for h in (.2, .1, .05):
        tab = contours(np.array([1.5, 3.]), np.array([9., 12.]), h=h)
        assert tab.shape == (2, 2, 4)
        assert np.all(tab[..., 1] > tab[..., 0])
        assert np.all(tab[:, 1] > tab[:, 0])
        assert np.all(tab[1] > tab[0])
        series.append(tab)
    assert np.abs(series[2]-series[1]).max() < .08
    assert np.abs(series[2]-series[1]).max() < np.abs(series[1]-series[0]).max()


def test_table_grad_and_location():
    mu = torch.tensor([[6., 3., 0., 0., 0.]], requires_grad=True)
    table = torch.tensor(contours(np.linspace(1, 5, 9), np.linspace(6, 18, 13)), dtype=torch.float32)
    rad = radii(mu, table)
    torch.testing.assert_close(rad[0], table[2, 3])
    rad.sum().backward()
    assert mu.grad[0, :2].abs().min() > 0
    assert torch.isfinite(mu.grad).all()


def test_center_metric_and_render():
    m = torch.zeros(1, 2, 64, 64, 64)
    m[:, 0, 30:34, 30:34, 32:36] = 1
    m[:, 1, 24:40, 26:38, 28:40] = 1
    center, metric = center_metric(m)
    torch.testing.assert_close(center, torch.tensor([[6., 0., 0.]]))
    torch.testing.assert_close(torch.linalg.det(metric), torch.ones(1))
    center.requires_grad_()
    pred = render(center, metric, torch.tensor([[12., 22.]]))
    assert pred.shape == m.shape and (pred[:, 1] >= pred[:, 0]).all()
    pred[:, :, :, :, 34:].sum().backward()
    assert center.grad[0, 0] > 0
