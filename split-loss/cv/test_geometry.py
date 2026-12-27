"""Data-free checks against the original phantom experiment and analytic controls."""
import pytest
import torch

from cv.geometry import auxiliary
from phantoms import lobulated, objectives
from split_loss import SurfaceSplitLoss, box_pyramid, surface_area

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ARMS = ("global", "aligned", "split")


def test_phantom_reference():
    g = lobulated(0, device=DEVICE)
    p = lobulated(0, offset=-3., device=DEVICE)
    losses, _, _, a, b = objectives(p, g)
    aligned = torch.stack([(x/a[0] - y/b[0]).abs().sum()
                           for x, y in zip(a[1:], b[1:])]).mean()
    expected = {"global": .5*(losses["count"] + losses["moments"]),
                "aligned": aligned, "split": losses["split"]}
    for arm, value in expected.items():
        torch.testing.assert_close(auxiliary(p, g, arm, spacing=1., levels=5),
                                   value, rtol=1e-10, atol=1e-13)


def test_global_physical_box_length_and_huber_tail():
    # Scaling the amplitude changes the raw count while preserving the moments.
    g = torch.zeros(1, 1, 64, 64, 64, device=DEVICE, dtype=torch.float64)
    g[..., 16:48] = 1
    p = g * .01
    def counts(field):
        grids = box_pyramid(surface_area(field, (2.,)*3), 4)
        return torch.stack([(-torch.expm1(-x/(.5*mm**2))).sum()
                            for x, mm in zip(grids[1:], (64, 32, 16, 8))])
    gaps = (counts(g).log() - counts(p).log()).abs()
    assert (gaps > 1).all()
    torch.testing.assert_close(auxiliary(p, g, "global"), .5*(gaps - .5).mean())


@pytest.mark.parametrize("arm", ARMS)
def test_batch_channels_and_empty_gradients(arm):
    p = torch.zeros(2, 2, 16, 16, 16, device=DEVICE)
    p[0, :, 3:10, 4:13, 1:6] = 1
    g = torch.zeros_like(p, dtype=torch.bool)
    g[:, 0, 5:14, 3:9, 2:10] = True
    p.requires_grad_()
    value = auxiliary(p, g, arm, levels=3)
    assert value.ndim == 0 and value.dtype == torch.float32 and value > 0
    single = auxiliary(p[:1, :1], g[:1, :1], arm, levels=3)
    torch.testing.assert_close(value, single / 4)
    if arm == "split":
        torch.testing.assert_close(value, SurfaceSplitLoss(levels=3, spacing=(2.,)*3)(p, g))
    value.backward()
    assert torch.isfinite(p.grad).all() and p.grad[0, 0].abs().sum() > 0
    assert torch.count_nonzero(p.grad[1]) == torch.count_nonzero(p.grad[:, 1]) == 0
