"""Analytic controls and gradient checks independent of patient data."""
import pytest
import torch

from shape_study import losses


def sphere(n=41, r=11):
    t = torch.arange(n, dtype=torch.float64) - n//2
    z,y,x = torch.meshgrid(t,t,t,indexing="ij")
    return ((x*x+y*y+z*z) <= r*r)[None,None].double()


def test_mean_curvature_sign_units_and_plane():
    y = sphere()
    h = losses.mean_curvature(y)
    # The binary pole is a one-voxel step. Check the full digital shell
    # and, separately, the pole of a subvoxel-sampled radial profile.
    t = torch.arange(-20,21,dtype=torch.float64)
    r = torch.linalg.vector_norm(torch.stack(torch.meshgrid(t,t,t,indexing="ij")),dim=0)
    assert h[0,0][(r-11).abs()<.5].mean().item() == pytest.approx(1/11,abs=.003)
    soft = losses.mean_curvature((11.5-r).clamp(0,1)[None,None])
    assert soft[0,0,20,20,31].item() == pytest.approx(1/11,abs=.003)
    assert torch.allclose(losses.mean_curvature(1-y), -h, atol=1e-10)
    y.zero_()
    y[..., :21] = 1
    assert abs(losses.mean_curvature(y)[0,0,20,20,20].item()) < .003


def test_smoothing_matches_physical_reference():
    from scipy.ndimage import gaussian_filter
    import numpy as np
    y = sphere(23,9)
    for sigma in (1., 2., 4.):
        q = losses.smooth(y,sigma)
        expected = gaussian_filter(y[0,0].numpy(),sigma,mode="nearest",truncate=4)
        np.testing.assert_allclose(q[0,0].numpy(),expected,atol=2e-12)


def test_roughness_is_fractional_area_loss_and_keeps_scale_errors_separate():
    small, large = sphere(r=5), sphere(r=14)
    r = losses.roughness_curve(torch.cat([small,large]))
    assert r.shape == (2,1,2)
    assert (r[:,:,1] > r[:,:,0]).all() and (r[0] > r[1]).all()
    assert ((r > 0) & (r < 1)).all()
    assert losses.roughness_loss(small,large).item() == pytest.approx((r[0]-r[1]).abs().mean().item())


@pytest.mark.parametrize("kind",["curvature","roughness"])
def test_identity_flat_masks_per_pair_weighting_and_gradients(kind):
    loss = getattr(losses,kind+"_loss")
    y = sphere(21,6)
    assert loss(y,y).item() == 0
    p = (.08 + .84*sphere(21,4)).requires_grad_()
    value = loss(p,y)
    assert torch.isfinite(value) and value > 0
    grad, = torch.autograd.grad(value,p)
    assert torch.isfinite(grad).all() and grad.norm() > 0
    # Finite difference along a direction that changes the radius locally.
    direction = sphere(21,5)-sphere(21,3)
    eps = 1e-6
    numerical = (loss(p+eps*direction,y) - loss(p-eps*direction,y))/(2*eps)
    assert (grad*direction).sum().item() == pytest.approx(numerical.item(),rel=1e-4,abs=1e-7)
    mixed = torch.cat([p.detach(),p.detach(),torch.zeros_like(p)]).requires_grad_()
    total = loss(mixed,torch.cat([y,0*y,y]))
    assert total.item() == pytest.approx(value.item()/3)
    total.backward()
    assert torch.isfinite(mixed.grad).all() and mixed.grad[1:].count_nonzero()==0
    assert loss(p.bfloat16(),y.bool()).dtype == torch.float32
    assert loss(1-p,1-y).item() == pytest.approx(value.item(),abs=1e-9)
    assert loss(p.flip(3),y.flip(3)).item() == pytest.approx(value.item(),abs=1e-9)


def test_equal_roughness_can_hide_local_displacement():
    y = sphere(31,7)
    a = torch.roll(y,3,dims=-1)
    assert losses.roughness_loss(a,a.flip(-1)) < 1e-10
    assert losses.curvature_loss(a,a.flip(-1)) > 0
