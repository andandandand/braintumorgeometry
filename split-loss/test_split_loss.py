"""Numerical checks. Run with python -m pytest -q. CUDA is used when available."""
import math
import pytest
import torch

import split_loss as sl

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
D = dict(device=DEVICE, dtype=torch.float64)


def example():
    return (torch.tensor([[[[[[4,4,0,0,0,0,0,0],[2,2,2,2,0,0,0,0]]]]]], **D)/16,
            torch.tensor([[[[[[4,2,2,0,0,0,0,0],[4,2,2,0,0,0,0,0]]]]]], **D)/16)


def test_same_histogram_different_split():
    # The global multiset is identical, and even the two parent totals agree.
    p, g = example()
    assert torch.equal(p.flatten().sort().values, g.flatten().sort().values)
    assert torch.equal(p.sum(-1), g.sum(-1))
    e = sl.level_energy(p, g, eps=0.)
    assert e.shape == p.shape[:-1]
    torch.testing.assert_close(e, torch.full_like(e, math.log(9/8)/8), atol=1e-14, rtol=0)


def test_quadrature_and_gradients():
    torch.manual_seed(34)
    p = torch.rand(1,1,1,1,7,8, **D)
    g = torch.rand_like(p)
    p[0,0,0,0,1,:3] = 0
    g[0,0,0,0,2,:5] = 0
    p, g = (p / p.sum()).requires_grad_(), g/g.sum()
    z = torch.linspace(-22, 32, 1801, **D)
    def curve(x):
        a = x.unsqueeze(-1)
        b = a.sum(-2)
        return (a * torch.exp(-z.exp()*a)).sum(-2) - b*torch.exp(-z.exp()*b)
    expect = torch.trapezoid((curve(p)-curve(g)).square(),z) * 2/(p+g).sum(-1)
    actual = sl.level_energy(p,g,eps=0)
    torch.testing.assert_close(actual, expect, atol=1e-13, rtol=1e-11)
    # Derivatives at strictly positive rates avoid ambiguity at the boundary.
    grad_a, grad_b = [torch.autograd.grad(x.sum(),p)[0] for x in (actual,expect)]
    torch.testing.assert_close(grad_a[p>0],grad_b[p>0],atol=2e-10,rtol=1e-9)
    assert torch.isfinite(grad_a).all()


def test_terminal_siblings_are_unordered():
    p, _ = example()
    assert sl.level_energy(p, p.flip(-1)).sum().item() < 1e-14


def test_surface_area_spacing_and_pyramid():
    # A linear ramp along x has derivative 1/6 mm^-1, with half at both edges.
    a = torch.arange(4, **D).view(1,1,1,1,4).expand(1,1,4,4,4)/3
    area = sl.surface_area(a, spacing=(1.,3.,2.), delta=1e-3)
    expected = 6 * (math.hypot(1/6,1e-3)-1e-3)
    assert area[0,0,1,1,2].item() == pytest.approx(expected)
    assert area[0,0,1,1,0].item() == pytest.approx(6*(math.hypot(1/12,1e-3)-1e-3))
    levels = sl.box_pyramid(area,2)
    assert [a.shape[-1] for a in levels] == [1,2,4]
    for m in levels:
        torch.testing.assert_close(m.sum(), area.sum())


def test_independent_batch_channels_symmetry_and_scale():
    torch.manual_seed(2)
    a = torch.rand(2,2,8,8,8, **D)
    b = torch.rand_like(a)
    loss = sl.SurfaceSplitLoss(levels=2, reduction="none")
    dist = loss(a,b)
    assert dist.shape == (2,2)
    torch.testing.assert_close(dist,loss(b,a))
    torch.testing.assert_close(dist[0,1],loss(a[:1,1:],b[:1,1:]).squeeze())
    assert loss(a,a).abs().max() < 1e-13
    assert (dist>0).all()
    # Changing units of length rescales masses uniformly when delta changes too.
    alt = sl.SurfaceSplitLoss(levels=2,spacing=(2,2,2),delta=5e-5,reduction="none")
    torch.testing.assert_close(dist,alt(a,b),atol=1e-12,rtol=1e-10)


def test_empty_interfaces_safe_for_backward():
    p = torch.zeros(3,1,8,8,8,**D)
    p[1,:,2:5,3:5,2:7] = 1
    g = p.flip(0).roll(1,0)
    p.requires_grad_()
    e = sl.SurfaceSplitLoss(levels=2, reduction="none")(p,g)
    assert torch.equal(e,torch.zeros_like(e))
    e.sum().backward()
    assert torch.equal(p.grad,torch.zeros_like(p))


def test_end_to_end_gradcheck():
    torch.manual_seed(55)
    p = torch.rand(1,1,4,4,4,**D,requires_grad=True)
    g = torch.rand_like(p)
    fn = sl.SurfaceSplitLoss(levels=2)
    assert torch.autograd.gradcheck(lambda x: fn(x,g), (p,), fast_mode=True)


def test_optimization_step_and_mixed_precision():
    torch.manual_seed(18)
    p = torch.rand(1,1,16,16,16,device=DEVICE,requires_grad=True)
    g = (torch.rand_like(p)>.6).to(torch.bool)
    fn = sl.SurfaceSplitLoss(levels=3)
    e = fn(p,g)
    e.backward()
    assert torch.isfinite(p.grad).all() and p.grad.norm()>0
    assert fn((p-.25*p.grad).clamp(0,1),g)<e
    pb = p.detach().bfloat16().requires_grad_()
    fn(pb,g).backward()
    assert torch.isfinite(pb.grad).all() and pb.grad.norm()>0


def test_invalid_grids():
    with pytest.raises(ValueError):
        sl.SurfaceSplitLoss(levels=0)
    with pytest.raises(ValueError):
        sl.SurfaceSplitLoss(spacing=(1,0,1))
    with pytest.raises(ValueError):
        sl.SurfaceSplitLoss(levels=3)(torch.zeros(1,1,5,8,8),torch.zeros(1,1,5,8,8))
    with pytest.raises(ValueError):
        sl.SurfaceSplitLoss(levels=2)(torch.zeros(1,1,8,8,8),torch.zeros(1,2,8,8,8))
