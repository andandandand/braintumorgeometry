"""Analytic gradient controls and checks against the existing split arm."""
import math

import pytest
import torch

from shape_study.train import objective as original
from combined.train import calibrated_weights, objective


def test_equal_component_norms_and_true_joint_calibration():
    # Orthogonal gradients. Raw curvature is four times stronger.
    b = torch.tensor([2., 4., 8., 10.])
    s = torch.tensor([[2., 0.]]).repeat(4, 1)
    c = torch.tensor([[0., 8.]]).repeat(4, 1)
    weights, med = calibrated_weights(b,s,c)
    assert med == pytest.approx(dict(base=6.,split=2.,curvature=8.,combined=math.sqrt(8)))
    assert weights == pytest.approx(dict(split=.3,combined=.6/math.sqrt(8)))
    # Fully aligned gradients require a smaller coefficient.
    weights, med = calibrated_weights(b,s,4*s)
    assert weights['combined'] == pytest.approx(.15)
    assert med['combined'] == 4.
    # A perfectly cancelled sum must not silently disable the shape loss.
    for bad in (-4*s, c*0., c*float('nan')):
        with pytest.raises(ValueError):
            calibrated_weights(b,s,bad)


def test_midpoint_median_of_paired_norms_not_norm_of_average_gradients():
    strengths = torch.tensor([1., 5., 3., 12.])
    g = torch.tensor([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])*strengths[:,None]
    weights, med = calibrated_weights(torch.ones(4),g,g.flip(1))
    assert med["split"] == med["curvature"] == 4.
    assert med["combined"] == pytest.approx(4.*math.sqrt(2))
    assert weights["combined"] == pytest.approx(.1/(4.*math.sqrt(2)))


def test_combination_adds_both_geometry_gradients_and_only_one_baseline():
    y = torch.zeros(2,1,16,16,16)
    y[0,0,3:11,4:13,2:14] = 1
    d = 1-2*y
    z = torch.randn(y.shape, generator=torch.Generator().manual_seed(7), requires_grad=True)
    split, s = original(z,y,d,"split",.25,levels=3)
    _, c = original(z,y,d,"curvature",1.,levels=3)
    assert torch.equal(split,objective(z,y,d,"split",.25,ratio=3.,levels=3)[0])
    combined, aux = objective(z,y,d,"combined",.25,ratio=3.,levels=3)
    assert s > 0 and c > 0
    torch.testing.assert_close(aux, s+3*c)
    torch.testing.assert_close(combined,split+.75*c)
    grad, = torch.autograd.grad(combined,z)
    reference, = torch.autograd.grad(split+.75*c,z)
    torch.testing.assert_close(grad,reference,atol=2e-8,rtol=1e-4)
    assert torch.isfinite(grad).all()
    with pytest.raises(ValueError):
        objective(z,y,d,"other",.25,ratio=1.)


def test_quarter_strength_matches_calibration_and_optimization():
    from combined.train import fold_loss

    s = torch.tensor([[2., 0.]]).repeat(4, 1)
    c = torch.tensor([[0., 8.]]).repeat(4, 1)
    b = torch.full((4,), 6.)
    weights, med = calibrated_weights(b, s, c, fraction=.25)
    assert med["combined"] == pytest.approx(math.sqrt(4.25))
    assert weights["split"] == pytest.approx(.3)
    assert weights["combined"] * med["combined"] == pytest.approx(.6)
    loss = fold_loss(med, fraction=.25)
    assert loss.keywords["ratio"] == pytest.approx(.0625)
    assert loss.keywords["ratio"] * med["curvature"] / med["split"] == pytest.approx(.25)
    # Opposing equal-strength gradients cancel at 1.0, but not at 0.25.
    _, med = calibrated_weights(b, s, -4*s, fraction=.25)
    assert med["combined"] == pytest.approx(1.5)
    assert fold_loss(med).keywords["ratio"] == pytest.approx(.25)
    for invalid in [0., -1., float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            calibrated_weights(b, s, c, fraction=invalid)
        with pytest.raises(ValueError):
            fold_loss(med, fraction=invalid)
