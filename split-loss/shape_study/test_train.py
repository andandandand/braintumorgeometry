import torch
import pytest
from boundary.train import objective as original
from shape_study.train import objective, ARMS, calibrated_weights


def test_same_baseline_and_exact_split_objective():
    z=torch.randn(2,1,16,16,16,requires_grad=True)
    y=torch.zeros_like(z)
    y[0,0,4:11,4:11,4:11]=1
    d=1-2*y
    baseline=original(z,y,d,"base",0)[0]
    assert tuple(ARMS)==("split","curvature","roughness")
    for a in ARMS:
        total, aux=objective(z,y,d,a,.2,levels=3)
        assert aux>0 and torch.equal(total,baseline+.2*aux)
        if a=="split":
            assert torch.equal(total,original(z,y,d,a,.2,levels=3)[0])
        assert torch.isfinite(torch.autograd.grad(total,z)[0]).all()
    with pytest.raises(ValueError):
        objective(z,y,d,"other",1.)


def test_weights_use_training_only_ratio_of_medians():
    rows=torch.tensor([[2.,1.,2.,4.],[1.,2.,5.,3.],[6.,5.,4.,8.]])
    weights,medians=calibrated_weights(rows)
    assert medians["base"]==2
    assert weights==pytest.approx(dict(split=.1,curvature=.05,roughness=.05))
    with pytest.raises(ValueError):
        calibrated_weights(rows*0)
