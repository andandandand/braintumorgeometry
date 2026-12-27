import numpy as np
from scipy import ndimage as ndi
import torch

from boundary.train import BatchStream, base_terms, distance_map, folds, objective


def test_sdf_matches_full_edt_at_crop_edge():
    y = np.zeros((62, 70, 65), bool)
    y[4:29,20:33,8:51] = True
    expected = (ndi.distance_transform_edt(~y)-ndi.distance_transform_edt(y)).clip(-20,20)/20
    np.testing.assert_allclose(distance_map(y), expected, atol=1e-6)
    assert distance_map(y)[15,32,12] < 0 and distance_map(y)[15,33,12] > 0


def test_dice_boundary_and_recovery_gradients():
    y = torch.zeros(2,1,16,16,16)
    y[0,0,2:10,2:10,2:10] = 1
    d = 1-2*y
    z = torch.zeros_like(y,requires_grad=True)
    dice, boundary = base_terms(z.sigmoid(),y,d)
    assert abs(float(dice.detach())-(1-(512/2560)/2)) < 1e-6
    assert boundary.item()==.25  # absent patch skipped
    v, aux = objective(z,y,d,"base",0)
    assert aux==0 and v==dice+boundary
    v.backward()
    assert z.grad[0,0,3,3,3]<0 and z.grad[0,0,0,0,0]>0
    assert torch.isfinite(z.grad).all()
    for arm in ("global","split"):
        z = torch.randn_like(y,requires_grad=True)
        loss, add = objective(z,y,d,arm,.2,levels=3)
        assert add>0
        loss.backward()
        assert torch.isfinite(z.grad).all()


def test_folds_and_aligned_crops():
    assert sorted(i for _,hold in folds() for i in hold)==list(range(20))
    for tr,hold in folds():
        assert len(tr)==16 and set(tr).isdisjoint(hold)
    y = torch.zeros(66,68,72,dtype=torch.bool)
    y[2:33,13:37,14:46]=1
    cases={i:(torch.stack([y.float()+i]*4),y,1.-2*y.float()) for i in range(3)}
    s=BatchStream(cases,[0,1])
    a=s.batch(57)
    assert all(torch.equal(x,w) for x,w in zip(a,s.batch(57)))
    x,y,d=a
    assert x.shape==(2,4,64,64,64) and x.max()<=2 and torch.equal(d<0,y.bool())
    assert torch.equal((x[:,:1]-y).flatten(1).std(1),torch.zeros(2))
