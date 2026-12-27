import numpy as np
import torch
from cv.data import folds, reduce_volume, restore
from cv.model import UNet, infer, starts, region


def test_folds():
    f=folds()
    assert len(f)==5
    assert sorted(i for _,hold in f for i in hold)==list(range(20))
    for tr,hold in f:
        assert len(tr)==16 and len(hold)==4 and not set(tr)&set(hold)


def test_native_grid():
    a=np.zeros((15,18,24),dtype=np.float32)
    a[6:8,8:10,10:12]=1
    b=reduce_volume(a)
    assert b.shape==(8,9,12) and b[3,4,5]==1
    y=restore(torch.tensor(b),a.shape)
    assert tuple(y.shape)==a.shape
    assert np.array_equal(np.argwhere(y.numpy()>.4),np.argwhere(a))


def test_inference_coverage():
    for length in (64,78,120):
        coverage=np.zeros(length)
        for pos in starts(length,64):
            coverage[pos:pos+64]+=1
        assert coverage.min()>=1
    img=torch.randn(4,21,24,29)
    y=infer(lambda x:x[:,:1],img,patch=16)
    torch.testing.assert_close(y,img[0].sigmoid())


def test_unet_and_gradient():
    x=torch.randn(2,4,16,16,16)
    net=UNet(8)
    y=net(x)
    assert y.shape==(2,1,16,16,16)
    region(y,torch.zeros_like(y)).backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters())
