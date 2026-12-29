"""Parity of the tissue-only solver on irregular grids with internal holes."""
import numpy as np
import pytest
import torch

from glioma_twin.growth import simulate


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason="CUDA required"))])
@pytest.mark.parametrize("shape", [(17,21,23), (13,24,17)])
def test_tissue_replay(device, shape):
    rand = np.random.default_rng(42)
    mask = rand.random(shape) > .3
    mask[:, 4, :] = False
    c = rand.random(shape,dtype=np.float32)*mask
    d = (.03+.09*rand.random(shape,dtype=np.float32))*mask
    kwargs = dict(device=device, days=(0,1,3,7), regional=True, ensemble=3, seed=42, shuffle_seed=1042)
    a = simulate(c,d,mask,1.,**kwargs)
    b = simulate(c,d,mask,1.,**kwargs,tissue_only=True)
    assert a.keys() == b.keys()
    for key in a:
        np.testing.assert_array_equal(a[key],b[key],err_msg=key)
