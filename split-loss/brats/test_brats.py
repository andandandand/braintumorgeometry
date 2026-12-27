"""Data-free checks for the real-mask perturbation study."""
import numpy as np
import pytest
import torch

from brats.study import perturbations, embed, compare, project, SCORE_KEYS


def phantom():
    z,y,x=np.ogrid[:42,:44,:46]
    return (((x-22)**2/14**2+(y-22)**2/12**2+(z-20)**2/11**2 < 1)
            | ((x-34)**2+(y-24)**2+(z-22)**2 < 8**2))


def test_pairs_no_wrapping_and_matching():
    g=embed(phantom(),96)
    v=perturbations(g)
    assert len(v)==24
    assert np.array_equal(v["mirror"],g[:,:,::-1])
    assert v["dilate"].sum()>g.sum()>v["erode"].sum()>0
    for ax,name in enumerate(("SI","AP","LR")):
        last=np.zeros_like(g)
        for mm in [1,2,4]:
            p,q=(v[f"{method}_{name}_{mm}"] for method in ("shift","focal"))
            assert p.sum()==g.sum()==q.sum()
            assert (p^g).sum()==(q^g).sum()>0
            assert np.all((q^g)[last])
            assert np.array_equal(np.take(p,range(mm,96),axis=ax),np.take(g,range(96-mm),axis=ax))
            last=q^g
    with pytest.raises(ValueError):
        embed(phantom(),24)


def test_reflection_and_attribution():
    g=embed(phantom(),96)
    dev="cuda" if torch.cuda.is_available() else "cpu"
    a=project(g,dev,levels=5)
    b=project(g[:,:,::-1],dev,levels=5)
    same=compare(a,a)
    assert max(abs(same[k]) for k in SCORE_KEYS)<1e-12
    diff=compare(b,a)
    assert diff["count"]<1e-24 and diff["moments"]<1e-24
    assert diff["aligned"]>0 and diff["split"]>0 and diff["sorted_gap"]<1e-9
    assert diff["k0"]<1e-12
    assert 0<diff["overlap_energy"]<=1+1e-12
    assert sum(diff[f"k{i}"] for i in range(5))/5==pytest.approx(diff["split"])
    from split_loss import SurfaceSplitLoss
    public=SurfaceSplitLoss(levels=5)(b.field,a.field)
    assert public.item()==pytest.approx(diff["split"],abs=1e-12)
