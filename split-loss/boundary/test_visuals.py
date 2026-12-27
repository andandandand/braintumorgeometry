import numpy as np
from boundary.visuals import largest, render, summarize_core
from boundary.evaluate import ARMS
from cv.data import folds


def test_keep_main_component_and_empty():
    a = np.zeros((36,36,36),bool)
    assert not largest(a).any()
    a[0,0,0]=1
    a[5:20,6:22,7:26]=1
    core=largest(a)
    assert not core[0,0,0] and core.sum()==a.sum()-1
    rgb=render(core, (0,36,0,36), 108)
    assert rgb.shape==(108,108,3) and np.isfinite(rgb).all()
    assert np.abs(rgb[40,48]-rgb[0,0]).max()>.15
    assert (rgb>=0).all() and (rgb<=1).all()


def test_main_component_patient_contrasts():
    rows=[dict(fold=k,arm=a,index=i,core_error=2.+(a=="global"))
          for k,(_,hold) in enumerate(folds(),1) for i in hold for a in ARMS]
    out=summarize_core(rows[::-1])
    assert out["split_minus_global"]["mean"]==-1
    assert out["split_minus_base"]["wins"]==0
