import numpy as np
import pytest

from boundary.evaluate import summarize, paired_metrics, ARMS
from cv.data import folds


def test_identical_and_empty():
    a = np.zeros((24,24,24),bool)
    a[6:18,8:15,10:21] = True
    s = paired_metrics(a,a)
    assert s["dice"] == 1 and s["local_error"] == 0
    assert s["rough_error"] == s["rough_bias"] == 0
    t = paired_metrics(a & False, a)
    assert t["rough_error"] is None and t["rough_bias"] is None
    assert t["local_error"] == 1 and t["empty"]==1


def test_validate_pairing_and_sign():
    sample = np.zeros((18,18,18),bool)
    sample[4:14,4:14,4:14] = True
    m = paired_metrics(sample,sample)
    rows = [dict(index=i,fold=k,arm=a,**m) for k,(_,hold) in enumerate(folds(),1)
            for i in hold for a in ARMS]
    for r in rows:
        r["rough_error"] = r["index"] + float(r["arm"]=="base")
    res = summarize(rows[::-1])
    d = res["split_minus_base"]["rough_error"]
    assert d["mean"] == -1 and d["wins"]==20 and d["ci95"]==[-1,-1]
    with pytest.raises(ValueError):
        summarize(rows[:-1])
    with pytest.raises(ValueError):
        summarize(rows+[rows[0]])
    rows[0]["fold"] = 4
    with pytest.raises(ValueError):
        summarize(rows)
