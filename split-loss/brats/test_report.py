"""Subject-clustered comparisons, no patient records."""
import numpy as np
from brats.report import preference, interval


def test_ties_and_independent_subjects():
    a = np.array([[0.,2.,3.],[2.,2.,2.]])
    b = np.array([[1.,2.+1e-14,4.],[1.,1.,1.]])
    rates = preference(a,b)
    np.testing.assert_allclose(rates,[1/6,1])
    summary = interval(rates)
    np.testing.assert_allclose([summary["mean"],summary["low"],summary["high"]],[7/12,1/6,1])
    assert interval(np.ones(20)) == dict(mean=1.,low=1.,high=1.)
