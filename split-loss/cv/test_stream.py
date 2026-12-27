import torch

from cv.train import Stream, rate, STEPS


def test_reproducible_paired_sampling():
    z = torch.zeros(4, 78, 71, 72)
    z[:, 5:60, 6:68, 17:57] = 1
    y = torch.zeros(78, 71, 72, dtype=torch.bool)
    y[9:20, 7:12, 22:35] = True
    scans = {i: (z+i, y) for i in range(3)}
    s = Stream(scans, [0, 1])
    x, ref = s.batch(42)
    assert x.shape == (2, 4, 64, 64, 64) and ref[0].sum() > 0
    assert ref.shape == (2, 1, 64, 64, 64)
    assert x.max() <= 2
    s.batch(99)
    x2, ref2 = s.batch(42)
    assert torch.equal(x, x2) and torch.equal(ref, ref2)
    assert 0 < rate(STEPS) < rate(1)
