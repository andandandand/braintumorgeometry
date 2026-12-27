"""Small CPU exercises of the same optimizer, resume and integrity paths."""
import random
import numpy as np
import pytest
import torch
from miccai import train


def setup(seed):
    train.seed_all(seed)
    net = torch.nn.Sequential(torch.nn.Conv3d(4, 1, 1), torch.nn.Dropout(0.2))
    opt, sched = train.optimizer(net, 12)
    return net, opt, sched


def step(net, opt, sched):
    x = torch.randn(2, 4, 5, 5, 5) * np.random.rand() + random.random()
    y = (x[:, :1] > 0.5).float()
    return train.update(net, opt, sched, x, y)


def test_separate_resume_matches_optimizer_clock_and_all_rng(tmp_path):
    net, opt, sched = setup(17)
    step(net, opt, sched)
    path = tmp_path / "state.pt"
    meta = {"manifest": "a", "patch": 5}
    train.save(path, net, opt, sched, 1, meta)
    expectation = [step(net, opt, sched) for _ in range(3)]
    final = train.snapshot(net, opt, sched, 4, meta)
    restarted = setup(42)
    assert train.restore(path, *restarted, meta) == 1
    assert [step(*restarted) for _ in range(3)] == expectation
    train.same(final, train.snapshot(*restarted, 4, meta))
    assert path.stat().st_mode & 0o777 == 0o600
    for changes in ({"manifest": "b"}, {"patch": 7}):
        with pytest.raises(ValueError):
            train.restore(path, *restarted, {**meta, **changes})


def test_reject_bad_update_and_state_drift():
    net, opt, sched = setup(0)
    with pytest.raises(FloatingPointError):
        train.update(net, opt, sched, torch.full((2, 4, 3, 3, 3), float('nan')),
                     torch.zeros(2, 1, 3, 3, 3))
    with pytest.raises(ValueError):
        train.same({"k": [torch.ones(1)]}, {"k": [torch.zeros(1)]})
    with pytest.raises(ValueError):
        train.same({"k": [torch.ones(1)]}, {"k": [torch.ones(1), 2]})
    with pytest.raises(ValueError):
        train.same(torch.ones(1), torch.ones(1).double())


def test_overfit_cannot_hide_a_bad_patch_behind_mean():
    target = torch.ones(2, 1, 1, 1, 20)
    pred = target.clone()
    pred[1, ..., :3] = 0
    values = train.dice(pred, target)
    assert values.mean() > .95 > values.min()
    assert train.dice(torch.zeros_like(target), target).sum() == 0
