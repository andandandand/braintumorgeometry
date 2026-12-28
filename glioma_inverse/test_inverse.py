import numpy as np
import pytest
import torch

from fisher import normalized, render
from inverse import features, compare_geometry, dice, batches, ARMS
from trials import table_for


def test_features_use_masks_and_xyz():
    m = torch.zeros(2, 2, 64, 64, 64)
    m[:, :, 30:34, 30:34, 32:36] = 1
    image, sizes, center = features(m)
    assert image.shape == (2, 1, 32, 32, 32)
    assert torch.isfinite(sizes).all()
    torch.testing.assert_close(center[0], torch.tensor([6., 0., 0.]))
    torch.testing.assert_close(dice(m, m), torch.ones(2, 2))
    other = m.clone()
    other[:, 0] = 0
    assert (dice(other, m)[:, 0] == 0).all()


def test_matched_schedule():
    assert torch.equal(batches(1024, 99), batches(1024, 99))
    assert not torch.equal(batches(1024, 99), batches(1024, 98))


def test_mask_only_mode_removes_size_and_location_inputs():
    m = torch.zeros(1, 2, 64, 64, 64)
    m[:, :, 30, 30, 30] = 1
    m[:, 1, 31, 31, 31] = 1
    image, = features(m, plain=True)
    assert image.shape == (1, 1, 64, 64, 64)
    assert image[0, 0, 30, 30, 30] == 1
    assert image[0, 0, 31, 31, 31] == pytest.approx(1/3)


@pytest.fixture(scope="module")
def table():
    return table_for("train")


@pytest.mark.parametrize("arm", ARMS[1:])
def test_gradients_reach_mu_and_seed(arm, table):
    m = torch.eye(3)[None]
    target = render(torch.zeros(1, 3), m, torch.tensor([[14., 24.]]), n=32)
    z = normalized(torch.tensor([[6., 3., 1., 2., -2.]])).requires_grad_()
    loss = compare_geometry(z, m, table, target, arm)
    loss.backward()
    assert loss > 0 and torch.isfinite(z.grad).all()
    assert z.grad[:, :2].abs().min() > 0 and z.grad[:, 2:].norm() > 0
