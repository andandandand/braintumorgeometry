"""Synthetic full-resolution segmentation and spatial coverage checks."""
import inspect

import pytest
import torch
from torch import nn

from miccai.model import UNet, infer, region


@pytest.mark.parametrize("ties", [False, True])
def test_nonoverlapping_pool_preserves_values_and_first_max_gradients(ties):
    from miccai.model import _pool

    x = torch.randn(2, 5, 6, 8, 10)
    if ties:
        x.round_()
        x[:, 0].zero_()  # all eight voxels are tied in every block of channel zero
    x = x.contiguous(memory_format=torch.channels_last_3d).requires_grad_()
    expected = torch.nn.functional.max_pool3d(x, 2)
    actual = _pool(x)
    assert actual.is_contiguous(memory_format=torch.channels_last_3d)
    assert torch.equal(actual, expected)
    weights = torch.randn_like(expected)
    reference = torch.autograd.grad(expected, x, weights)[0]
    assert torch.equal(torch.autograd.grad(actual, x, weights)[0], reference)


def test_architecture_and_region_gradient():
    model = UNet()
    norms = [m for m in model.modules() if isinstance(m, nn.InstanceNorm3d)]
    assert [m.num_features for m in norms] == [
        32, 32, 64, 64, 128, 128, 256, 256, 128, 128, 64, 64, 32, 32]
    assert all(m.affine and not m.track_running_stats for m in norms)
    net = UNet(width=2).to(memory_format=torch.channels_last_3d)
    image = torch.randn(2, 4, 16, 16, 16).contiguous(memory_format=torch.channels_last_3d)
    logits = net(image)
    assert logits.shape == (2, 1, 16, 16, 16)
    target = torch.zeros_like(logits)
    target[0, :, 3:8, 2:10, 4:7] = 1
    loss = region(logits, target)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert net.head.weight.grad.abs().sum() > 0


def test_region_balances_per_patch_dice_and_bce_in_float32():
    logits = torch.zeros(2, 1, 2, 2, 2, dtype=torch.bfloat16)
    target = torch.zeros_like(logits)
    target[0] = 1
    value = region(logits, target)
    expected = (1 - ((8 + 1e-5) / (12 + 1e-5) + 1e-5 / (4 + 1e-5)) / 2
                + torch.tensor(2.).log()) / 2
    torch.testing.assert_close(value, expected)


class FirstChannel(nn.Module):
    def forward(self, image):
        assert not self.training and not torch.is_grad_enabled()
        return image[:, :1]


@pytest.mark.parametrize("shape", [(3, 5, 7), (15, 17, 24), (8, 8, 8)])
def test_landmarks_survive_padding_and_window_overlap(shape):
    assert list(inspect.signature(infer).parameters) == ["net", "img", "patch", "window_batch"]
    img = torch.full((4, *shape), -6.0)
    img[0, 0, 0, 0] = 5
    img[0, -1, -1, -1] = 7
    img[0, 2, 3, 1] = 9
    net = FirstChannel()
    p = infer(net, img, patch=8, window_batch=3)
    assert p.shape == shape and p.dtype == torch.float32 and net.training
    torch.testing.assert_close(p, img[0].sigmoid())
    assert torch.equal(p >= 0.50, img[0] >= 0)


def test_exact_half_stride_and_mean_of_probabilities():
    class Origin(nn.Module):
        def forward(self, x):
            return x[:, :1, :1, :1, :1].expand_as(x[:, :1])

    img = torch.arange(7.).expand(4, 4, 4, 7)
    a, b, c = torch.tensor([0., 2., 4.]).sigmoid()
    expected = torch.stack([a, a, (a+b)/2, (a+b)/2, (b+c)/2, (b+c)/2, c])
    for window_batch in (1, 3):
        actual = infer(Origin(), img, patch=4, window_batch=window_batch)
        torch.testing.assert_close(actual, expected.expand(4, 4, 7))


def test_inference_rejects_bad_channels_grids_and_nonfinite_results():
    img = torch.zeros(4, 4, 4, 4)
    for bad in (img[:3], img.unsqueeze(0), img[..., :0]):
        with pytest.raises(ValueError):
            infer(FirstChannel(), bad, patch=4)
    for kwargs in (dict(patch=3), dict(patch=0), dict(window_batch=0)):
        with pytest.raises(ValueError):
            infer(FirstChannel(), img, **kwargs)
    with pytest.raises(ValueError):
        infer(nn.Identity(), img, patch=4)
    with pytest.raises(FloatingPointError):
        infer(FirstChannel(), img + float("nan"), patch=4)
