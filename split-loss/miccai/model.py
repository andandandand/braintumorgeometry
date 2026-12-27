"""Full-resolution whole-tumor segmentation and image-only reconstruction."""
from itertools import product

import torch
from torch import nn
import torch.nn.functional as F


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, padding=1, bias=False),
        nn.InstanceNorm3d(cout, affine=True), nn.SiLU(),
        nn.Conv3d(cout, cout, 3, padding=1, bias=False),
        nn.InstanceNorm3d(cout, affine=True), nn.SiLU(),
    )


def _pool(x):
    """Non-overlapping 2³ maxima with deterministic CUDA backward.

    Flatten each block in Z,Y,X order so max routes ties to the same
    first voxel as max_pool3d. Keep channels contiguous for the next conv.
    """
    b, c, z, y, w = x.shape
    blocks = x.reshape(b, c, z//2, 2, y//2, 2, w//2, 2)
    blocks = blocks.permute(0, 2, 4, 6, 3, 5, 7, 1).flatten(4, 6)
    return blocks.max(dim=4).values.permute(0, 4, 1, 2, 3)


class UNet(nn.Module):
    """Four MRI inputs, four resolution stages and one foreground logit."""

    def __init__(self, width=32):
        super().__init__()
        w = [width * 2**i for i in range(4)]
        self.enc = nn.ModuleList(_block(a, b) for a, b in zip([4] + w, w))
        self.up = nn.ModuleList(nn.ConvTranspose3d(a, b, 2, stride=2)
                                for a, b in zip(w[:0:-1], w[-2::-1]))
        self.dec = nn.ModuleList(_block(2*a, a) for a in w[-2::-1])
        self.head = nn.Conv3d(width, 1, 1)

    def forward(self, x):
        if x.ndim != 5 or x.shape[1] != 4 or any(n % 8 for n in x.shape[-3:]):
            raise ValueError("Expected B,4,Z,Y,X with each spatial side divisible by eight")
        skips = []
        for i, enc in enumerate(self.enc):
            x = enc(_pool(x) if i else x)
            skips.append(x)
        for up, dec, skip in zip(self.up, self.dec, skips[-2::-1]):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x)


def region(logits, y):
    """Average patchwise soft Dice loss and voxelwise binary cross entropy."""
    if logits.shape != y.shape or logits.ndim != 5 or logits.shape[1] != 1:
        raise ValueError("Expected matching B,1,Z,Y,X logits and targets")
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    y = y.to(logits.dtype)
    p = logits.sigmoid()
    axes = (-3, -2, -1)
    dice = (2 * (p*y).sum(axes) + 1e-5) / ((p+y).sum(axes) + 1e-5)
    return 0.5 * (1 - dice.mean() + F.binary_cross_entropy_with_logits(logits, y))


@torch.inference_mode()
def infer(net, img, patch=96, window_batch=2):
    """Return Z,Y,X foreground probabilities on the original image grid.

    Pad only on high faces for an exact half-patch stride, so the first
    voxel retains its original world location. Never crop to a reference.
    """
    if img.ndim != 4 or img.shape[0] != 4 or not img.numel():
        raise ValueError("Expected a nonempty 4,Z,Y,X image")
    if patch < 2 or patch % 2 or window_batch < 1:
        raise ValueError("Expected a positive even patch and positive batch size")
    shape = img.shape[-3:]
    stride = patch // 2
    pad = [max(patch - n, (-n) % stride) for n in shape]
    if any(pad):
        img = F.pad(img, tuple(v for n in reversed(pad) for v in (0, n)))
    size = img.shape[-3:]
    starts = [range(0, n - patch + 1, stride) for n in size]
    tiles = [tuple(slice(i, i + patch) for i in coords) for coords in product(*starts)]
    total = img.new_zeros(size, dtype=torch.float32)
    count = torch.zeros_like(total)
    finite = torch.isfinite(img).all()
    training = net.training
    net.eval()
    try:
        for i in range(0, len(tiles), window_batch):
            group = tiles[i:i + window_batch]
            batch = torch.stack([img[(slice(None),) + s] for s in group]).float()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=img.is_cuda):
                logits = net(batch.contiguous(memory_format=torch.channels_last_3d))
            if logits.shape != (len(group), 1, patch, patch, patch):
                raise ValueError("Network output must contain one logit per voxel")
            finite &= torch.isfinite(logits).all()
            for s, prob in zip(group, logits[:, 0].float().sigmoid()):
                total[s] += prob
                count[s] += 1
    finally:
        net.train(training)
    if not finite:
        raise FloatingPointError("Nonfinite image or prediction")
    if not (count > 0).all():
        raise RuntimeError("Incomplete window coverage")
    return (total / count)[tuple(slice(n) for n in shape)]
