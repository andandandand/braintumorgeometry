"""Compact 3D U-Net and label-free whole-volume inference."""
from itertools import product

import torch
from torch import nn
import torch.nn.functional as F


def block(cin, cout):
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(4, cout), nn.SiLU(),
        nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(4, cout), nn.SiLU(),
    )


class UNet(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        w = [width * 2**i for i in range(4)]
        self.enc = nn.ModuleList(block(a, b) for a, b in zip([4]+w, w))
        self.up = nn.ModuleList(nn.ConvTranspose3d(a, b, 2, stride=2)
                                for a, b in zip(w[:0:-1], w[-2::-1]))
        self.dec = nn.ModuleList(block(2*a, a) for a in w[-2::-1])
        self.head = nn.Conv3d(width, 1, 1)

    def forward(self, x):
        skips = []
        for i, enc in enumerate(self.enc):
            x = enc(F.max_pool3d(x, 2) if i else x)
            skips.append(x)
        for up, dec, skip in zip(self.up, self.dec, skips[-2::-1]):
            x = dec(torch.cat([up(x), skip], 1))
        return self.head(x)


def region(logits, y):
    p = logits.sigmoid()
    axes = (-3, -2, -1)
    dice = (2 * (p*y).sum(axes) + 1e-5) / ((p+y).sum(axes) + 1e-5)
    return 0.5 * (1 - dice.mean() + F.binary_cross_entropy_with_logits(logits, y))


def starts(length, patch):
    if length < patch:
        raise ValueError("patch larger than scan")
    return sorted(set(range(0, length-patch+1, patch//2)) | {length-patch})


@torch.inference_mode()
def infer(net, img, patch=64):
    size = img.shape[-3:]
    tiles = [tuple(slice(i, i+patch) for i in xyz)
             for xyz in product(*(starts(n, patch) for n in size))]
    acc = img.new_zeros(size, dtype=torch.float32)
    count = torch.zeros_like(acc)
    for i in range(0, len(tiles), 4):
        group = tiles[i:i+4]
        batch = torch.stack([img[(slice(None),)+s] for s in group]).float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=img.is_cuda):
            probs = net(batch.contiguous(memory_format=torch.channels_last_3d)).float().sigmoid()
        for s, prob in zip(group, probs):
            acc[s] += prob[0]
            count[s] += 1
    return acc / count
