"""Batched surface geometry objectives for isotropic cubic training patches."""
import torch
from torch import Tensor

from split_loss import box_pyramid, split_maps, surface_area


def _log_descriptors(grids, width_mm):
    """Log soft count and log partition sums at orders 2 and 3, per pair and scale."""
    root = grids[0].flatten(2)
    denom = torch.where(root > 0, root, 1.)
    rows = []
    for grid in grids[1:]:
        side_mm = width_mm / grid.shape[-1]
        mass = grid.flatten(2)
        mu = mass / denom
        count = -torch.expm1(-mass / (.5 * side_mm**2)).sum(-1)
        rows.append(torch.stack((count, mu.square().sum(-1), mu.pow(3).sum(-1)), -1))
    # Mask before log so an absent surface has a finite backward pass.
    return torch.where(root.unsqueeze(-1) > 0, torch.stack(rows, -2), 1.).log()


def auxiliary(prob: Tensor, target: Tensor, arm: str, spacing=2.0, levels=4) -> Tensor:
    """Average over non-root grids and [B,C] pairs, counting empty pairs as zero.

    Both fields are [B,C,D,H,W]. Spacing is the isotropic voxel side in mm.
    FP16/BF16 inputs use FP32 differences. All box reductions use FP64.
    """
    if arm not in ("global", "aligned", "split"):
        raise ValueError(f"unknown geometry arm {arm!r}")
    if prob.shape != target.shape or prob.device != target.device:
        raise ValueError("probabilities and targets must have matching shapes and devices")
    if prob.ndim != 5 or len(set(prob.shape[-3:])) != 1:
        raise ValueError("expected cubic [B,C,D,H,W] fields")
    dtype = torch.float64 if prob.dtype == torch.float64 else torch.float32

    def pyramid(field):
        return box_pyramid(surface_area(field.to(dtype), (spacing,)*3), levels)

    a, b = pyramid(prob), pyramid(target)
    if arm == "split":
        maps = split_maps(a, b)
        return torch.stack([x.sum((-3, -2, -1)) for x in maps]).mean().to(dtype)

    valid = (a[0] > 0) & (b[0] > 0)
    if arm == "aligned":
        den_a, den_b = torch.where(valid, a[0], 1.), torch.where(valid, b[0], 1.)
        per_pair = torch.stack([(x/den_a - y/den_b).abs().sum((-3, -2, -1))
                                for x, y in zip(a[1:], b[1:])]).mean(0)
    else:
        width_mm = prob.shape[-1] * spacing
        gap = (_log_descriptors(a, width_mm) - _log_descriptors(b, width_mm)).abs()
        huber = torch.where(gap < 1., .5*gap.square(), gap - .5)
        per_pair = .5 * (huber[..., 0].mean(-1) + huber[..., 1:].mean((-2, -1)))
    return torch.where(valid[..., 0, 0, 0], per_pair, 0.).mean().to(dtype)
