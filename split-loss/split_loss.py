"""A differentiable loss on local splits of normalized 3D surface mass.

Only PyTorch is required. Inputs are aligned probabilities, [B,C,D,H,W].
See README.md for the loss, global baselines, and known blind spots.
"""
from __future__ import annotations

from math import isfinite, prod

import torch
from torch import Tensor, nn


def _check_geometry(spacing, delta):
    if len(spacing) != 3 or not all(isfinite(s) and s > 0 for s in spacing):
        raise ValueError("spacing must contain positive finite z, y, x spacings")
    if not isfinite(delta) or delta <= 0:
        raise ValueError("delta must be positive and finite")


def surface_area(p: Tensor, spacing=(1., 1., 1.), delta=1e-4) -> Tensor:
    """Soft interface area in mm² per voxel. Replicate the image at the edges.

    Use centered derivatives so a left-right flip is an exact symmetry of
    the discretization. Promote half/bool data before finite differences.
    """
    _check_geometry(spacing, delta)
    if p.ndim != 5:
        raise ValueError("expected [batch, channels, depth, height, width]")
    if p.dtype != torch.float64:
        p = p.float()
    def centered(axis, step):
        # Slices give the same boundary values as replicate padding, without
        # the nondeterministic atomic adds of replication_pad3d_backward_cuda.
        n = p.shape[axis]
        u = torch.cat((p.narrow(axis, 0, 1), p, p.narrow(axis, n-1, 1)), axis)
        return (u.narrow(axis, 2, n) - u.narrow(axis, 0, n)) / (2*step)

    dz, dy, dx = (centered(i, h) for i, h in enumerate(spacing, start=2))
    s = dz.square() + dy.square() + dx.square()
    # Rationalize sqrt(s + delta²) - delta to avoid subtracting close values.
    return prod(spacing) * s / ((s + delta**2).sqrt() + delta)


def _children(m: Tensor) -> Tensor:
    b, c, z, y, x = m.shape
    return (m.reshape(b, c, z//2, 2, y//2, 2, x//2, 2)
            .permute(0, 1, 2, 4, 6, 3, 5, 7).flatten(-3))


def box_pyramid(area: Tensor, levels: int) -> list[Tensor]:
    """Raw area grids, root first. Pool once, then sum eight children at a time."""
    if not isinstance(levels, int) or levels < 1:
        raise ValueError("levels must be a positive integer")
    n = 2**levels
    if area.ndim != 5 or any(s < n or s % n for s in area.shape[-3:]):
        raise ValueError(f"all three spatial dimensions must be multiples of {n}")
    b, c, d, h, w = area.shape
    # FP64 reductions keep the total invariant across tensor orderings.
    leaf = area.reshape(b, c, n, d//n, n, h//n, n, w//n).sum((3, 5, 7), dtype=torch.float64)
    grids = [leaf]
    for _ in range(levels):
        grids.append(_children(grids[-1]).sum(-1))
    return grids[::-1]


def level_energy(p: Tensor, g: Tensor, eps: float = 1e-6) -> Tensor:
    """Exact integral per parent for normalized child masses [B,C,Z,Y,X,8].

    Each channel of each field is normalized *globally*. This function
    must not renormalize children to sum to one per parent. Set eps=0 for
    the unregularized denominator used in the analytical examples.
    """
    if p.shape != g.shape or p.ndim != 6 or p.shape[-1] != 8:
        raise ValueError("expected two [B,C,Z,Y,X,8] tensors with matching shape")
    if eps < 0 or not isfinite(eps):
        raise ValueError("eps must be finite and nonnegative")
    p, g = p.double(), g.double()
    a, b = p.sum(-1, keepdim=True), g.sum(-1, keepdim=True)
    total = a + b
    # Integrating over d(log t) permits a common rescaling of the rates.
    # This keeps logs small without changing the signed coefficients.
    x = torch.cat((p, b, g, a), -1)
    rates = x / torch.where(total > 0, total, 1.)
    coeff = torch.cat((p, b, -g, -a), -1)
    pair = rates.unsqueeze(-1) + rates.unsqueeze(-2)
    # Both rates zero -> both coefficients zero. Keep the one-zero terms
    # in the graph because their one-sided derivatives need not be zero.
    kernel = torch.where(pair > 0, pair, 1.).log()
    norm2 = -(coeff.unsqueeze(-1) * coeff.unsqueeze(-2) * kernel).sum((-2, -1))
    weight = (total.squeeze(-1)/2 + eps/prod(p.shape[2:5])) / (1 + eps)
    return norm2.clamp_min(0.) / torch.where(weight > 0, weight, 1.)


def split_maps(pred: list[Tensor], ref: list[Tensor], eps=1e-6) -> list[Tensor]:
    """Per-parent penalties from two raw box pyramids, coarse to fine.

    If either surface is entirely absent the conditional shape is undefined.
    Such sample/channel pairs contribute zero, including zero gradients.
    """
    if len(pred) != len(ref) or len(pred) < 2:
        raise ValueError("both pyramids must contain a root and matching refinements")
    a, b = pred[0], ref[0]
    valid = (a > 0) & (b > 0)
    denom_a = torch.where(valid, a, 1.)
    denom_b = torch.where(valid, b, 1.)
    return [level_energy(_children(torch.where(valid, p/denom_a, 0.)),
                         _children(torch.where(valid, g/denom_b, 0.)), eps)
            for p, g in zip(pred[1:], ref[1:])]


class SurfaceSplitLoss(nn.Module):
    """Mean over levels and optionally over sample/channel pairs.

    Use on probabilities after sigmoid/softmax. Keep localization and size
    terms in the segmentation objective. The default 5 levels require
    spatial sizes divisible by 32. See maps() for attribution by parent.
    """
    def __init__(self, levels: int = 5, spacing=(1., 1., 1.), delta: float = 1e-4,
                 eps: float = 1e-6, reduction: str = "mean"):
        super().__init__()
        _check_geometry(spacing, delta)
        if not isinstance(levels, int) or levels < 1:
            raise ValueError("levels must be a positive integer")
        if reduction not in ("mean", "none"):
            raise ValueError("reduction must be 'mean' or 'none'")
        if eps < 0 or not isfinite(eps):
            raise ValueError("eps must be finite and nonnegative")
        self.levels, self.spacing, self.delta = levels, tuple(spacing), delta
        self.eps, self.reduction = eps, reduction

    def maps(self, prediction: Tensor, target: Tensor) -> list[Tensor]:
        """Unaveraged maps [B,C,2**k,2**k,2**k] at each parent level k."""
        if prediction.shape != target.shape or prediction.device != target.device:
            raise ValueError("prediction and target must have matching shapes and devices")
        dtype = torch.float64 if prediction.dtype == torch.float64 else torch.float32
        def grid(t):
            return box_pyramid(surface_area(t.to(dtype), self.spacing, self.delta), self.levels)
        return split_maps(grid(prediction), grid(target), self.eps)

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        values = [m.sum((-3, -2, -1)) for m in self.maps(prediction, target)]
        loss = torch.stack(values).mean(0)
        if prediction.dtype != torch.float64:
            loss = loss.float()
        return loss.mean() if self.reduction == "mean" else loss
