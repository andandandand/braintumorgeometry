"""Differentiable local curvature and multiscale roughness on native 1 mm crops.

Inputs are aligned [B,C,Z,Y,X] probabilities and targets. Each comparison
averages sample/channel pairs, counting absent interfaces as zero. Never
threshold probabilities during training.
"""
from functools import lru_cache

import torch
from torch.nn import functional as F

from split_loss import surface_area

DIMS = (-3, -2, -1)


@lru_cache(maxsize=48)
def _gaussian_matrix(n, sigma, dtype, device):
    # Small (64 x 64 for training) linear filters. Fold all out-of-range
    # taps onto the nearest endpoint to avoid a fictitious crop boundary.
    radius = int(4*sigma + .5)
    t = torch.arange(-radius, radius+1, dtype=torch.float64)
    w = (-.5*(t/sigma).square()).exp()
    w = w / w.sum()
    indices = torch.arange(n)[:, None] + t.long()
    taps = torch.zeros(n,n,dtype=torch.float64)
    taps.scatter_add_(1,indices.clamp(0,n-1),w.expand(n,-1))
    return taps.t().contiguous().to(device=device,dtype=dtype)


def smooth(f, sigma):
    """Separable, replicated Gaussian smoothing, sigma in 1 mm voxels."""
    for axis in DIMS:
        mat = _gaussian_matrix(f.shape[axis], sigma, f.dtype, f.device)
        f = (f.transpose(axis,-1) @ mat).transpose(axis,-1)
    return f


def _derivative(f, axis):
    # Centered 1 mm differences with replicated crop endpoints.
    n = f.size(axis)
    padded = torch.cat((f.narrow(axis,0,1), f, f.narrow(axis,n-1,1)),axis)
    return .5*(padded.narrow(axis,2,n) - padded.narrow(axis,0,n))


def mean_curvature(f):
    """Half the divergence of outward normals, positive on a convex sphere."""
    blurred = smooth(f, 2.)
    grad = [_derivative(blurred, axis) for axis in DIMS]
    magnitude = (sum(g.square() for g in grad) + .01**2).sqrt()
    return -.5*sum(_derivative(g/magnitude, axis) for g,axis in zip(grad,DIMS))


def _pair(p, y):
    if p.ndim != 5 or p.shape != y.shape or p.device != y.device:
        raise ValueError("Expected matched [B,C,Z,Y,X] fields on one device")
    dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
    p, y = p.to(dtype), y.to(dtype)
    valid = (p.amax(DIMS)>p.amin(DIMS)) & (y.amax(DIMS)>y.amin(DIMS))
    return p, y, valid


def curvature_loss(p, y):
    """Smooth L1 error in signed curvature on the reference interface."""
    p, y, valid = _pair(p,y)
    hp, hy = mean_curvature(torch.cat((p,y))).chunk(2)
    error = F.smooth_l1_loss(hp,hy,beta=.05,reduction="none")
    weights = surface_area(y)
    loss = (weights*error).sum(DIMS) / weights.sum(DIMS).clamp_min(1e-8)
    return torch.where(valid,loss,0.).mean()


def roughness_curve(f):
    """Area lost at 2 and 4 mm relative to 1 mm, in fractional units."""
    areas = [surface_area(smooth(f,s)).sum(DIMS, dtype=torch.float64)
             for s in (1.,2.,4.)]
    return (1 - torch.stack(areas[1:],-1)/areas[0].clamp_min(1e-8)[...,None]).to(f.dtype)


def roughness_loss(p, y):
    """Match both scale ratios separately, preserving genuine roughness."""
    p, y, valid = _pair(p,y)
    rp, ry = roughness_curve(torch.cat((p,y))).chunk(2)
    return torch.where(valid,(rp-ry).abs().mean(-1),0.).mean()
