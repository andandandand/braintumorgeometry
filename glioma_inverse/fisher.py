"""Homogeneous Fisher–KPP in a volume-preserving ellipsoidal coordinate system."""
from functools import lru_cache

import numpy as np
import torch

LEVELS = (.70, .20, .80, .10)  # TC/WT, plus a wider threshold separation


def contours(lengths, times, h=.1, levels=LEVELS):
    """Solve c_tau = c_ss + (2/s)c_s + c(1-c), s=r/length, tau=rho*t.

    Spherical shell finite volumes. The origin and outermost face have zero
    flux. Each row has a Gaussian initial seed of physical sigma 2 mm. Output
    contains interpolated radii in mm indexed by length, time and threshold.
    """
    lengths, times = np.asarray(lengths), np.asarray(times)
    if min(lengths) <= 0 or min(times) <= 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Need positive scales and increasing times")
    faces = np.arange(round(60/h)+1)*h
    centers = (faces[1:]+faces[:-1])/2
    volume = np.diff(faces**3)/3
    c = np.exp(-.5 * (lengths[:, None]*centers/2)**2)
    result = np.zeros((len(lengths), len(times), len(levels)))
    flux = np.zeros((len(lengths), len(faces)))
    area = faces[1:-1]**2 / h
    def rhs(u):
        flux[:, 1:-1] = (u[:, 1:]-u[:, :-1])*area
        return (flux[:, 1:]-flux[:, :-1])/volume + u*(1-u)

    now = 0.
    for j, t in enumerate(times):
        n = int(np.ceil((t-now)/(.28*h*h)))
        dt = (t-now)/n
        for _ in range(n):
            first = c + dt*rhs(c)
            c = .5*(c + first + dt*rhs(first))
        if not (np.isfinite(c).all() and c.min() >= 0 and c.max() <= 1+1e-12
                and np.all(c[:, -1] < .001)):
            raise ValueError("Check integration or radial domain size")
        for i, row in enumerate(c):
            result[i, j] = lengths[i]*np.interp(levels, row[::-1], centers[::-1], right=0.)
        now = t
    return result


def normalized(mu):
    """Scale log mu1, log mu2 and physical XYZ coordinates for regression."""
    return torch.cat(((mu[:, :2]/mu.new_tensor([8., 3.4])).log()/mu.new_tensor([1., .3]),
                      mu[:, 2:]/64), 1)


def physical(z):
    return torch.cat(((z[:, :2]*z.new_tensor([1., .3])).exp()*z.new_tensor([8., 3.4]),
                      z[:, 2:]*64), 1)


def ratio(mu):
    return (mu[:, 0]/mu[:, 1]).square()


def radii(mu, table):
    """Bilinear interpolation on length 1–5 mm and tau 6–18, inclusive."""
    u = ((mu[:, 0]/mu[:, 1] - 1)/4).clamp(0, 1)*(table.shape[0]-1)
    v = ((mu[:, 1].square() - 6)/12).clamp(0, 1)*(table.shape[1]-1)
    i = u.long().clamp_max(table.shape[0]-2)
    j = v.long().clamp_max(table.shape[1]-2)
    a, b = (u-i)[:, None], (v-j)[:, None]
    return torch.lerp(torch.lerp(table[i, j], table[i+1, j], a),
                      torch.lerp(table[i, j+1], table[i+1, j+1], a), b)


@lru_cache(maxsize=12)
def points(n, device, dtype):
    axis = (torch.arange(n, device=device, dtype=dtype) - (n-1)/2)*(192/n)
    return torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij")[::-1], -1).reshape(-1, 3)


def center_metric(masks):
    """TC center and determinant-one inverse WT covariance, in XYZ order."""
    xyz = points(masks.shape[-1], masks.device, masks.dtype)
    weights = masks.flatten(2)
    weights = weights/weights.sum(-1, keepdim=True).clamp_min(1e-8)
    means = weights @ xyz
    shifted = xyz[None] - means[:, 1:2]
    cov = shifted.transpose(1, 2) @ (shifted*weights[:, 1, :, None])
    vals, axes = torch.linalg.eigh(cov.double())
    # Regularize extreme elongations. Remove all information on absolute size.
    logvar = vals.clamp_min(1).log()
    logvar = (logvar-logvar.mean(1, keepdim=True)).clamp(-.7, .7)
    metric = (axes*torch.exp(logvar.mean(1, keepdim=True)-logvar)[:, None]) @ axes.transpose(1, 2)
    return means[:, 0], metric.to(masks)


def render(center, metric, radii_mm, n=64, soft=True):
    """Forward two nested contours in the physical 192 mm cube, returned in ZYX."""
    xyz = points(n, center.device, center.dtype)
    rel = xyz[None] - center[:, None]
    distance = ((rel @ metric)*rel).sum(-1).clamp_min(1e-8).sqrt()
    offset = radii_mm[:, :, None] - distance[:, None]
    value = torch.sigmoid(offset/(.35*192/n)) if soft else (offset >= 0).float()
    return value.reshape(len(center), -1, n, n, n)
