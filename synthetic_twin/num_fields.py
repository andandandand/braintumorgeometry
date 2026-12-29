"""Small-grid PyTorch kernels for the synthetic six-field reference (register v1).

All fields live on equal-volume, orthogonal ZYX cells. Length and time are mm
and days. The dense oxygen operator is deliberately restricted to tiny tests.
"""
from functools import lru_cache
import math

import numpy as np
from scipy import ndimage
import torch


def exchange(p, i, a, b, dt):
    """Exact reversible exchange and both integrated directional transfers."""
    rate = a+b
    denom = torch.where(rate == 0, 1., rate)
    p_star = b*(p+i)/denom
    relaxation = -torch.expm1(-rate*dt)
    int_p = p_star*dt + (p-p_star)*relaxation/denom
    pi, ip = a*int_p, b*((p+i)*dt-int_p)
    delta = (p_star-p)*relaxation
    return p+delta, i-delta, pi, ip


def birth(p, i, n, r, dt):
    k = 1-i-n
    denominator = p + (k-p)*torch.exp(-r*k*dt)
    return torch.where((k > 0) & (p > 0), k*p/torch.where(denominator > 0, denominator, 1.), p)


def death(p, i, n, dp, di, dt, clearance=math.log(2)/28):
    lost_p = -p*torch.expm1(-dp*dt)
    lost_i = -i*torch.expm1(-di*dt)
    lost = lost_p+lost_i
    cleared = -(n+lost)*math.expm1(-clearance*dt)
    return p-lost_p, i-lost_i, n+lost-cleared, lost, cleared


def vascular(v, c, n, oxygen, dt, kb=0.03, ka=0.05, kv=0.04):
    a = kb*0.4 + ka*c*(1-oxygen)
    b = kb + ka*c*(1-oxygen) + kv*n
    return v + (a/torch.where(b > 0, b, 1.)-v)*(-torch.expm1(-b*dt))


def move(i, free, mobility, exterior, h, dt):
    """Equal-and-opposite filled/free exchanges. Count each physical face once."""
    steps = max(1, math.ceil(6*float(mobility.max())*dt/(0.95*h*h)))
    capacity = i+free
    positive = i.new_zeros((), dtype=torch.float64)
    negative = positive.clone()
    for _ in range(steps):
        work = torch.zeros_like(i)
        free = capacity-i
        for axis in range(3):
            def sides(x):
                return x.narrow(axis, 0, x.size(axis)-1), x.narrow(axis, 1, x.size(axis)-1)
            lo, hi = sides(i)
            fl, fh = sides(free)
            dl, dh = sides(mobility)
            wl, wh = sides(exterior)
            d = 2*dl*dh/torch.where(dl+dh > 0, dl+dh, 1.)
            transfer = dt/(steps*h*h)*d*(lo*fh-hi*fl)
            old, new = sides(work)
            old.sub_(transfer)
            new.add_(transfer)
            signed = (wh-wl)*transfer
            positive += signed.clamp_min(0).sum(dtype=torch.float64)
            negative += (-signed).clamp_min(0).sum(dtype=torch.float64)
        i = i+work
    return i, positive*(h**3/1000), negative*(h**3/1000)


@lru_cache(maxsize=24)
def _basis(n, device, dtype):
    """Orthonormal DCT-II basis diagonalizes the no-flux cell-center stencil."""
    k = torch.arange(n, device=device, dtype=torch.float64)
    b = torch.cos((math.pi/n)*k[:, None]*(k+0.5))*math.sqrt(2/n)
    b[0] /= math.sqrt(2)
    return b.to(dtype), (4*torch.sin((math.pi/(2*n))*k)**2).to(dtype)


def implicit(x, dt, diffusion, clearance, h=1., steps=1):
    """Backward Euler in the Neumann eigenbasis, with no source between steps."""
    mu = x.new_full(x.shape, clearance)
    bases = []
    for axis, n in enumerate(x.shape):
        b, eig = _basis(n, x.device, x.dtype)
        bases.append(b)
        x = (x.movedim(axis, -1) @ b.T).movedim(-1, axis)
        size = [1]*x.ndim
        size[axis] = n
        mu = mu + (diffusion/h**2)*eig.reshape(size)
    denominator = 1 + dt*mu
    for _ in range(steps):
        x = x/denominator
    for axis, b in reversed(list(enumerate(bases))):
        x = (x.movedim(axis, -1) @ b).movedim(-1, axis)
    return x.contiguous()


@lru_cache(maxsize=8)
def _components(shape, occupancy, device):
    mask = np.frombuffer(occupancy, dtype=bool).reshape(shape)
    components, n = ndimage.label(mask)
    if n == 0 or mask.sum() > 512:
        raise ValueError('Dense verification operator requires 1–512 active cells')
    # Build the graph on face neighbors only. Omitted faces have zero flux.
    ids = np.full(shape, -1, dtype=int)
    ids[mask] = np.arange(mask.sum())
    adjacency = np.zeros((mask.sum(),)*2)
    for d in range(3):
        v = np.moveaxis(ids, d, 0)
        l, r = v[:-1], v[1:]
        valid = (l >= 0) & (r >= 0)
        adjacency[l[valid], r[valid]] = adjacency[r[valid], l[valid]] = 1.
    lap = np.diag(adjacency.sum(1))-adjacency
    return [(torch.as_tensor(np.flatnonzero(components == j), device=device),
             torch.as_tensor(lap[np.ix_(ids[components == j], ids[components == j])], device=device))
            for j in range(1, n+1)]


def oxygen(p, i, n, v, h, mask=None, *, iterations=50):
    """Newton solves independently per component in scaled units, Q68/Q74."""
    mask_bytes = (np.ones(tuple(p.shape), bool) if mask is None else mask.cpu().numpy()).tobytes()
    supply = v.double()/(1+p.double()+i.double()+n.double())
    demand = p.double()+0.5*i.double()
    out = torch.zeros_like(p)
    worst = 0.
    for idx, lap in _components(tuple(p.shape), mask_bytes, p.device):
        f, q = supply.flatten()[idx], demand.flatten()[idx]
        if not bool((f > 0).any()):
            raise ValueError('Disconnected oxygen component has no supply')
        matrix = (2/h)**2 * lap
        scale = f.norm()+q.norm()
        o = torch.zeros_like(f)
        for k in range(iterations+1):
            residual = f*(1-o)-q*o/(0.1+o) - matrix @ o
            if float(residual.norm()/scale) <= 1e-12:
                break
            if k == iterations:
                raise ArithmeticError('Oxygen solve did not converge')
            jac = matrix+torch.diag(f+0.1*q/(0.1+o)**2)
            o = o+torch.linalg.solve(jac, residual)
        # Re-evaluate the residual after rounding to the saved field precision.
        out.view(-1)[idx] = o.to(p.dtype)
        o = out.view(-1)[idx].double()
        local = f*(1-o)-q*o/(0.1+o)
        residual = float((local-matrix@o).norm()/scale)
        balance = float(local.sum().abs()/(f+q).sum())
        if not (residual <= 1e-6 and balance <= 1e-6 and o.min() >= 0 and o.max() <= 1):
            raise ArithmeticError('Oxygen solution failed residual, balance or bounds')
        worst = max(worst, residual, balance)
    return out, worst


def rates(state, contrast=0.5):
    return 0.1*torch.stack((1+contrast*state, 1-contrast*state))


def match(target, raw, groups, contrast=0.5):
    """Match imposed coefficients, never the oxygen-modulated transfers."""
    if target.shape != raw.shape or target.shape != (2, *groups.shape):
        raise ValueError('Matching shape mismatch')
    r = (1+contrast)/(1-contrast)
    groups = groups.flatten()
    target, flat = target.flatten(1), raw.flatten(1)
    result = torch.zeros_like(flat)
    factors = []
    errors = []
    for g in range(1, 9):
        select = groups == g
        if not select.any():
            factors.append(None)
            continue
        mu = target[:, select].double().mean(1)
        old = flat[:, select].double().mean(1)
        if ((old == 0) & (mu > 0)).any():
            raise ValueError('infeasible nonzero target with zero raw mean')
        ratio = torch.where(old != 0, mu/old, 1.)
        if not ((ratio >= 1/r-1e-6) & (ratio <= r+1e-6)).all():
            raise ValueError('Correction outside analytic bounds')
        result[:, select] = flat[:, select]*ratio[:, None].to(raw.dtype)
        err = (result[:, select].double().mean(1)-mu).abs()
        if not (err <= 1e-8+1e-6*mu.abs()).all():
            raise ArithmeticError('Rate matching tolerance exceeded')
        factors.append(ratio.tolist())
        errors.append(float(err.max()))
    return result.view_as(raw), dict(factors=factors, max_error=max(errors, default=0.))
