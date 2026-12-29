"""Six-field time step on a fixed, irregular, cell-centred tissue domain.

Public arrays have shape (arm, Z, Y, X). The solver packs tissue cells in
component order. Each missing face points back to its own cell, including
faces at the edge of the rectangular field of view. There is no padding
reservoir and no communication between arms or disconnected components.
"""
import math
import os

import numpy as np
from scipy import ndimage
import torch

from . import num_fields as local
from .scale_ops import cue

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _stencil(X, Adj, Y, N: tl.constexpr, SUM: tl.constexpr, BLOCK: tl.constexpr):
        """One thread per tissue cell, one row of programs per arm."""
        arm = tl.program_id(1)
        k = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
        ok = k < N
        off = arm*N + k
        center = tl.load(X + off, mask=ok, other=0.)
        result = center*0.
        for face in tl.static_range(6):
            j = tl.load(Adj + face*N + k, mask=ok, other=0)
            other = tl.load(X + arm*N + j, mask=ok, other=0.)
            if SUM:
                result += other
            else:
                result += center - other
        tl.store(Y + off, result, mask=ok)


_USE_TRITON = triton is not None and os.environ.get('GT_MASK_TORCH') != '1'


def _faces(x, adj, neighbours_only=False):
    """Return the unit positive graph Laplacian, or the mirrored face sum."""
    if x.is_cuda and _USE_TRITON:
        u = x.contiguous()
        result = torch.empty_like(u)
        _stencil[(triton.cdiv(x.size(1), 256), x.size(0))](
            u, adj, result, x.size(1), neighbours_only, 256)
        return result
    result = torch.zeros_like(x)
    for indices in adj:
        other = x.index_select(1, indices)
        result.add_(other if neighbours_only else x-other)
    return result


def _total(x):
    return x.sum(-1, dtype=torch.float64)


def _cg(rhs, diag, alpha, adj, degree, rtol):
    """Jacobi-preconditioned CG for a Newton correction, one solve per arm.

    FP32 corrections and FP64 dot-product reductions. The outer solver always
    rechecks the physical residual in FP64, independent of this stopping test.
    """
    r = rhs.float()
    inv = (diag + alpha*degree).reciprocal()
    p = inv*r
    x = torch.zeros_like(p)
    rz = _total(r*p)
    target = _total(r*r)*(rtol**2)
    for step in range(1, 193):
        ap = diag*p + alpha*_faces(p, adj)
        a = (rz/_total(p*ap).clamp_min(1e-40)).float()[:, None]
        x.addcmul_(a, p)
        r.addcmul_(a, ap, value=-1)
        if step % 8 == 0 and bool((_total(r*r) <= target + 1e-36).all()):
            break
        z = inv*r
        updated = _total(r*z)
        beta = (updated/rz.clamp_min(1e-40)).float()[:, None]
        p = z + p*beta
        rz = updated
    return x.double(), step


def _oxygen(f, q, initial, alpha, adj, degree, tol):
    if not bool((_total(f)>0).all()):
        raise ValueError('An oxygen component has no supply')
    denom = torch.linalg.vector_norm(f, dim=1) + torch.linalg.vector_norm(q, dim=1)
    capacity = _total(f+q)
    o = torch.full_like(f, .05) if initial is None else initial.double()
    inner_steps = 0
    for iteration in range(51):
        net = f*(1-o)-q*o/(.1+o)
        residual = net-alpha*_faces(o, adj)
        norms = torch.linalg.vector_norm(residual, dim=1)/denom
        balance = _total(net).abs()/capacity
        defect = torch.stack((norms, balance, -o.amin(1), o.amax(1)-1))
        worst = float(defect.max())
        if worst <= tol:
            return o, dict(iterations=iteration, cg_iterations=inner_steps,
                           residual_max=float(norms.max()),
                           integrated_balance_max=float(balance.max()))
        if iteration == 50 or not math.isfinite(worst):
            raise ArithmeticError(f'Oxygen failed at iteration {iteration}, defect {worst}')
        diag = (f+.1*q/(.1+o).square()).float()
        direction, steps = _cg(residual, diag, alpha, adj, degree, 1.e-4)
        inner_steps += steps
        # Damp the whole arm if Newton's proposal would cross the singularity.
        limit = torch.where(direction<0, -.95*o/direction, torch.inf).amin(1)
        o = o + limit.clamp_max(1.)[:, None]*direction


class MaskedGrid:
    """Precompute the six face neighbours and compact indices once per mask."""
    def __init__(self, mask, h=1.):
        if mask.ndim != 3 or mask.dtype != torch.bool or not math.isfinite(h) or h <= 0:
            raise ValueError('Expected a 3D boolean tissue mask and positive spacing')
        self.mask, self.h, self.n = mask, h, mask.size(-1)
        self.shape = tuple(mask.shape)
        labels, nc = ndimage.label(mask.cpu().numpy())
        if not nc:
            raise ValueError('Empty tissue mask')
        active = np.flatnonzero(labels)
        if nc > 1:
            active = active[np.argsort(labels.ravel()[active], kind='stable')]
        self.idx = torch.as_tensor(active, device=mask.device)
        ids = np.arange(len(active), dtype=np.int32)
        mapping = np.full(self.shape, -1, dtype=np.int32)
        mapping.ravel()[active] = ids
        mapping = np.pad(mapping, 1, constant_values=-1)
        neighbours = []
        for axis in range(3):
            for side in (slice(0, -2), slice(2, None)):
                view = [slice(1, -1)]*3
                view[axis] = side
                cell = mapping[tuple(view)].ravel()[active]
                neighbours.append(np.where(cell<0, ids, cell))
        neighbours = np.stack(neighbours)
        self.adj = torch.as_tensor(neighbours, device=mask.device)
        self.has_previous = torch.as_tensor(neighbours[::2]!=ids, device=mask.device)
        degree = torch.as_tensor((neighbours!=ids).sum(0), dtype=torch.float32, device=mask.device)
        edges = np.bincount(labels.ravel()).cumsum()
        edges -= edges[0]
        self.components = []
        for start, stop in zip(edges, edges[1:]):
            sl = slice(int(start), int(stop))
            adj = self.adj if nc == 1 else (self.adj[:, sl]-int(start)).contiguous()
            self.components.append((sl, adj, degree[sl]))

    def _pack(self, x):
        if tuple(x.shape[-3:]) != self.shape:
            raise ValueError('Field shape does not match tissue mask')
        return x.flatten(-3).index_select(-1, self.idx)

    def _unpack(self, x):
        out = x.new_zeros((*x.shape[:-1], self.mask.numel()))
        out.index_copy_(-1, self.idx, x)
        return out.view(*x.shape[:-1], *self.shape)

    def _oxygen(self, p, i, n, v, initial=None, tol=1.e-7):
        p, i = p.double(), i.double()
        f = v.double()/(1+p+i+n.double())
        q = p+.5*i
        results, diagnostics = [], {}
        for sl, adj, degree in self.components:
            warm = initial[:, sl] if initial is not None else None
            result, info = _oxygen(f[:, sl], q[:, sl], warm, 4/self.h**2, adj, degree, tol)
            results.append(result)
            for key, value in info.items():
                diagnostics[key] = max(diagnostics.get(key, 0), value)
        return (results[0] if len(results)==1 else torch.cat(results, dim=1)), diagnostics

    def oxygen(self, p, i, n, v, initial=None, tol=1.e-7):
        warm = None if initial is None else self._pack(initial)
        o, info = self._oxygen(*(self._pack(x) for x in (p,i,n,v)), warm, tol)
        return self._unpack(o), info

    def _fluid(self, rhs, dt):
        """Implicit diffusion/clearance via a positive Jacobi series.

        Mirroring missing faces gives row sum six even at the boundary.
        With x0 = rhs/beta, each component has the exact target mass at every
        iteration. The truncation bound is based on the infinity-norm contraction.
        """
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Expected a finite positive time step')
        alpha, beta = dt/self.h**2, 1+.25*dt
        denominator = beta + 6*alpha
        count = math.ceil(math.log(1.e-9)/math.log(6*alpha/denominator))
        b = rhs.double()
        x = b/beta
        for _ in range(count):
            x = (b+alpha*_faces(x, self.adj, True))/denominator
        return x.to(rhs.dtype)

    def fluid(self, rhs, dt):
        return self._unpack(self._fluid(self._pack(rhs), dt))

    def _transport(self, i, free, d, w, dt):
        h = self.h
        count = max(1, math.ceil(dt*6*float(d.max())/(.95*h*h)))
        capacity = i+free
        positive = i.new_zeros(i.size(0), dtype=torch.float64)
        negative = positive.clone()
        for _ in range(count):
            free = capacity-i
            delta = torch.zeros_like(i)
            for axis in range(3):
                prev, nxt = self.adj[2*axis:2*axis+2]
                right_d = d.index_select(-1, nxt)
                denom = d+right_d
                mobility = 2*d*right_d/torch.where(denom>0, denom, 1.)
                amount = (dt/(h*h*count))*mobility*(
                    i*free.index_select(1, nxt)-i.index_select(1, nxt)*free)
                delta.sub_(amount)
                # A missing lower face has no incoming transfer, even if this
                # cell has nonzero outgoing flux on its upper face.
                delta.add_(amount.index_select(1, prev)*self.has_previous[axis])
                signed = amount*(w.index_select(-1, nxt)-w)
                positive += _total(signed.clamp_min(0))
                negative -= _total(signed.clamp_max(0))
            i = i+delta
        return i, positive*(h**3/1000), negative*(h**3/1000)


def advance(state, rates, grid, d, w, dt, *, gamma=.5):
    """Mirror the register-v1 step on tissue only. No exterior vascular source."""
    p,i,n,e,o,v = (grid._pack(x) for x in state)
    rates,d,w = (grid._pack(x) for x in (rates,d,w))
    ml = grid.h**3/1000
    i,outward,inward = grid._transport(i,1-p-i-n,d,w,dt)
    oxygen = o.float()
    bias = gamma*cue(oxygen)
    a,b = rates[:,0]*(1+bias),rates[:,1]*(1-bias)
    p,i,forward,back = local.exchange(p,i,a,b,dt)
    new_p = local.birth(p,i,n,.04*1.25*oxygen/(.25+oxygen),dt)
    born = new_p-p
    death = .1/(1+(oxygen/.15)**4)
    p,i,n,died,cleared = local.death(new_p,i,n,death,death,dt)
    v = local.vascular(v,p+i,n,oxygen,dt)
    e = grid._fluid(e+dt*.25*v*(p+i)*(2-oxygen),dt)
    o,diagnostics = grid._oxygen(p,i,n,v,o)
    candidate = (p,i,n,e,o,v)
    lower = torch.stack([x.amin() for x in candidate])
    upper = torch.stack([(p+i+n).amax(),o.amax(),v.amax()])
    if not bool(torch.isfinite(lower).all() & torch.isfinite(upper).all() &
                torch.isfinite(e.amax()) & (lower.min() >= -1e-6) & (upper.max() <= 1+1e-6)):
        raise ArithmeticError('Nonfinite or out-of-range trial state')
    diagnostics['minimum'] = float(lower.min())
    increments = dict(division_ml=_total(born)*ml,clearance_ml=_total(cleared)*ml,
                     external_division_ml=_total(w*born)*ml,external_death_ml=_total(w*died)*ml,
                     outward_ml=outward,inward_ml=inward,
                     transfer_PI_ml=_total(forward)*ml,transfer_IP_ml=_total(back)*ml,
                     integrated_mean_a=_total(a)*(dt/a[0].numel()),
                     integrated_mean_b=_total(b)*(dt/b[0].numel()))
    return tuple(grid._unpack(x) for x in candidate), increments, diagnostics
