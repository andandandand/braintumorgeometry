"""Matrix-free operators for batched, fully occupied Cartesian host cubes.

Tensor axes are (arm, Z, Y, X), with no transport across the arm dimension.
All solver operations are in mm and days. Accumulated transfers are in mL.
"""
import math
import torch
import torch.nn.functional as F

from . import num_fields as local

SPACE = (-3,-2,-1)


def total(x):
    return x.sum(SPACE, dtype=torch.float64)


def project(x, size):
    """Preserve cell averages between nested physical grids, never recenter."""
    n = x.shape[-1]
    if x.shape[-3:] != (n,)*3 or max(n,size) % min(n,size):
        raise ValueError('Require nested cubic grids')
    if n == size:
        return x
    if n < size:
        d = size//n
        return x[..., :,None,:,None,:,None].expand(*x.shape[:-3],n,d,n,d,n,d).reshape(*x.shape[:-3],size,size,size)
    d = n//size
    return x.reshape(*x.shape[:-3],size,d,size,d,size,d).mean((-1,-3,-5))


def _lap(x):
    """Unit-spacing, cell-centered Neumann Laplacian, including corner faces."""
    u = F.pad(x[None],(1,)*6,mode='replicate')[0]
    return (u[:,2:,1:-1,1:-1]+u[:,:-2,1:-1,1:-1]+u[:,1:-1,2:,1:-1]+
            u[:,1:-1,:-2,1:-1]+u[:,1:-1,1:-1,2:]+u[:,1:-1,1:-1,:-2]-6*x)


class Grid:
    """DCT Helmholtz solves for the constant-coefficient no-flux stencil."""
    def __init__(self,n,h,device):
        self.n,self.h = n,h
        self.basis, eigenvalues = local._basis(n,torch.device(device),torch.float64)
        self.basis32 = self.basis.float()
        self.symbol = (eigenvalues[:,None,None]+eigenvalues[None,:,None]+eigenvalues[None,None,:])/h**2
        self.preconditioner = (1/(.4+4*self.symbol)).float()

    def solve(self,rhs,inverse):
        """Apply the diagonal inverse in the 3D orthonormal cosine basis."""
        b = self.basis if rhs.dtype == torch.float64 else self.basis32
        x = rhs
        for axis in (-1,-2,-3):
            x = (x.transpose(axis,-1) @ b.T).transpose(axis,-1)
        x = x*inverse
        for axis in (-3,-2,-1):
            x = (x.transpose(axis,-1) @ b).transpose(axis,-1)
        return x.contiguous()

    def fluid(self,rhs,dt):
        return self.solve(rhs.double(),1/(1+dt*(.25+self.symbol))).to(rhs.dtype)

    def oxygen(self,p,i,n,v,initial=None,tol=1.e-7):
        """Preconditioned nonlinear conjugate directions with true residual checks.

        The inverse is only a preconditioner and is safe to evaluate in FP32.
        Supply, demand, integrated balance, the discrete residual, and O are
        FP64. A single connected tissue component is assumed for each cube.
        """
        p,i = p.double(),i.double()
        f = v.double()/(1+p+i+n.double())
        q = p+.5*i
        denom = total(f*f).sqrt()+total(q*q).sqrt()
        capacity = total(f+q)
        if initial is None and not bool((total(f)>0).all()):
            raise ValueError('An oxygen component has no supply')
        o = torch.ones_like(p) if initial is None else initial.double()
        old_direction = old_energy = None
        for iteration in range(51):
            net = f*(1-o)-q*o/(.1+o)
            residual = net+(4/self.h**2)*_lap(o)
            norms = total(residual.square()).sqrt()/denom
            balance = total(net).abs()/capacity
            # One batched host synchronization per convergence check.
            defect = torch.stack([norms,balance,-o.amin(SPACE),o.amax(SPACE)-1])
            maximum = float(defect.max())
            if maximum <= tol:
                return o,dict(iterations=iteration,residual_max=float(norms.max()),
                              integrated_balance_max=float(balance.max()))
            if iteration==50 or not math.isfinite(maximum):
                raise ArithmeticError(f'Oxygen failed after {iteration} iterations, max residual {float(norms.max())}')
            direction = self.solve(residual.float(),self.preconditioner).double()
            energy = total(residual*direction)
            if iteration%6 and old_energy is not None:
                beta = (energy/old_energy.clamp_min(1e-45)).clamp(0,1)
                candidate = direction+beta[:,None,None,None]*old_direction
                descent = total(residual*candidate)>0
                direction = torch.where(descent[:,None,None,None],candidate,direction)
            action = (f+.1*q/(.1+o).square())*direction-(4/self.h**2)*_lap(direction)
            step = total(residual*direction)/total(action*direction).clamp_min(1e-45)
            # Backtrack uniformly within each arm before crossing zero.
            max_step = torch.where(direction<0,-.95*o/direction,torch.inf).amin(SPACE)
            step = torch.minimum(step,max_step)
            o = o+step[:,None,None,None]*direction
            old_direction,old_energy = direction,energy


def transport(i,free,d,w,h,dt):
    """Synchronous pair exchanges at harmonic face mobility, closed exterior."""
    # The v1 benchmark has a known 0.15 mm^2/day upper mobility bound.
    count = max(1,math.ceil(dt*6*.15/(.95*h*h)))
    capacity = i+free
    positive = i.new_zeros(i.size(0),dtype=torch.float64)
    negative = positive.clone()
    for _ in range(count):
        free = capacity-i
        delta = torch.zeros_like(i)
        for dim in SPACE:
            def faces(x):
                return x.narrow(dim,0,x.size(dim)-1),x.narrow(dim,1,x.size(dim)-1)
            lo,hi = faces(i)
            fl,fh = faces(free)
            dl,dh = faces(d)
            wl,wh = faces(w)
            mobility = 2*dl*dh/(dl+dh)
            amount = (dt/(h*h*count))*mobility*(lo*fh-hi*fl)
            u,v = faces(delta)
            u.sub_(amount)
            v.add_(amount)
            signed = amount*(wh-wl)
            positive += total(signed.clamp_min(0))
            negative -= total(signed.clamp_max(0))
        i = i+delta
    return i,positive*(h**3/1000),negative*(h**3/1000)


def cue(o):
    return .4**4/(.4**4+o**4)


def advance(state,rates,grid,d,w,dt,*,gamma=.5):
    """Q74 and Q86. Return a candidate state and increments, never mutate input."""
    p,i,n,e,o,v = state
    ml = grid.h**3/1000
    i,outward,inward = transport(i,1-p-i-n,d,w,grid.h,dt)
    oxygen = o.float()
    bias = gamma*cue(oxygen)
    a,b = rates[:,0]*(1+bias),rates[:,1]*(1-bias)
    p,i,forward,back = local.exchange(p,i,a,b,dt)
    new_p = local.birth(p,i,n,.04*1.25*oxygen/(.25+oxygen),dt)
    born = new_p-p
    death = .1/(1+(oxygen/.15)**4)
    p,i,n,died,cleared = local.death(new_p,i,n,death,death,dt)
    v = local.vascular(v,p+i,n,oxygen,dt)
    e = grid.fluid(e+dt*.25*v*(p+i)*(2-oxygen),dt)
    o,diagnostics = grid.oxygen(p,i,n,v,o)
    candidate = (p,i,n,e,o,v)
    lower = torch.stack([x.amin() for x in candidate])
    upper = torch.stack([(p+i+n).amax(),o.amax(),v.amax()])
    if not bool(torch.isfinite(lower).all() & torch.isfinite(upper).all() &
                (lower.min() >= -1e-6) & (upper.max() <= 1+1e-6)):
        raise ArithmeticError('Nonfinite or out-of-range trial state')
    diagnostics['minimum'] = float(lower.min())
    increments = dict(division_ml=total(born)*ml,clearance_ml=total(cleared)*ml,
                     external_division_ml=total(w*born)*ml,external_death_ml=total(w*died)*ml,
                     outward_ml=outward,inward_ml=inward,
                     transfer_PI_ml=total(forward)*ml,transfer_IP_ml=total(back)*ml,
                     integrated_mean_a=total(a)*(dt/a[0].numel()),integrated_mean_b=total(b)*(dt/b[0].numel()))
    return candidate,increments,diagnostics
