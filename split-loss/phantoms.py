"""Controlled synthetic tumors and comparisons on one fixed, centered grid."""
import math
import random

import torch
from scipy import ndimage

from split_loss import box_pyramid, split_maps, surface_area

SIZE = 96
LEVELS = 5
KAPPA = 0.5
BOX_MM = [SIZE // 2**k for k in range(LEVELS+1)]


def _grid(device, dtype):
    v = torch.arange(SIZE, device=device, dtype=dtype) - (SIZE-1)/2
    return torch.meshgrid(v, v, v, indexing="ij")


def _interface(field):
    # Compact transition of width 2 mm in the defining field.
    t = (.5 + .5*field).clamp(0, 1)
    return (t.square() * (3 - 2*t))[None, None]


def lobulated(seed, *, device, dtype=torch.float64, offset=0., amplitude=1.):
    """Star-shaped soft lesion with smooth angular bumps and an indentation."""
    rng = random.Random(seed)
    z, y, x = _grid(device, dtype)
    r = (x*x + y*y + z*z).sqrt()
    ux, uy, uz = x/r, y/r, z/r
    base = 23.5 / ((ux/1.09)**2 + (uy/.94)**2 + (uz/.88)**2).sqrt()
    rot = rng.uniform(-.45, .45)
    bumps = 0.
    for az, el, height, width in [(-.55, .08, 12, .26), (1.02, -.12, 8, .30),
                                   (2.95, .51, 7, .23), (-1.88, -.55, 6, .28),
                                   (-2.45, .04, -5, .25), (.19, -.58, -4, .27)]:
        az += rot + rng.uniform(-.19, .19)
        el += rng.uniform(-.16, .16)
        dot = (ux*math.cos(az) + uy*math.sin(az))*math.cos(el) + uz*math.sin(el)
        bumps = bumps + height*rng.uniform(.8, 1.16)*torch.exp((dot-1)/width**2)
    return _interface(base + amplitude*bumps + offset - r)


def patches(*, device, dtype=torch.float64, _ridges=False):
    """Two translated, identical caps with unchanged area in their 24 mm parents.

    The rounded base has a flat part at y=-9.5 mm. Both caps and a one-voxel
    gradient halo fit inside their parents. One cap crosses the x=12 child
    boundary, while the other sits entirely inside one x half.
    """
    z, y, x = _grid(device, dtype)
    dx, dz = (x.abs()-25).clamp_min(0), (z.abs()-18).clamp_min(0)
    dy = ((y-8).abs()-7.5).clamp_min(0)
    base = 10 - (dx.square() + dy.square() + dz.square()).sqrt()
    if _ridges:
        # Reflection exchanges x halves of each affected 6 mm parent.
        # The centered-difference halo stays inside that same parent.
        profile = (1 - (z/16).square()).clamp_min(0)
        for cx in (-19.5, -13.5, -7.5, 10.5, 16.5, 22.5):
            base = base + 3.75*profile*(x == cx)*(y < 0)
        return _interface(base)
    for cx in (-18, 12):
        rr = ((x-cx).square() + (z-6).square())/25
        cap = 11 * (1-rr).clamp_min(0).square()
        base = base + cap * (y < 0)
    return _interface(base)


def terminal_ridges(*, device, dtype=torch.float64):
    """Negative control. The finest child masses change order within each parent."""
    return patches(device=device, dtype=dtype, _ridges=True)


def spatial_summary(p):
    mask = (p[0,0] >= .5).detach().cpu().numpy()
    return dict(connected_components=int(ndimage.label(mask)[1]), volume_mm3=int(mask.sum()))


def _global(grids):
    # Columns N_soft, Z_2, Z_3. Count uses raw area, moments use normalized area.
    rows = []
    for side, m in zip(BOX_MM, grids):
        mu = m / grids[0]
        rows.append(torch.stack([(-torch.expm1(-m/(KAPPA*side**2))).sum(),
                                 mu.square().sum(), mu.pow(3).sum()]))
    return torch.stack(rows)


def objectives(p, g):
    """Evaluate one nonempty single-channel pair, retaining the autograd graph."""
    if p.shape != (1,1,SIZE,SIZE,SIZE) or g.shape != p.shape:
        raise ValueError("the comparison expects two single 96-cube fields")
    a, b = [box_pyramid(surface_area(m), LEVELS) for m in (p,g)]
    curves = torch.stack([_global(a), _global(b)])
    # Same non-root grids and unit-transition Huber penalty for both baselines.
    d = (curves[0,1:].log()-curves[1,1:].log()).abs()
    huber = torch.where(d<1, .5*d.square(), d-.5)
    maps = split_maps(a,b)
    losses = dict(count=huber[:,0].mean(), moments=huber[:,1:].mean(),
                  split=torch.stack([m.sum() for m in maps]).mean())
    return losses, maps, curves, a, b


@torch.no_grad()
def compare(p, g):
    losses, maps, curves, a, b = objectives(p,g)
    stats = {k:v.item() for k,v in losses.items()}
    pm, gm = p>=.5, g>=.5
    stats["dice"] = (2.*(pm & gm).sum().double()/(pm.sum()+gm.sum())).item()
    stats["mass_sort_max_mm2"] = max((x.flatten().sort().values-y.flatten().sort().values)
                                    .abs().max().item() for x,y in zip(a,b))
    stats["aligned_l1_by_grid"] = [(x/a[0]-y/b[0]).abs().sum().item() for x,y in zip(a,b)]
    stats["parent_max_mm2"] = [(x-y).abs().max().item() for x,y in zip(a,b)]
    stats["split_by_parent"] = [s.sum().item() for s in maps]
    stats["area_mm2"] = [a[0].item(), b[0].item()]
    stats["max_abs_log_gap"] = (curves[0].log()-curves[1].log()).abs().amax(0).tolist()
    return stats, maps, curves
