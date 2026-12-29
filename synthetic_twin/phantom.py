"""Public analytic phantom. All coordinates in RAS mm, storage in z, y, x order."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import fft, ndimage

RADII = [(14, 10, 8), (9, 7, 5), (4, 3, 2)]
# Only the nonzero part of the 64 mm cube and its full 5 mm smoothing halo.
ROI = ((-12, 16), (-20, 12), (-16, 28))


def crop(a):
    return a[20:52, 14:54, 6:54].copy()


def weighted_transfer(w_i, w_j, amount):
    return (w_j - w_i) * amount


def coordinates(bounds, h):
    return np.ix_(*(np.arange(a + h/2, b, h) for a, b in bounds))


def regions(z, y, x, scale=1, marker=False):
    a = np.zeros(np.broadcast_shapes(z.shape, y.shape, x.shape), np.uint8)
    for (rx, ry, rz), label in zip(RADII, (2, 3, 1)):
        inside = ((x-6)/rx)**2 + ((y+4)/ry)**2 + ((z-2)/rz)**2 <= scale**2
        a[inside] = label
    if marker:
        a[(x >= -25) & (x < -21) & (y >= 9) & (y < 13) & (z >= 13) & (z < 17)] = 4
    return a


def solve_oxygen(p, i, n, h):
    """Solve the normalized, no-flux steady equation with a DCT Helmholtz step."""
    p, i, n = [np.asarray(a, np.float64) for a in (p, i, n)]
    f = .4 / (1 + p + i + n)
    q = p + .5*i
    modes = np.ix_(*(4*np.sin(np.pi*np.arange(k)/(2*k))**2 / h**2 for k in p.shape))
    lap = 4 * sum(modes)
    # Damped Newton updates with an SPD Jacobian, using the DCT as preconditioner.
    from scipy.sparse.linalg import LinearOperator, cg
    o = np.ones_like(p)
    norm = np.linalg.norm(f.ravel()) + np.linalg.norm(q.ravel())
    if not norm or not np.isfinite(norm):
        raise ValueError('invalid tissue or oxygen supply')
    for iteration in range(50):
        res = -4*ndimage.laplace(o, mode='reflect')/h**2 - f*(1-o) + q*o/(.1+o)
        ratio = float(np.linalg.norm(res.ravel())/norm)
        if ratio < 1e-10:
            stored = o.astype('<f4')
            x = stored.astype(np.float64)
            check = -4*ndimage.laplace(x, mode='reflect')/h**2 - f*(1-x) + q*x/(.1+x)
            return o, dict(iterations=iteration, relative_residual=ratio,
                                hypothetical_float32_residual=float(np.linalg.norm(check.ravel())/norm),
                                integrated_imbalance=float(abs(np.sum(f*(1-o)-q*o/(.1+o)))))
        diag = f + .1*q/(.1+o)**2
        size = (p.size, p.size)
        A = LinearOperator(size, matvec=lambda v: (-4*ndimage.laplace(v.reshape(o.shape),
                           mode='reflect')/h**2+diag*v.reshape(o.shape)).ravel(), dtype=float)
        divisor = lap + np.mean(diag)
        M = LinearOperator(size, matvec=lambda v: fft.idctn(
            fft.dctn(v.reshape(o.shape),norm='ortho')/divisor,norm='ortho').ravel(),dtype=float)
        step, status = cg(A, -res.ravel(), M=M, rtol=1e-8, maxiter=200)
        if status:
            raise ArithmeticError('oxygen inner iteration did not converge')
        step = step.reshape(o.shape)
        for k in range(16):
            update = o + step * 2.**(-k)
            if update.min() >= 0 and update.max() <= 1+1e-10:
                o = update
                break
        else:
            raise ArithmeticError('oxygen step left admissible range')
    raise ArithmeticError('oxygen did not converge')


def project(a, h):
    r = round(h*8)
    blocks = tuple(t for v in a.shape for t in (v//r, r))
    inside = a.reshape(blocks).mean(axis=(1,3,5), dtype=np.float64)
    out = np.zeros((round(64/h),)*3, '<f4')
    out[tuple(slice(round((a+32)/h),round((b+32)/h)) for a,b in ROI)] = inside
    return out


def generate(out, *, evolution=False):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    mask = regions(*coordinates(ROI, .125))
    coarse = regions(*coordinates(ROI, .25))
    volume = 4*np.pi*14*10*8/3000
    v, u = np.count_nonzero(mask)/512000, np.count_nonzero(coarse)/64000
    if max(abs(u-v), abs(v-volume))/volume > 1e-4:
        raise ArithmeticError('fine-grid volume check failed')
    density = np.array([0, .025, .18, .8], '<f4')[mask]
    ndimage.gaussian_filter(density, sigma=10, mode='constant', truncate=4, output=density)
    density[mask==1] = .025
    share = np.array([.5,.5,.75,.25], '<f4')[mask]
    fields = {'P':density*(1-share), 'I':density*share,
              'N':(1-density)*np.array([0,.85,0,.02], '<f4')[mask],
              'E':np.array([0,.1,1,.15], '<f4')[mask], 'coverage':mask!=0}
    total = float(density.sum(dtype=np.float64)/512000)
    outside = float(density[mask==0].sum(dtype=np.float64)/512000)
    report = dict(analytic_ml=volume, fine_ml=v, coarse_ml=u, initial_viable_ml=total,
                  fine_external_ml=outside, grids=[])
    for h in (2,1,.5):
        d = {name:project(a,h) for name,a in fields.items()}
        c = d['P'].astype(float)+d['I']
        external = float(((1-d['coverage'])*c).sum()*h**3/1000)
        error = abs(float(c.sum()*h**3/1000)-total)/total
        if error > 1e-6 or (c+d['N']).max()>1+1e-6:
            raise ArithmeticError('occupancy check failed')
        report['grids'].append(dict(h_mm=h,external_ml=external,
                projection_bias_ml=external-outside,relative_mass_error=error))
        if h != 1 and not evolution:
            continue
        z,y,x = coordinates(((-32,32),)*3, h)
        d['labels'] = regions(z,y,x)
        if h == 1:
            d['marker'] = (regions(z,y,x,marker=True)==4).astype('u1')
        d['brain'] = np.broadcast_to(np.where(x<6,.4,.8),c.shape).astype('<f4')
        d['V'] = np.full_like(d['P'],.4)
        d['O'],oxygen = solve_oxygen(d['P'],d['I'],d['N'],h)
        if evolution:
            # Solver inputs must never contain the scripted Q84 display data.
            report['grids'][-1]['oxygen'] = oxygen
            solver = {k:v for k,v in d.items() if k != 'marker'}
            np.savez_compressed(out/f'initial-{h:g}.npz',**solver,projectedE=d['E'])
        if h != 1:
            continue
        report['oxygen'] = oxygen
        # Preserve the physical projection. Q84 uses center membership for the display test.
        d['projectedE'] = d['E'].copy()
        d['E'][d['labels']==2] = 1.
        for key,value in [('E2',.75),('E4',.875)]:
            d[key]=np.where(d['labels']==2,value,d['E']).astype('<f4')
        np.savez_compressed(out/'full.npz',**d)
    (out/'geometry.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--evolution',action='store_true',help='write conservative solver inputs on all grids')
    args = parser.parse_args()
    print(json.dumps(generate(args.out,evolution=args.evolution),indent=2))
