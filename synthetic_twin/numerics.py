"""Generate computed viewer data and Q90 verification evidence on CPU or CUDA.

    python -m synthetic_twin.numerics --out /tmp/gt-check --device cpu

The test suite exercises small numerical problems only. A passing file is
neither validation of a biological model nor a full-size Spark profile.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy import fft, integrate, ndimage, optimize
import torch

from . import num_fields as f


def fluid_examples(device):
    """Two genuine 64^3 source-free implicit integrations for the viewer."""
    t = 0.125
    diffusion, clearance = 66.528, 10.8
    dt = t/96
    exact = math.exp(-t*clearance)
    a = torch.arange(64, device=device, dtype=torch.float64)-31.5
    z, y, x = torch.meshgrid(a, a, a, indexing='ij')
    pulse = torch.exp(-((x-6)**2+(y+4)**2+(z-2)**2)/18)
    # A uniform mode has zero diffusive contribution. Evolve separately to
    # retain exactly constant values across all coordinates.
    initial = torch.ones_like(pulse)
    steps = [12, 24, 48, 96]
    finals = []
    for count in steps:
        current = initial
        for _ in range(count):
            current = current/(1+clearance*t/count)
        finals.append(float(current[0, 0, 0]))
    err = [abs(v-exact)/exact for v in finals]
    end = f.implicit(pulse, dt, diffusion, clearance, steps=96)
    # Round-off in the dense DCT produces ~1e-16 at the distant corners.
    # Record the excursion, require it to be tiny, and zero only those ulps
    # in the exported nonnegative display field. Never repair solver states.
    pulse0 = pulse.cpu().numpy()
    eig = 2-2*np.cos(np.pi*np.arange(64)/64)
    decay = clearance+diffusion*(eig[:, None, None]+eig[None, :, None]+eig[None, None, :])
    reference = fft.idctn(fft.dctn(pulse0, norm='ortho')/(1+dt*decay)**96, norm='ortho')
    pulse_error = float(np.max(np.abs(end.cpu().numpy()-reference)))
    conservation = abs(float(end.sum()/pulse.sum())-finals[-1])
    output = dict(days=np.array([0., t], dtype='<f8'),
                  fluid=torch.stack((initial, current)).cpu().numpy().astype('<f4'),
                  pulse=torch.stack((pulse, end.clamp_min(0))).cpu().numpy().astype('<f4'))
    report = dict(passed=bool(err[-1] < .01 and all(np.diff(err) < 0)
                              and pulse_error < 1e-10 and conservation < 1e-10
                              and float(end.min()) >= -1e-12),
                  days=[0., t], shape_zyx=[64]*3, spacing_mm=1., diffusion_mm2_day=diffusion,
                  clearance_day=clearance, substeps=steps, relative_errors=err, final_values=finals,
                  analytical_final=exact, probe_float32=float(output['fluid'][1, 34, 27, 49]),
                  pulse_center_ras_mm=[6,-4,2], pulse_sigma_mm=3.,
                  pulse_max_error_vs_scipy=pulse_error, pulse_relative_integral_defect=conservation,
                  pulse_min_before_export=float(end.min()), negative_roundoff_voxels=int((end < 0).sum()))
    return output, report


def local_reference(device, dtype):
    """An independent high-accuracy ODE integration checks each split update."""
    dt = 0.5
    values = (0.27, 0.13, 0.05, 0.48, 0.32, 0.17, 0.03)
    p, i, n, v, o, a, b = torch.tensor(values, device=device, dtype=dtype)
    pp, ii, pi, ip = f.exchange(p, i, a, b, dt)
    r = 0.04*1.25*o/(.25+o)
    new_p = f.birth(pp, ii, n, r, dt)
    death = 0.10/(1+(o/0.15)**4)
    q, j, m, lost, cleared = f.death(new_p, ii, n, death, death, dt)
    new_v = f.vascular(v, q+j, m, o, dt)
    # The independent reference integrates the underlying subproblems and
    # transfer counters rather than evaluating the implementation formulas.
    def step(fn, initial):
        solution = integrate.solve_ivp(lambda t, y: fn(*y), (0., dt), initial,
                                       method='DOP853', atol=1e-14, rtol=1e-13)
        if not solution.success:
            raise ArithmeticError(solution.message)
        return solution.y[:, -1]
    P,I,N,V,O,A,B = values
    P,I,out,back = step(lambda u,w,d,e: [B*w-A*u, A*u-B*w, A*u, B*w], [P,I,0.,0.])
    born, = step(lambda u: [0.04*1.25*O/(.25+O)*u*(1-u-I-N)], [P])
    d = .10/(1+(O/.15)**4)
    Q,J,dead = step(lambda u,w,l: [-d*u,-d*w,d*(u+w)], [born,I,0.])
    M, = step(lambda u: [-math.log(2)*u/28], [N+dead])
    W, = step(lambda w: [.03*(.4-w)+.05*(Q+J)*(1-O)*(1-w)-.04*M*w], [V])
    actual = torch.stack([pp,ii,pi,ip,new_p,q,j,m,lost,cleared,new_v]).double().cpu().numpy()
    expected = np.array([P,I,out,back,born,Q,J,M,dead,N+dead-M,W])
    error = float(abs(actual-expected).max())
    zero = p*0
    half = f.death(zero,zero,n,zero,zero,28.)[2]
    special = [half-n/2, f.birth(p,i,1-(p+i),r,dt)-p, f.vascular(v,p,n,o,dt,0,0,0)-v,
               f.exchange(p,i,zero,zero,dt)[0]-p, f.death(p,i,n,death,death,dt,0.)[-1]]
    special_error = float(torch.stack(special).abs().max())
    limit = 1e-10 if dtype == torch.float64 else 2e-6
    return dict(passed=max(error, special_error) <= limit, max_error_vs_scipy=error,
                max_limit_case_error=special_error, absolute_tolerance=limit)


def fluid_mode(device, dtype):
    n = 16
    dt = .25
    x = torch.arange(n, dtype=torch.float64, device=device)+.5
    mode = torch.cos(math.pi*x/n)
    y = f.implicit((1+.25*mode).expand(4,5,n).to(dtype), dt, 1., .25).double()
    mu = .25+4*math.sin(math.pi/(2*n))**2
    mean_error = abs(float(y.mean())-1/(1+dt*.25))
    amplitude_error = abs(2*float((y*mode).mean())-.25/(1+mu*dt))
    tol = 1e-9 if dtype == torch.float64 else 5e-6
    return dict(passed=max(mean_error,amplitude_error) <= tol, mean_error=mean_error,
                amplitude_error=amplitude_error, absolute_tolerance=tol)


def convergence(device):
    """Independent smooth spatial and temporal refinement at fixed times."""
    errors = {'space': [], 'time': [], 'fluid': []}
    lengths = [2.,1.,.5]
    intervals = [.5,.25,.125]
    for h in lengths:
        n = round(16/h)
        x = (torch.arange(n, device=device, dtype=torch.float64)+.5)*h
        phi = torch.cos(math.pi*x/16)
        # Manufactured nonstationary solution at t=1 with no-flux ends.
        wave = 0.25*math.exp(-1.)*phi
        diffusion = f.move(wave.add(1).div(2)[None,None,:],
                           (1-wave).div(2)[None,None,:], torch.ones_like(wave)[None,None,:],
                           torch.zeros_like(wave)[None,None,:], h, 0.01)[0][0,0]
        lap = (diffusion-(wave+1)/2)*2/0.01
        errors['space'].append(float(((lap + (math.pi/16)**2*wave)**2).mean().sqrt()))
        # Reduce dt by four per halving so temporal and spatial fluid errors
        # both vanish. The spatial stencil check above isolates space alone.
        steps = round(16/h**2)
        y = f.implicit(1+.25*phi, 1./steps, 1., .25, h, steps)
        exact = math.exp(-.25)+.25*math.exp(-.25-(math.pi/16)**2)*phi
        errors['fluid'].append(float(((y-exact)**2).mean().sqrt()))
    # Noncommuting exact P/I exchange and birth. Reference is unsplit.
    reference = integrate.solve_ivp(
        lambda t, x: [-.2*x[0]+.1*x[1]+.04*x[0]*(1-sum(x)), .2*x[0]-.1*x[1]],
        (0., 2.), [.3,.1], rtol=1e-12, atol=1e-14, method='DOP853').y[:, -1]
    for dt in intervals:
        p,i,a,b = torch.tensor([.3,.1,.2,.1], dtype=torch.float64, device=device)
        for _ in range(round(2/dt)):
            p,i,*_ = f.exchange(p,i,a,b,dt)
            p = f.birth(p,i,p*0,.04,dt)
        errors['time'].append(float(np.sqrt(np.mean((np.array([float(p),float(i)])-reference)**2))))
    orders = {name: math.log2(err[1]/err[2]) for name,err in errors.items()}
    return dict(passed=all(all(np.diff(e) < 0) for e in errors.values())
                and orders['space'] >= 1.8 and orders['time'] >= .9,
                spacing_mm=lengths, time_step_days=intervals, rmse=errors, finest_order=orders)


def oxygen_check(device):
    p = torch.full((3,3,3), .2, dtype=torch.float64, device=device)
    o, residual = f.oxygen(p,p*0,p*0,p*2,1.)
    exact_error = float((o-.5).abs().max())
    p[1, 1, 1] = .42
    o, heterogeneous = f.oxygen(p,p*0,p*0,.4+0*p,1.)
    c = p.cpu().numpy()
    def equation(y):
        y = y.reshape(c.shape)
        return (4*ndimage.laplace(y, mode='reflect')+.4/(1+c)*(1-y)-c*y/(.1+y)).ravel()
    sol = optimize.root(equation, np.full(c.size,.5), tol=1e-11)
    independent = float(np.max(abs(o.cpu().numpy().ravel()-sol.x)))
    mask = torch.tensor([[[True, True, False, True]]], device=device)
    v = torch.tensor([[[.4,.4,0.,0.]]], device=device)
    rejected = False
    try:
        f.oxygen(v*0,v*0,v*0,v,1.,mask)
    except ValueError as exc:
        rejected = 'supply' in str(exc)
    return dict(passed=bool(sol.success and independent < 1e-9 and rejected and exact_error < 1e-10),
                unsupported_rejected=rejected, homogeneous_error=exact_error,
                max_relative_residual=max(residual,heterogeneous), max_error_vs_scipy=independent)


def matching_check(device):
    state = torch.tensor([1]+[-1]*9, dtype=torch.float64, device=device)
    target, raw = f.rates(state), f.rates(-state)
    groups = torch.ones_like(state, dtype=torch.long)
    result, audit = f.match(target, raw, groups)
    unchanged, _ = f.match(target, target, groups)
    balanced, global_audit = f.match(target, target.roll(1,1), groups)
    rejected = False
    try:
        f.match(target, raw*0, groups)
    except ValueError as exc:
        rejected = 'infeasible' in str(exc)
    return dict(passed=bool(rejected and torch.equal(unchanged, target)
                           and torch.allclose(balanced, target.roll(1,1))
                           and np.allclose(audit['factors'][0], [3/7,7/3])
                           and result[0,1] < result[1,1]),
                impossible_rejected=rejected, regional_factors=audit['factors'][0],
                global_factors=global_audit['factors'][0], preference_reversed=bool(result[0,1] < result[1,1]))


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    args.out.mkdir(exist_ok=True, parents=True)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
    data, fluid = fluid_examples(device)
    checks = {'fast_fluid':fluid, 'convergence':convergence(device),
              'oxygen':oxygen_check(device), 'matching':matching_check(device)}
    for dtype in (torch.float32,torch.float64):
        name = str(dtype).split('.')[-1]
        checks['reactions_'+name] = local_reference(device,dtype)
        checks['fluid_mode_'+name] = fluid_mode(device,dtype)
    from .num_coupled import integration_checks
    checks.update(integration_checks(device))
    report = dict(passed=all(check['passed'] for check in checks.values()), register_version=1,
                  scope='Q90 small synthetic verification only', device=args.device,
                  hardware=torch.cuda.get_device_name(device) if device.type=='cuda' else platform.machine(),
                  torch=torch.__version__, scipy=scipy.__version__, numpy=np.__version__, checks=checks,
                  source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in Path(__file__).parent.glob('num*.py')},
                  not_evaluated=['day-56 paired endpoint refinement','full-size Spark timing',
                                 'biological calibration on private data'])
    (args.out/'numerics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if not report['passed']:
        raise SystemExit('Failed numerical checks: '+', '.join(k for k,v in checks.items() if not v['passed']))
    np.savez_compressed(args.out/'computed.npz', **data)
    print(f"Passed {len(checks)} small-domain checks on {device}. "
          f"Three-hour computed fluid {fluid['probe_float32']:.8f} vs exact {fluid['analytical_final']:.8f}.")


if __name__ == '__main__':
    main()
