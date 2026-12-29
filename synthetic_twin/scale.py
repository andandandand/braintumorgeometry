"""Evolve register-v1 synthetic glioma fields on nested 64 mm host cubes.

python -m synthetic_twin.scale --input full.npz --out run --device cuda
Use --history run/replay.npz to project the same imposed coefficient fields
for PDE-only refinement. Omit it for an independently coupled paired run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from . import scale_ops as ops
from .scale_controls import Controls

ARMS = ('M1','M2','M3','M4')
KEYS = ('P','I','N','E','O','V')


def _digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def _json(path,value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def _initial(path,grid,device):
    with np.load(path,allow_pickle=False) as data:
        if ('E2' in data or 'E4' in data) and 'projectedE' not in data:
            raise ValueError('Refusing scripted fluid without projectedE')
        def read(key):
            a = data[key]
            if a.shape != (grid.n,)*3 or not np.isfinite(a).all() or a.min()<0:
                raise ValueError(f'Bad shape or values in {key}')
            return torch.as_tensor(a,device=device,dtype=torch.float32)
        p,i,n,e,v,coverage = [read(k) for k in ('P','I','N','projectedE' if 'projectedE' in data else 'E','V','coverage')]
    if (p+i+n).max()>1+1e-6 or v.max()>1 or coverage.max()>1:
        raise ValueError('Invalid host fractions')
    # The only host in this benchmark is fully occupied and has the
    # two registered tissue classes separated by x=6 mm, Q79.
    x = (torch.arange(grid.n,device=device)+.5)*grid.h-32
    d = torch.where(x < 6,.05,.15).expand_as(p)
    groups = 1+(d>=.075).long()
    for cut in (.02,.2,.5):
        groups += 2*((p+i)>=cut).long()
    o,diagnostics = grid.oxygen(*[a[None] for a in (p,i,n,v)],tol=1e-10)
    state = tuple(a[None].expand(4,-1,-1,-1) for a in (p,i,n,e,o[0],v))
    return state,d,groups,coverage,diagnostics


def _metrics(state,w,h,ledger,baseline):
    p,i,n,e,o,v = state
    ml = h**3/1000
    viable = p.double()+i.double()
    fields = dict(P_ml=ops.total(p)*ml,I_ml=ops.total(i)*ml,N_ml=ops.total(n)*ml,
                  E_integral=ops.total(e)*ml,O_min=o.amin(ops.SPACE),O_mean=o.mean(ops.SPACE),
                  V_mean=v.double().mean(ops.SPACE),viable_ml=ops.total(viable)*ml,
                  external_ml=ops.total(viable*w)*ml,occupancy_max=(viable+n).amax(ops.SPACE))
    for label,cut in [('020',.2),('030',.3)]:
        fields['count_'+label] = (viable >= cut).sum(ops.SPACE)
        fields['volume_'+label+'_ml'] = fields['count_'+label].double()*h**3/1000
    values = torch.stack([x.double() for x in fields.values()],1).tolist()
    result = {}
    for k,arm in enumerate(ARMS):
        a = dict(zip(fields,values[k]))
        for cut in ('020','030'):
            a['count_'+cut] = int(a['count_'+cut])
        base = baseline[arm] if baseline else a
        delta = a['external_ml']-base['external_ml']
        book = {key:float(x[k]) for key,x in ledger.items()}
        a.update(ledger=book,external_change_ml=delta,balance_residual=0.,external_residual=0.)
        if book:
            occupied0 = base['viable_ml']+base['N_ml']
            occupied = a['viable_ml']+a['N_ml']
            source,clear = book['division_ml'],book['clearance_ml']
            out,inward = book['outward_ml'],book['inward_ml']
            births,deaths = book['external_division_ml'],book['external_death_ml']
            a['balance_residual'] = abs(occupied-occupied0-source+clear)/max(ml,occupied0,source+clear)
            a['external_residual'] = abs(delta-out+inward-births+deaths)/max(ml,base['external_ml'],out+inward+births+deaths)
            if max(a['balance_residual'],a['external_residual'])>1e-5:
                raise ArithmeticError(f'{arm} failed Q60 balance check: {a}')
        result[arm] = a
    return result


def _record(state,day,root):
    for j,arm in enumerate(ARMS):
        path = root/arm/f'day{day:03}.npz'
        path.parent.mkdir(exist_ok=True)
        temp = path.with_suffix('.tmp')
        with temp.open('wb') as stream:
            np.savez(stream,**{k:x[j].cpu().numpy() for k,x in zip(KEYS,state)})
        temp.replace(path)


def _resume(root,device):
    rows = [json.loads(line) for line in (root/'daily.jsonl').read_text().splitlines()]
    day = rows[-1]['day']
    if [r['day'] for r in rows] != list(range(day+1)):
        raise ValueError('Incomplete daily log')
    snapshots = []
    for arm in ARMS:
        with np.load(root/arm/f'day{day:03}.npz',allow_pickle=False) as data:
            snapshots.append([torch.as_tensor(data[k],device=device) for k in KEYS])
    ledger = {k:torch.tensor([rows[-1]['arms'][arm]['ledger'][k] for arm in ARMS],
                              device=device,dtype=torch.float64)
              for k in rows[-1]['arms']['M1']['ledger']}
    return rows,tuple(torch.stack(parts) for parts in zip(*snapshots)),ledger


def _run(args):
    timing = time.perf_counter
    started = timing()
    device = torch.device(args.device)
    if device.type=='cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats(device)
    h = args.spacing
    root = args.out
    root.mkdir(exist_ok=True,parents=True)
    file = root/'daily.jsonl'
    if not args.resume and ((root/'run.json').exists() or file.exists()):
        raise FileExistsError('Use a new run directory or --resume')
    if args.resume and args.save_every != 1:
        raise ValueError('Resuming requires daily snapshots')
    config = dict(register=1,grid_size=round(64/h),spacing_mm=h,dt_days=args.dt,
                  save_every=args.save_every,seed=args.seed,days=args.days,device=args.device,
                  torch=str(torch.__version__),numpy=np.__version__,platform=platform.machine(),
                  hardware=torch.cuda.get_device_name(device) if device.type=='cuda' else platform.processor(),
                  source_sha256={p.name:_digest(p) for p in (list(Path(__file__).parent.glob('scale*.py'))+
                                                            [Path(__file__).parent/'num_fields.py'])},
                  input_sha256=_digest(args.input),history_sha256=_digest(args.history) if args.history else None,
                  mode='prescribed' if args.history else 'coupled',neighbors=not args.no_neighbors,
                  gamma=0. if args.no_direct_oxygen else .5,patch_oxygen=not args.no_patch_oxygen,
                  contrast=args.contrast,origin_xyz_mm=[-32+h/2]*3,patch_origin_mm=[-32]*3,patch_mm=4,
                  precision='P I N E V float32, O and reductions float64')
    if args.resume:
        if json.loads((root/'run.json').read_text()) != config:
            raise ValueError('Source, configuration or inputs changed since checkpoint')
    else:
        _json(root/'run.json',config)
    grid = ops.Grid(config['grid_size'],h,device)
    state,d,groups,coverage,first = _initial(args.input,grid,device)
    w = 1-coverage
    control = Controls(groups,coverage,args.days,args.seed,device,args.history,args.contrast)
    rows,ledger,base = [],{},None
    if args.resume:
        rows,state,ledger = _resume(root,device)
        base = rows[0]['arms']
        if not control.frozen:
            control.restore(root/'replay.npz',rows[-1]['day'])
    before = rows[-1]['wall_seconds'] if rows else 0
    count = round(1/args.dt)
    for day in range(len(rows),args.days+1):
        tick = timing()
        match = None
        diagnostics = [first]
        accepted = []
        rejected = 0
        if day:
            rates,match = control.rates(day-1,tuple(x[1] for x in state),
                                       neighbors=config['neighbors'],patch_oxygen=config['patch_oxygen'])
            pending = [args.dt]*count
            diagnostics = []
            while pending:
                dt = pending.pop()
                try:
                    candidate,changes,diag = ops.advance(state,rates,grid,d,w,dt,gamma=config['gamma'])
                except ArithmeticError:
                    if dt <= args.dt/64:
                        raise
                    rejected += 1
                    pending.extend([dt/2,dt/2])
                    continue
                state = candidate
                for key,value in changes.items():
                    ledger[key] = ledger.get(key,0.)+value
                accepted.append(dt)
                diagnostics.append(diag)
        step = dict(accepted_dt=accepted,rejected=rejected,
                    residual_max=max(x['residual_max'] for x in diagnostics),
                    integrated_balance_max=max(x['integrated_balance_max'] for x in diagnostics),
                    oxygen_iterations=sum(x['iterations'] for x in diagnostics),
                    minimum=min(x.get('minimum',0.) for x in diagnostics))
        arms = _metrics(state,w,h,ledger,base)
        if base is None:
            base = arms
        compute = timing()-tick
        if args.save_every and (day%args.save_every==0 or day==args.days):
            _record(state,day,root)
        temp = root/'replay.tmp'
        control.save(temp,day)
        temp.replace(root/'replay.npz')
        def contrast(key):
            return arms['M2'][key]-arms['M4'][key]
        row = dict(day=day,wall_seconds=timing()-started+before,compute_seconds=compute,
                   io_seconds=timing()-tick-compute,match=match,step=step,arms=arms,
                   delta_external_ml=contrast('external_change_ml'),
                   delta_020_ml=contrast('count_020')*h**3/1000,
                   delta_030_ml=contrast('count_030')*h**3/1000)
        with file.open('a') as log:
            log.write(json.dumps(row,allow_nan=False)+'\n')
        rows.append(row)
        print(f"day {day:02d}/{args.days} | {timing()-tick:.3f}s | "
              f"oxygen {step['residual_max']:.3g} | M2-M4 exterior {row['delta_external_ml']:+.7f} mL",
              flush=True)
    report = dict(passed=True,completed_days=rows[-1]['day'],saved_states=len(list((root/'M1').glob('day*.npz'))),
                  wall_seconds=rows[-1]['wall_seconds'],compute_seconds=sum(x['compute_seconds'] for x in rows),
                  io_seconds=sum(x['io_seconds'] for x in rows),output_bytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),
                  peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
                  max_residual=max(x['step']['residual_max'] for x in rows),
                  max_balance=max(max(a['balance_residual'],a['external_residual']) for x in rows for a in x['arms'].values()),
                  matched_max_error=max(x['match']['max_error'] for x in rows[1:]),
                  accepted_substeps=sum(len(x['step']['accepted_dt']) for x in rows),
                  rejected_substeps=sum(x['step']['rejected'] for x in rows),
                  mean_disruption=float(np.mean([x['match']['disruption'] for x in rows[1:]])),
                  low_disruption_days=[x['day'] for x in rows[1:] if x['match']['warning_low_disruption']],
                  factor_warning_days=[x['day'] for x in rows[1:] if x['match']['warning_extreme_factor']],
                  delta_external_ml=rows[-1]['delta_external_ml'],delta_020_ml=rows[-1]['delta_020_ml'],
                  delta_030_ml=rows[-1]['delta_030_ml'])
    _json(root/'report.json',report)
    return report


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--history',type=Path)
    parser.add_argument('--spacing',type=float,choices=(.5,1.,2.),default=1.)
    parser.add_argument('--days',type=int,default=56)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cpu')
    parser.add_argument('--dt',type=float,default=.25)
    parser.add_argument('--save-every',type=int,default=1,help='0 for metrics and replay without volumes')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--no-neighbors',action='store_true')
    parser.add_argument('--no-direct-oxygen',action='store_true')
    parser.add_argument('--no-patch-oxygen',action='store_true')
    parser.add_argument('--contrast',type=float,default=.5)
    args = parser.parse_args(argv)
    if not (args.days>0 and args.save_every>=0 and 0<args.dt<=1. and
            abs(1/args.dt-round(1/args.dt))<1e-10 and 0<=args.contrast<1):
        parser.error('Require positive days, nonnegative save interval and dt dividing one day')
    if args.history and (args.no_neighbors or args.no_patch_oxygen):
        parser.error('Patch ablations require regenerated histories, omit --history')
    return _run(args)


if __name__ == '__main__':
    main()
