"""One fixed initialization, complete four-arm run and optional paired repeats."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import placement_ops as ops
from .placement_controls import PatchControls
from .scale import _digest, _json, _record, ARMS
from .scale_ops import total, SPACE


def metrics(state,grid,w,ledger,baseline,names):
    p,i,n,e,o,v=state
    viable=p.double()+i.double()
    ml=grid.h**3/1000
    size=grid.idx.numel()
    fields=dict(P_ml=total(p)*ml,I_ml=total(i)*ml,N_ml=total(n)*ml,E_integral=total(e)*ml,
        viable_ml=total(viable)*ml,external_ml=total(viable*w)*ml,O_mean=total(o)/size,
        V_mean=total(v)/size,O_min=grid._pack(o).amin(1),occupancy_max=(viable+n).amax(SPACE))
    for label,cut in [('020',.2),('030',.3)]:
        fields['count_'+label]=(viable>=cut).sum(SPACE)
        fields['volume_'+label+'_ml']=fields['count_'+label].double()*ml
    values=torch.stack([x.double() for x in fields.values()],1).tolist()
    results={}
    for j,key in enumerate(names):
        a=dict(zip(fields,values[j]))
        for cut in ('020','030'):
            a['count_'+cut]=int(a['count_'+cut])
        base=baseline[key] if baseline else a
        delta=a['external_ml']-base['external_ml']
        book={k:float(x[j]) for k,x in ledger.items()}
        a.update(ledger=book,external_change_ml=delta,balance_residual=0.,external_residual=0.)
        if book:
            start=base['viable_ml']+base['N_ml']
            gain=a['viable_ml']+a['N_ml']-start
            birth,loss=book['division_ml'],book['clearance_ml']
            out,inward=book['outward_ml'],book['inward_ml']
            births,deaths=book['external_division_ml'],book['external_death_ml']
            a['balance_residual']=abs(gain-birth+loss)/max(ml,start,birth+loss)
            a['external_residual']=abs(delta-out+inward-births+deaths)/max(ml,base['external_ml'],out+inward+births+deaths)
            if max(a['balance_residual'],a['external_residual'])>1e-5:
                raise ArithmeticError('Occupied or exterior balance failed')
        results[key]=a
    return results


@torch.inference_mode()
def run(initial,root,*,seed=42,days=56,device='cuda',paired=False,contrast=.5):
    """Additional draws advance only M2 through M4 and save daily metrics and replay."""
    start=time.monotonic()
    if days<1:
        raise ValueError('Require a positive duration')
    root.mkdir(mode=0o700,parents=True,exist_ok=False)
    use_cuda=torch.device(device).type=='cuda'
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    names=ARMS[1:] if paired else ARMS
    with np.load(initial,allow_pickle=False) as src:
        def read(k):
            return torch.as_tensor(src[k],device=device)
        m=read('mask')
        lesion=read('labels')>0
        origin=src['origin_xyz']
        p,i,n,e,v=[read(k) for k in 'PINEV']
        upper=read('diffusion')>=.075
    if not m.any() or (lesion&~m).any() or any((x[~m]!=0).any() for x in (p,i,n,e,v)):
        raise ValueError('Invalid placement support')
    grid=ops.MaskedGrid(m)
    groups=1+upper.long()
    for cut in (.02,.2,.5):
        groups+=2*((p+i)>=cut).long()
    groups*=m
    d=torch.where(upper,.15,.05)*m
    w=(m&~lesion).float()
    control=PatchControls(groups,lesion,days,seed,contrast)
    files=['placement_ops.py','placement_controls.py','placement_run.py','placement_input.py',
           'num_fields.py','scale.py','scale_ops.py','scale_controls.py']
    _json(root/'run.json',dict(private=True,register=1,arms=names,seed=seed,contrast=contrast,
          days=days,dt_days=.25,spacing_mm=1,grid_size=grid.n,patch_mm=4,origin_xyz=origin.tolist(),
          patch_origin_xyz=(origin-.5).tolist(),volume_archive=not paired,device=device,
          torch=str(torch.__version__),numpy=np.__version__,hardware=torch.cuda.get_device_name(device) if use_cuda else 'cpu',
          source_sha256={k:_digest(Path(__file__).parent/k) for k in files},input_sha256=_digest(initial)))
    o,first=grid.oxygen(*(x[None] for x in (p,i,n,v)),tol=1.e-9)
    state=tuple(x[None].expand(len(names),-1,-1,-1) for x in (p,i,n,e,o[0],v))
    rows,ledger,base=[],{},None
    for day in range(days+1):
        then=time.monotonic()
        match=None
        diagnostics=[first]
        accepted=[]
        retries=0
        if day:
            rates,match=control.rates(day-1,tuple(x[names.index('M2')] for x in state))
            if paired:
                rates=rates[1:]
            pending=[.25]*4
            diagnostics=[]
            while pending:
                dt=pending.pop()
                try:
                    candidate,changes,diag=ops.advance(state,rates,grid,d,w,dt)
                except ArithmeticError:
                    if dt<=.25/64:
                        raise
                    retries+=1
                    pending.extend([dt/2,dt/2])
                    continue
                state=candidate
                for k,value in changes.items():
                    ledger[k]=ledger.get(k,0.)+value
                accepted.append(dt)
                diagnostics.append(diag)
        step=dict(accepted_dt=accepted,rejected=retries,
            residual_max=max(x['residual_max'] for x in diagnostics),
            integrated_balance_max=max(x['integrated_balance_max'] for x in diagnostics),
            oxygen_iterations=sum(x['iterations'] for x in diagnostics),
            cg_iterations=sum(x['cg_iterations'] for x in diagnostics))
        arms=metrics(state,grid,w,ledger,base,names)
        if base is None:
            base=arms
        compute=time.monotonic()-then
        if not paired:
            _record(state,day,root)
        temp=root/'replay.tmp'
        control.save(temp,day)
        temp.replace(root/'replay.npz')
        def gap(key):
            return arms['M2'][key]-arms['M4'][key]
        row=dict(day=day,wall_seconds=time.monotonic()-start,compute_seconds=compute,
            io_seconds=time.monotonic()-then-compute,match=match,step=step,arms=arms,
            delta_external_ml=gap('external_change_ml'),delta_020_ml=gap('count_020')/1000,
            delta_030_ml=gap('count_030')/1000)
        with (root/'daily.jsonl').open('a') as f:
            f.write(json.dumps(row,allow_nan=False)+'\n')
        rows.append(row)
        print(f'Day {day:02d}/{days}: {time.monotonic()-then:.2f} s, oxygen {step["residual_max"]:.2g}',flush=True)
    report=dict(passed=True,completed_days=days,seed=seed,arms=names,wall_seconds=rows[-1]['wall_seconds'],
          compute_seconds=sum(x['compute_seconds'] for x in rows),io_seconds=sum(x['io_seconds'] for x in rows),
          peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if use_cuda else None,
          max_residual=max(x['step']['residual_max'] for x in rows),
          max_balance=max(max(a['balance_residual'],a['external_residual']) for x in rows for a in x['arms'].values()),
          matched_max_error=max(x['match']['max_error'] for x in rows[1:]),
          rejected_substeps=sum(x['step']['rejected'] for x in rows),
          mean_disruption=float(np.mean([x['match']['disruption'] for x in rows[1:]])),
          factor_warning_days=[x['day'] for x in rows[1:] if x['match']['warning_extreme_factor']],
          low_disruption_days=[x['day'] for x in rows[1:] if x['match']['warning_low_disruption']],
          **{k:rows[-1][k] for k in ('delta_external_ml','delta_020_ml','delta_030_ml')})
    _json(root/'report.json',report)
    return report


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--days',type=int,default=56)
    parser.add_argument('--paired',action='store_true')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args=parser.parse_args()
    run(args.input,args.out,seed=args.seed,days=args.days,paired=args.paired,device=args.device)
