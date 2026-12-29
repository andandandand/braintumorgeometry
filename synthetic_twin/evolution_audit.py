"""Recompute full-domain measurements from saved arrays and verify the Zarr readback."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy import ndimage
import zarr

from .archive import digest, encode, verify_store
from .evolution import DYNAMIC, timeline

ARMS=('M1','M2','M3','M4')


def compare_levels(previous,fine):
    error=abs(previous-fine)
    target=.01+.01*abs(fine)
    stable=bool(previous*fine>0 and abs(fine)>error)
    return dict(previous_ml=previous,fine_ml=fine,change_ml=error,limit_ml=target,
                within_limit=error<=target,sign_stable=stable,resolved=stable and error<=target)


def measurements(fields,coverage,h):
    p,i,n,e,o,v=(fields[k] for k in DYNAMIC)
    if not all(x.shape==coverage.shape and np.isfinite(x).all() and x.min()>=-1e-6
               for x in (p,i,n,e,o,v)) or max((p+i+n).max(),v.max(),o.max())>1+1e-6:
        raise ValueError('Saved state violates dimensions or bounds')
    unit=h**3/1000
    viable=p.astype('f8')+i
    def vol(x):
        return float(np.sum(x,dtype='f8')*unit)
    return dict(P_ml=vol(p),I_ml=vol(i),N_ml=vol(n),E_integral=vol(e),viable_ml=vol(viable),
                volume_020_ml=vol(viable>=.2),volume_030_ml=vol(viable>=.3),
                external_ml=vol(viable*(1.-coverage)),O_mean=float(o.mean(dtype='f8')),
                V_mean=float(v.mean(dtype='f8')))


def oxygen_residual(fields,h):
    """Independent no-flux stencil on the saved double-precision field."""
    p,i,n,o,v=[fields[k].astype('f8',copy=False) for k in 'PINOV']
    f=v/(1+p+i+n)
    q=p+.5*i
    r=f*(1-o)-q*o/(.1+o)+4*ndimage.laplace(o,mode='reflect')/h**2
    return float(np.linalg.norm(r)/(np.linalg.norm(f)+np.linalg.norm(q)))


def audit(run,initial,output,write_store=True):
    start=time.monotonic()
    rows=timeline(run)
    if len(rows)!=57 or not json.loads((run/'report.json').read_text())['passed']:
        raise ValueError('Incomplete or unverified production run')
    output.mkdir(parents=True,exist_ok=True)
    with np.load(initial,allow_pickle=False) as f:
        static={k:f[k] for k in ('brain','labels','coverage')}
        day0={k:f[k] for k in 'PINEV'}
        if 'projectedE' in f:
            day0['E']=f['projectedE']
        elif 'E2' in f or 'E4' in f:
            raise ValueError('Missing physical projection of the initial fluid')
    if static['coverage'].shape!=(64,)*3:
        raise ValueError('Expected production grid')
    store=output/'evolution.zarr'
    summary=dict(arms=list(ARMS),days=list(range(57)),shape=[64]*3,spacing_mm=[1]*3,
        first_center_ras=[-31.5]*3,order='TZYX',fields=list(DYNAMIC),register=1,
        source='Synthetic coupled run',units=dict(P='fraction',I='fraction',N='fraction',
        E='fluid index',O='normalized availability',V='abundance'),precision={'O':'float64','others':'float32'})
    if write_store:
        z=zarr.open_group(store=str(store),mode='w',zarr_format=3)
        z.attrs.update(summary)
        for k,a in static.items():
            z.create_array(k,data=a,config={'write_empty_chunks':True})
    maxima={}
    records=[]
    saved=0
    residual=0.
    probes={}
    for arm in ARMS:
        if write_store:
            group=z.create_group(arm)
            targets={k:group.create_array(k,shape=(57,64,64,64),chunks=(1,64,64,64),
                        dtype='<f8' if k=='O' else '<f4',config={'write_empty_chunks':True}) for k in DYNAMIC}
        for t,r in enumerate(rows):
            path=run/arm/f'day{t:03}.npz'
            saved+=path.stat().st_size
            with np.load(path,allow_pickle=False) as file:
                x={k:file[k] for k in DYNAMIC}
            if t==0 and any(not np.array_equal(x[k],day0[k]) for k in day0):
                raise ValueError('Initial state differs from the physical projection')
            observed=measurements(x,static['coverage'],1)
            actual=r['arms'][arm]
            for k,val in observed.items():
                gap=abs(val-actual[k])
                maxima[k]=max(gap,maxima.get(k,0.))
                if not np.isclose(val,actual[k],rtol=2e-7,atol=1.e-8):
                    raise ValueError(f'Inconsistent metric {arm} day {t} {k} {val} {actual[k]}')
            residual=max(residual,oxygen_residual(x,1))
            if residual>1e-6:
                raise ValueError('Oxygen residual on saved field exceeds limit')
            if arm in ('M2','M4') and t%7==0:
                probes[f'{arm}-{t}']={k:[float(x[k][34,27,j]) for j in (38,44,49)] for k in DYNAMIC}
            for k,a in x.items():
                if a.dtype.str!=('<f8' if k=='O' else '<f4'):
                    raise ValueError(f'Source precision changed for {k}')
                if write_store:
                    targets[k][t]=a
                    if not np.array_equal(targets[k][t],a):
                        raise ValueError(f'Zarr mismatch for {arm} day {t} {k}')
            records.append(dict(day=t,arm=arm,**observed,**{k:actual[k] for k in
                ('external_change_ml','balance_residual','external_residual')}))
    with (output/'daily.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=records[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    summary.update(maximum_metric_error=maxima,maximum_oxygen_residual=residual,
                   snapshots=len(records),snapshot_bytes=saved,probe_zyx=[[34,27,j] for j in (38,44,49)],
                   probes=probes)
    if write_store:
        inventory={p.relative_to(store).as_posix():digest(p.read_bytes()) for p in store.rglob('*') if p.is_file()}
        (store/'inventory.json').write_bytes(encode(inventory))
        summary.update(zarr_assets=verify_store(store),zarr_bytes=sum(p.stat().st_size for p in
                    store.rglob('*') if p.is_file()),zarr_inventory_hash=digest(encode(inventory)))
    summary.update(audit_seconds=time.monotonic()-start)
    (output/'audit.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(f"Verified {len(records)} arm/dates and {len(records)*6} fields. Max O residual {residual:.3g}")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--initial',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--no-store',action='store_true')
    a=p.parse_args()
    audit(a.run,a.initial,a.out,not a.no_store)
