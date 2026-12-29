"""Independent CPU readback and lossless Zarr 3 archive of a masked four-arm run.

The audit reads one snapshot at a time. No simulation kernels, CUDA runtime or
private data paths are imported. The caller chooses new, private output paths.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy import ndimage
import zarr
from zarr.codecs import BloscCodec


ARMS = ('M1','M2','M3','M4')
FIELDS = 'PINEOV'
LEDGER = ('division_ml','clearance_ml','external_division_ml','external_death_ml',
          'outward_ml','inward_ml','transfer_PI_ml','transfer_IP_ml',
          'integrated_mean_a','integrated_mean_b')
STATIC = ('mask','brain','labels','diffusion')
STENCIL = ndimage.generate_binary_structure(3,1).astype('u1')
STENCIL[1,1,1] = 0


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _same(x, y, label, atol=1.e-9, rtol=1.e-9):
    _check(np.shape(x)==np.shape(y) and np.allclose(x,y,atol=atol,rtol=rtol),
           f'{label} differs from independent readback')


def _digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def _write(path, value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')


def _files(path):
    return {p.relative_to(path).as_posix():p for p in path.rglob('*') if p.is_file()}


def verify_inventory(archive, inventory):
    """Check all compressed chunks and metadata, detecting missing or extra files."""
    listed=json.loads(inventory.read_text())
    actual=_files(archive)
    _check(listed and listed.keys()==actual.keys(),'Zarr inventory file set changed')
    for key,path in actual.items():
        _check(_digest(path)==listed[key],f'Zarr inventory mismatch for {key}')
    return len(listed)


def _controls(run, meta, initial, rows):
    """Count active voxels per 4 mm patch, then test both pre-feedback rates."""
    mask=initial['mask']
    labels=initial['labels']
    n=mask.shape[0]//4
    days=meta['days']
    contrast=meta['contrast']
    _check(0<=contrast<1 and meta['patch_mm']==4,'Invalid patch protocol')
    # The control map uses source precision, whereas the two reported
    # threshold volumes use float64 addition of saved P and I.
    groups=1+(initial['diffusion']>=.075).astype('u1')
    for cut in (.02,.2,.5):
        groups += 2*((initial['P']+initial['I'])>=cut).astype('u1')
    groups *= mask

    def tally(x):
        return x.reshape((n,4)*3).sum((1,3,5)).ravel()

    counts=np.stack([tally(groups==g) for g in range(1,9)])
    lesion=tally(labels>0)
    volume=counts.sum(0)
    sizes=counts.sum(1)
    active=sizes>0
    with np.load(run/'replay.npz',allow_pickle=False) as data:
        _check(int(data['completed'])==days and float(data['patch_mm'])==4 and
               float(data['contrast'])==contrast,'Replay duration or settings changed')
        _check(np.array_equal(data['groups'],groups),'Replay group map changed')
        perm,history,factors,previous=[data[k] for k in ('permutation','history','factors','initial')]
        _check(history.shape==(days,n**3) and history.dtype==bool and factors.shape==(days,8,2)
               and previous.shape==(n**3,) and not history[:,volume==0].any(),'Invalid patch history')
        _check(perm.dtype.kind in 'iu' and np.array_equal(np.sort(perm),np.arange(n**3))
               and np.array_equal(volume[perm],volume),'Invalid tissue-weighted permutation')
    levels=.1*np.array([[1-contrast,1+contrast],[1+contrast,1-contrast]])
    levels32=levels.astype('f4')
    max_regional=max_global=0.
    for day,state in enumerate(history,1):
        info=rows[day]['match']
        moved=state[perm]
        def table(s):
            plus=counts@s
            return np.stack((sizes-plus,plus),axis=1)
        local,shuffled=table(state),table(moved)
        _check(np.array_equal(local.sum(0),shuffled.sum(0)),'Global counts changed')
        wanted=local@levels
        raw=shuffled@levels
        expected=np.divide(wanted,raw,out=np.ones_like(raw),where=raw>0)
        coef=factors[day-1]
        _same(coef,expected,'Regional factor',1.e-12,1.e-12)
        _same(info['global_factors'],[1.,1.],'Global factor')
        _check(len(info['factors'])==8,'Missing regional factor')
        for ok,logged,value in zip(active,info['factors'],coef):
            if ok:
                _same(logged,value,'Logged regional factor',1.e-12,1.e-12)
            else:
                _check(logged is None,'Absent group has a logged factor')
        corrected=coef.astype('f4')[:,None,:]*levels32[None]
        observed=(shuffled[:,:,None]*corrected).sum(1)
        target=wanted[active]/sizes[active,None]
        err=np.abs(observed[active]/sizes[active,None]-target)
        _check(np.all(err<=1.e-8+1.e-6*np.abs(target)),'Regional rate error')
        plain=local@levels32.astype('f8')
        moved_totals=shuffled@levels32.astype('f8')
        means=np.stack((np.full(2,np.float32(.1)),plain.sum(0)/volume.sum(),
                        moved_totals.sum(0)/volume.sum(),observed.sum(0)/volume.sum()))
        _same(info['imposed_means'],means,'Imposed means')
        _same(info['max_error'],err.max(),'Regional error',1.e-12)
        _same(info['disruption'],lesion@(state!=moved)/lesion.sum(),'Disruption',1.e-7)
        _same(info['switch_fraction'],np.count_nonzero(previous!=state)/np.count_nonzero(volume),'Switch fraction')
        max_regional=max(max_regional,float(err.max()))
        max_global=max(max_global,float(np.abs(means[1]-means[2]).max()))
        previous=state
    return dict(maximum_global_error=max_global,maximum_regional_error=max_regional,
                group_voxels=sizes.tolist(),matched_updates=days)


def _oxygen(fields, full_o, mask, degree):
    """Rebuild the tissue stencil in dense image coordinates, in float64."""
    p,i,n,o,v=[fields[k].astype('f8',copy=False) for k in 'PINOV']
    f=v/(1+p+i+n)
    q=p+.5*i
    _check(f.sum()>0,'Missing oxygen supply')
    net=f*(1-o)-q*o/(.1+o)
    # Missing neighbours contribute neither an off-diagonal entry nor degree.
    lap=ndimage.convolve(full_o,STENCIL,mode='constant',cval=0.)[mask]-degree*o
    def norm(x):
        return np.sqrt(np.sum(x*x))
    defect=norm(net+4*lap)/(norm(f)+norm(q))
    balance=abs(net.sum())/(f+q).sum()
    _check(defect<=1.e-6 and balance<=1.e-6,'Saved oxygen residual or balance failed')
    return float(defect),float(balance)


def _measure(fields, outside, logged, baseline, where):
    p,i,n,e,o,v=(fields[k] for k in FIELDS)
    c=p.astype('f8')+i
    occ=float((c+n).max())
    _check(max(occ,o.max(),v.max())<=1+1.e-6,f'Upper bound violated {where}')
    def ml(x):
        return float(x.sum(dtype='f8')/1000)
    result=dict(P_ml=ml(p),I_ml=ml(i),N_ml=ml(n),E_integral=ml(e),viable_ml=ml(c),
                external_ml=ml(c[outside]),O_mean=float(o.mean()),O_min=float(o.min()),
                V_mean=float(v.mean(dtype='f8')),occupancy_max=occ)
    for code,cut in [('020',.2),('030',.3)]:
        count=int(np.count_nonzero(c>=cut))
        _check(count==logged['count_'+code],f'count_{code} mismatch {where}')
        result['count_'+code]=count
        result['volume_'+code+'_ml']=count/1000
    book=logged['ledger']
    if baseline is None:
        _check(not book,'Nonempty baseline ledger')
        book=dict.fromkeys(LEDGER,0.)
        baseline=result
    _check(set(book)==set(LEDGER) and all(np.isfinite(v) and v>=-1.e-8 for v in book.values()),
           f'Invalid transfer ledger {where}')
    start=baseline['viable_ml']+baseline['N_ml']
    delta=result['external_ml']-baseline['external_ml']
    change=result['viable_ml']+result['N_ml']-start
    birth,clearance=book['division_ml'],book['clearance_ml']
    inflow,outflow=book['outward_ml'],book['inward_ml']
    ext_birth,ext_death=book['external_division_ml'],book['external_death_ml']
    balance=abs(change-birth+clearance)/max(.001,start,birth+clearance)
    external=abs(delta-inflow+outflow-ext_birth+ext_death)/max(
        .001,baseline['external_ml'],inflow+outflow+ext_birth+ext_death)
    _check(max(balance,external)<=1.e-5,f'Occupied or external balance failed {where}')
    result.update(external_change_ml=delta,balance_residual=balance,external_residual=external)
    for key,value in result.items():
        _same(value,logged[key],f'{key} {where}')
    return dict(**result,**{k:book[k] for k in LEDGER})


def _write_array(group,key,shape,chunks,dtype):
    codec=BloscCodec(cname='zstd',clevel=5,shuffle='bitshuffle',typesize=np.dtype(dtype).itemsize)
    return group.create_array(key,shape=shape,chunks=chunks,dtype=dtype,compressors=[codec],
                              config={'write_empty_chunks':True})


def _roundtrip(target,index,source):
    target[index]=source
    decoded=target[index]
    _check(source.dtype==decoded.dtype and source.shape==decoded.shape and
           source.tobytes(order='C')==decoded.tobytes(order='C'),'Zarr source-precision roundtrip failed')


def audit(initial,run,out,archive,*,expected_days=56,inventory=False):
    """Check signed logs against every saved state and archive all tissue samples."""
    start=time.monotonic()
    meta=json.loads((run/'run.json').read_text())
    report=json.loads((run/'report.json').read_text())
    rows=[json.loads(line) for line in (run/'daily.jsonl').read_text().splitlines()]
    days=meta['days']
    _check(days==expected_days and report['completed_days']==days,'Unexpected run duration')
    _check(meta['private'] and meta['volume_archive'] and report['passed'] and
           meta['arms']==report['arms']==list(ARMS) and report['seed']==meta['seed'] and
           meta['spacing_mm']==1 and meta['register']==1 and meta['dt_days']==.25,
           'Invalid or incomplete four-arm protocol')
    _check(meta['input_sha256']==_digest(initial),'Initial file hash changed')
    _check([r['day'] for r in rows]==list(range(days+1)) and
           all(set(r['arms'])==set(ARMS) for r in rows),'Daily log dates or arms changed')
    for arm in ARMS:
        _check({p.name for p in (run/arm).glob('*.npz')}=={f'day{t:03}.npz' for t in range(days+1)},
               f'Invalid snapshot dates for {arm}')
    for row in rows:
        accepted=row['step']['accepted_dt']
        _check(sum(accepted)==int(row['day']>0) and all(dt in (.25/2**k for k in range(7)) for dt in accepted),
               'Invalid accepted substeps')
    with np.load(initial,allow_pickle=False) as f:
        init={k:f[k] for k in (*STATIC,*'PINEV','origin_xyz','start_zyx')}
    mask=init['mask']
    _check(mask.dtype==bool and mask.shape==(meta['grid_size'],)*3 and mask.shape[0]%4==0 and
           ndimage.label(mask)[1]==1 and np.array_equal(init['origin_xyz'],meta['origin_xyz']),
           'Unsupported grid or spatial metadata')
    _check(all(a.shape==mask.shape and np.isfinite(a).all() and not a[~mask].any()
               for k,a in init.items() if k not in ('origin_xyz','start_zyx')) and
           init['labels'].any(),'Invalid anatomy or baseline support')
    degree=ndimage.convolve(mask.astype('u1'),STENCIL,mode='constant',cval=0)[mask]
    outside=init['labels'][mask]==0
    summary=_controls(run,meta,init,rows)
    count=int(mask.sum())
    _check(not out.exists() and not archive.exists(),'Audit and archive paths must both be new')
    out.mkdir(mode=0o700,parents=True)
    archive.mkdir(mode=0o700,parents=True)
    store=zarr.open_group(store=str(archive),mode='a',zarr_format=3)
    attrs=dict(private=True,register=1,arms=list(ARMS),days=list(range(days+1)),fields=list(FIELDS),
        shape_zyx=list(mask.shape),origin_xyz=meta['origin_xyz'],start_zyx=init['start_zyx'].tolist(),
        spacing_mm=1,patch_mm=4,patch_origin_xyz=meta['patch_origin_xyz'],active_voxels=count,
        seed=meta['seed'],contrast=meta['contrast'],input_sha256=meta['input_sha256'],
        run_sha256=_digest(run/'run.json'),replay_sha256=_digest(run/'replay.npz'),
        axes=['day','active_cell'],layout='dense[mask] = group[arm][field][day], C-order ZYX, zero elsewhere',
        coordinates='origin_xyz is the RAS millimetre centre of voxel ZYX (0,0,0)',
        units=dict(P='fraction',I='fraction',N='fraction',E='fluid index',O='normalized availability',V='abundance'),
        precision={'O':'float64','PINEV':'float32'})
    store.attrs.update(attrs)
    for key in STATIC:
        a=init[key]
        _roundtrip(_write_array(store,key,a.shape,a.shape,a.dtype),slice(None),a)
    targets={}
    for arm in ARMS:
        group=store.create_group(arm)
        targets[arm]={k:_write_array(group,k,(days+1,count),(1,count),'<f8' if k=='O' else '<f4') for k in FIELDS}
    bases={}
    records=[]
    saved=0
    first_oxygen=None
    for t,row in enumerate(rows):
        current={}
        for arm in ARMS:
            where=f'{arm} day {t}'
            path=run/arm/f'day{t:03}.npz'
            saved+=path.stat().st_size
            fields={}
            with np.load(path,allow_pickle=False) as src:
                _check(set(src.files)==set(FIELDS),f'Missing field {where}')
                for k in FIELDS:
                    a=src[k]
                    _check(a.shape==mask.shape and a.dtype==targets[arm][k].dtype,
                           f'Wrong shape or precision {where} {k}')
                    _check(not a[~mask].any(),f'Nonzero outside tissue {where} {k}')
                    fields[k]=a[mask]
                    _check(np.isfinite(fields[k]).all() and fields[k].min()>=-1.e-6,
                           f'Lower bound or finite check failed {where} {k}')
                    if k=='O':
                        full_o=a
                        if t==0:
                            if first_oxygen is None:
                                first_oxygen=fields[k]
                            _check(np.array_equal(fields[k],first_oxygen),'Oxygen baseline changed across arms')
                    elif t==0:
                        _check(np.array_equal(a,init[k]),f'Changed baseline {where} {k}')
            residual,balance=_oxygen(fields,full_o,mask,degree)
            measurements=_measure(fields,outside,row['arms'][arm],bases.get(arm),where)
            bases.setdefault(arm,measurements)
            for k,x in fields.items():
                _roundtrip(targets[arm][k],t,x)
            current[arm]=dict(day=t,arm=arm,**measurements,oxygen_residual=residual,oxygen_balance=balance)
        a,b=current['M2'],current['M4']
        deltas=dict(delta_external_ml=a['external_change_ml']-b['external_change_ml'],
                    delta_020_ml=(a['count_020']-b['count_020'])/1000,
                    delta_030_ml=(a['count_030']-b['count_030'])/1000)
        for key,value in deltas.items():
            _same(value,row[key],key)
            if t==days:
                _same(value,report[key],'Final '+key)
        records.extend(dict(**entry,**deltas) for entry in current.values())
        if t%7==0 or t==days:
            print(f'Verified and archived day {t}/{days} in {time.monotonic()-start:.1f} s',flush=True)
    with (out/'daily.csv').open('x',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=records[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    files=_files(archive)
    chunks={p for p in files if '/c/' in p}
    expected={f'{a}/{k}/c/{t}/0' for a in ARMS for k in FIELDS for t in range(days+1)}
    _check(chunks==expected|{k+'/c/0/0/0' for k in STATIC},'Missing or extra physical Zarr chunks')
    if inventory:
        inv=out/'inventory.json'
        _write(inv,{key:_digest(path) for key,path in files.items()})
        summary['inventory_sha256']=_digest(inv)
    summary.update(attrs,passed=True,snapshots=len(records),snapshot_bytes=saved,
                   zarr_assets=len(files),field_chunks=len(expected),static_chunks=len(STATIC),
                   zarr_bytes=sum(p.stat().st_size for p in files.values()),
                   maximum_oxygen_residual=max(x['oxygen_residual'] for x in records),
                   maximum_oxygen_balance=max(x['oxygen_balance'] for x in records),
                   maximum_balance_residual=max(x['balance_residual'] for x in records),
                   maximum_external_residual=max(x['external_residual'] for x in records),
                   daily_sha256=_digest(out/'daily.csv'),audit_seconds=time.monotonic()-start)
    _write(out/'audit.json',summary)
    return summary


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('initial','run','out','archive'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--inventory',action='store_true',help='Also hash all compressed chunks and metadata')
    args=parser.parse_args()
    result=audit(args.initial,args.run,args.out,args.archive,inventory=args.inventory)
    print(f"Verified {result['snapshots']} snapshots, {result['zarr_bytes']/2**30:.3f} GiB archive")
