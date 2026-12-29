"""Cross-check placement geometry, private browser exports and the scientific archive."""
import argparse
import json
import os
from pathlib import Path
import zipfile
import zlib

import numpy as np
import zarr

from .evolution import ARMS, DYNAMIC, read_fields, timeline
from .placement_audit import verify_inventory
from .placement_input import require


def pixels(raw):
    """Unpack the exported RGB16 tile layout independently of the MDL producer."""
    require(raw[24:26]==bytes((16,2)) and raw[37:41]==b'IDAT','Expected RGB16 atlas')
    n=int.from_bytes(raw[33:37],'big')
    rows=np.frombuffer(zlib.decompress(raw[41:41+n]),'u1').reshape(1600,15361)
    require(not rows[:,0].any(),'Unexpected PNG filter')
    img=rows[:,1:].copy().view('>u2').reshape(1600,2560,3)
    return np.stack([img[y:y+160,x:x+160][::-1]
                     for y in range(0,1600,160) for x in range(0,2560,160)])


def verify_native(root):
    store=zarr.open_group(store=str(root/'placement.zarr'),mode='r')
    mask=store['mask'][:]
    with zipfile.ZipFile(root/'Omniverse.zip') as archive:
        require(archive.testzip() is None,'Damaged native package')
        info=json.loads(archive.read('Stage/manifest.json'))
        require(info['origin']==store.attrs['origin_xyz'] and info['days']==list(range(57)),
                'Stage origin or timeline mismatch')
        require(archive.read('Evidence/placement.mp4')==(root/'placement.mp4').read_bytes(),
                'Published movie differs from verified package')
        anatomy=pixels(archive.read('Stage/textures/brain.png'))
        expected=np.rint(store['brain'][:]*65535).astype('u2')
        require(all(np.array_equal(anatomy[...,j],expected) for j in range(3)),'Anatomy changed')
        for day in range(57):
            for group in ('PIN','EOV'):
                data=pixels(archive.read(f'Stage/textures/{group}{day:03}.png'))
                require(not data[~mask].any(),'Texture extends outside tissue')
                for j,k in enumerate(group):
                    source=store['M2'][k][day].astype('f4')
                    if k=='E':
                        source/=info['fluid_scale']
                    target=np.rint(np.clip(source,0,1)*65535).astype('u2')
                    require(np.array_equal(data[...,j][mask],target),'Texture mismatch '+k)
        return dict(textures=115,days=57,checked=True)


def legacy(pilot,old):
    """Check all saved states of the separate legacy scalar run. Never retranslate."""
    with np.load(pilot,allow_pickle=False) as host, np.load(old,allow_pickle=False) as run:
        for k in ('brain','mask','diffusion','spacing','labels','c0'):
            require(np.array_equal(run[k],host[k]),'Changed reference '+k)
        mask=host['mask']
        require(np.array_equal(run['days'],[0,7,14,28,56]),'Different legacy dates')
        for k in ('fk','hybrid','randomized','regional'):
            x=run[k]
            require(x.shape==(5,*mask.shape) and np.array_equal(x[0],host['c0'])
                    and np.isfinite(x).all() and not x[:,~mask].any()
                    and x.min()>=-1.e-6 and x.max()<=1+1.e-6,'Invalid scalar replay '+k)
    return 20


def verify(root):
    count=verify_inventory(root/'placement.zarr',root/'audit/inventory.json')
    store=zarr.open_group(store=str(root/'placement.zarr'),mode='r')
    audit=json.loads((root/'audit/audit.json').read_text())
    require(audit['passed'] and count==audit['zarr_assets'],'Unexpected store')
    mask=store['mask'][:]
    static={k:store[k][:] for k in ('brain','labels')}
    series=timeline(root/'main')
    n=0
    for name,step in [('daily',1),('weekly',7)]:
        path=root/(name+'.gtv')
        for j,arm in enumerate(ARMS):
            for d in range(0,57,step):
                s,f=read_fields(path,arm,d)
                require(s['origin']==store.attrs['origin_xyz'] and s['shape']==list(mask.shape)
                        and s['days']==list(range(0,57,step)) and s['arms']==list(ARMS),'Misregistered bundle')
                if not d:
                    for region,k in enumerate(['Core','Peritumoral','Enhancing'],1):
                        ix=np.subtract(s['landmarks'][k],s['origin'])
                        require(np.array_equal(ix,ix.astype(int)) and
                                f['labels'][tuple(ix.astype(int)[::-1])]==region,'Incorrect landmark')
                    require(len(s['metrics'][j])==len(series)==57,'Incomplete curve')
                    for t,v in enumerate(s['metrics'][j]):
                        gold=series[t]['arms'][arm]
                        require(v==dict(day=t,viable=gold['viable_ml'],edema=gold['E_integral'],
                                necrotic=gold['N_ml'],external=gold['external_ml']),'Curve changed')
                for k,ref in static.items():
                    require(np.array_equal(f[k],ref),'Static field changed')
                for k in DYNAMIC:
                    x=store[arm][k][d]
                    require(x.dtype==f[k].dtype and not f[k][~mask].any() and
                            np.array_equal(x,f[k][mask]),'Volume mismatch '+k)
                    n+=1
                if d%14==0:
                    print('Verified',name,arm,d,flush=True)
    return dict(passed=True,zarr_assets=count,browser_field_checks=n,days=57,arms=list(ARMS))


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--pilot',type=Path)
    parser.add_argument('--legacy',type=Path)
    parser.add_argument('--native-only',action='store_true')
    args=parser.parse_args()
    if args.native_only:
        result=verify_native(args.root)
        (args.root/'native-verified.json').write_text(json.dumps(result,indent=2)+'\n')
        print('Verified all native dates against the scientific archive.')
        raise SystemExit(0)
    report=verify(args.root)
    if args.legacy:
        if not args.pilot:
            parser.error('--legacy requires --pilot')
        report['legacy_observations']=legacy(args.pilot,args.legacy)
    (args.root/'verified.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Private data checks passed.')
