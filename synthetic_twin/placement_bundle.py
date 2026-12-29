"""Private, source-precision, full-grid GTV1 bundle for the masked solver."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import ndimage

from .archive import Bundle, digest
from .evolution import ARMS, DYNAMIC, STATIC, timeline


def describe(initial,days,rows):
    labels=initial['labels']
    first=initial['origin_xyz']
    a=np.eye(4)
    a[:3,3]=first
    points=np.argwhere(labels)[...,::-1]
    lo,hi=points.min(0),points.max(0)
    # Choose reproducible interior voxels, including irregular or concave labels.
    landmarks={}
    for code,name in enumerate(('Core','Peritumoral','Enhancing'),1):
        region=labels==code
        if not region.any():
            raise ValueError('Missing label')
        bounds=ndimage.find_objects(region,max_label=1)[0]
        block=np.pad(region[bounds],1)
        distances=ndimage.distance_transform_edt(block)
        point=np.array(np.unravel_index(distances.argmax(),distances.shape))-1
        zyx=point+np.array([s.start for s in bounds])
        landmarks[name]=(first+zyx[::-1]).tolist()
    metrics=[]
    for arm in ARMS:
        series=[]
        for r in rows:
            v=r['arms'][arm]
            series.append(dict(day=r['day'],viable=v['viable_ml'],edema=v['E_integral'],
                               necrotic=v['N_ml'],external=v['external_ml']))
        metrics.append(series)
    return dict(id='coupled',title='Private research composite',kind='coupled',
        model='Six-field model v1',shape=list(labels.shape),origin=first.tolist(),affine=a.tolist(),
        days=days,arms=list(ARMS),refs={k:[[],[]] for k in STATIC+DYNAMIC},
        fields=['brain',*DYNAMIC],static=list(STATIC),hasLabels=True,draw='paired',
        coverage='full domain',cropXYZ=[0]*3,lesionCenter=(first+(lo+hi)/2).tolist(),
        lesionRadii=((hi-lo+1)/2).tolist(),landmarks=landmarks,
        metricDays=[r['day'] for r in rows],metrics=metrics,metricScope='Full simulation domain',
        metricUnits={'viable':'mL','edema':'index·mL','necrotic':'mL','external':'mL'},
        description='Private research composite')


def compress(item):
    key,field,shape=item
    dtype='<f8' if key=='O' else '<f4'
    if field.shape!=shape or field.dtype.str!=dtype or not np.isfinite(field).all():
        raise ValueError('Unexpected stored field')
    raw=field.tobytes(order='C')
    checksum=digest(raw)
    payload=gzip.compress(raw,compresslevel=3,mtime=0)
    return key,payload,dict(sha256=digest(payload),sourceHash=checksum,
                            length=len(payload),decoded=len(raw),dtype=dtype)


def pack(initial,run,dst,days):
    rows=timeline(run)
    days=list(days)
    if len(days)<2 or days[0]!=0 or days[-1]!=len(rows)-1 or sorted(set(days))!=days:
        raise ValueError('Saved dates must be ordered and include both endpoints')
    config=json.loads((run/'run.json').read_text())
    report=json.loads((run/'report.json').read_text())
    with initial.open('rb') as src:
        checksum=hashlib.file_digest(src,'sha256').hexdigest()
    if not (report['passed'] and config['private'] and config['input_sha256']==checksum
            and report['completed_days']==days[-1] and config['volume_archive']):
        raise ValueError('Unverified run or different input')
    if dst.exists():
        raise FileExistsError(dst)
    bundle=Bundle(dst)
    bundle.doc.update(schema=2,source='Private composite')
    try:
        with np.load(initial,allow_pickle=False) as data:
            info=describe(data,days,rows)
            refs=info['refs']
            bundle.doc['sets'].append(info)
            for k in STATIC:
                idx=bundle.block(data[k],k)
                refs[k]=[[idx]*len(days) for _ in ARMS]
        blocks=bundle.doc['blocks']
        with ThreadPoolExecutor(max_workers=5) as pool:
            for j,arm in enumerate(ARMS):
                for d in days:
                    with np.load(run/arm/f'day{d:03}.npz',allow_pickle=False) as f:
                        items=[(k,f[k],tuple(info['shape'])) for k in DYNAMIC]
                    for k,payload,block in pool.map(compress,items):
                        if j and not d:
                            idx=refs[k][0][0]
                            if blocks[idx]['sourceHash']!=block['sourceHash']:
                                raise ValueError('Disagreement in paired initial fields')
                        else:
                            idx=len(blocks)
                            blocks.append(dict(block,offset=bundle.buf.tell()))
                            bundle.buf.write(payload)
                        refs[k][j].append(idx)
                    if d%7==0:
                        print('Packed',arm,d,flush=True)
        bundle.finish()
    finally:
        bundle.buf.close()


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('initial','run','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--weekly',action='store_true')
    args=parser.parse_args()
    pack(args.initial,args.run,args.out,range(0,57,7 if args.weekly else 1))
