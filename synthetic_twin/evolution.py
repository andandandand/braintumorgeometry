"""Pack computed M2/M4 dates in GTV1 schema 2, with full-domain daily metrics."""
import argparse
import base64
import gzip
import json
from pathlib import Path
import struct

import numpy as np

from .archive import Bundle, HERE, digest

ARMS=('M2','M4')
DYNAMIC=('P','I','N','E','O','V')
STATIC=('brain','labels')
WEEKLY=tuple(range(0,57,7))


def timeline(run):
    rows = [json.loads(line) for line in (run/'daily.jsonl').read_text().splitlines()]
    if len(rows)<2 or [r['day'] for r in rows]!=list(range(len(rows))):
        raise ValueError('Daily history is missing or out of order')
    return rows


def pack(initial,run,dst,days,crop):
    """Stream snapshots into independent checked blocks. Only spatial arrays are cropped."""
    rows=timeline(run)
    days=list(days)
    if not days or days[0]!=0 or days[-1]!=len(rows)-1 or sorted(set(days))!=days:
        raise ValueError('Require strictly increasing saved days including both endpoints')
    xyz=[16,8,16] if crop else [0]*3
    shape=[36,40,44] if crop else [64]*3
    window=tuple(slice(k,k+n) for k,n in zip(xyz[::-1],shape))
    origin=[i-31.5 for i in xyz]
    affine=np.eye(4)
    affine[:3,3]=origin
    bundle=Bundle(dst)
    bundle.doc.update(schema=2,source='Computed synthetic six-field benchmark, register v1')
    refs={k:[[],[]] for k in STATIC+DYNAMIC}
    metrics=[]
    for arm in ARMS:
        series=[]
        for r in rows:
            a=r['arms'][arm]
            series.append(dict(day=r['day'],viable=a['viable_ml'],edema=a['E_integral'],
                               necrotic=a['N_ml'],external=a['external_ml']))
        metrics.append(series)
    desc=dict(id='coupled',title='Coupled evolution',kind='coupled',
              model='Six-field benchmark v1',shape=shape,origin=origin,
              affine=affine.tolist(),days=days,arms=list(ARMS),refs=refs,
              fields=['brain',*DYNAMIC],static=list(STATIC),hasLabels=True,
              draw='paired',coverage='crop of full' if crop else 'full domain',
              cropXYZ=xyz,lesionCenter=[6,-4,2],
              landmarks={'Core':[6.5,-4.5,2.5],'Enhancing':[12.5,-4.5,2.5],
                         'Peritumoral':[17.5,-4.5,2.5]},
              metricDays=[r['day'] for r in rows],metrics=metrics,
              metricScope='Full simulation domain',
              metricUnits={'viable':'mL','edema':'index·mL','necrotic':'mL','external':'mL'},
              description='Computed synthetic trajectories. Fixed day-zero annotation. One paired draw.')
    bundle.doc['sets'].append(desc)

    def store(a,key):
        dtype='|u1' if key=='labels' else '<f8' if key=='O' else '<f4'
        if a.shape!=(64,)*3 or a.dtype.str!=dtype:
            raise ValueError(f'Unexpected shape or precision for {key}: {a.shape}, {a.dtype}')
        return bundle.block(a[window],key)

    try:
        with np.load(initial,allow_pickle=False) as data:
            for k in STATIC:
                i=store(data[k],k)
                refs[k]=[[i]*len(days) for _ in ARMS]
        for j,arm in enumerate(ARMS):
            for d in days:
                with np.load(run/arm/f'day{d:03}.npz',allow_pickle=False) as a:
                    for k in DYNAMIC:
                        idx=store(a[k],k)
                        if j and d==0 and idx!=refs[k][0][0]:
                            raise ValueError(f'Different day-zero {k}')
                        refs[k][j].append(idx)
        bundle.finish()
    finally:
        bundle.buf.close()


def read_fields(path,arm,day):
    """Independently verify and read a single local export for cross-checks."""
    with path.open('rb') as f:
        magic,size=struct.unpack('<4sI',f.read(8))
        check=f.read(32)
        raw=f.read(size)
        if magic!=b'GTV1' or digest(raw)!=check.hex():
            raise ValueError('Header mismatch')
        doc=json.loads(raw)
        s,=doc['sets']
        if doc['schema']!=2 or 40+size+sum(b['length'] for b in doc['blocks'])!=path.stat().st_size:
            raise ValueError('Inconsistent schema or length')
        i,j=s['arms'].index(arm),s['days'].index(day)
        arrays={}
        for key,mapping in s['refs'].items():
            b=doc['blocks'][mapping[i][j]]
            f.seek(40+size+b['offset'])
            payload=f.read(b['length'])
            if digest(payload)!=b['sha256']:
                raise ValueError('Invalid compressed block')
            data=gzip.decompress(payload)
            if digest(data)!=b['sourceHash'] or len(data)!=b['decoded']:
                raise ValueError('Invalid array')
            arrays[key]=np.frombuffer(data,dtype=b['dtype']).reshape(s['shape'])
    return s,arrays


def embed(bundle,path):
    template=(HERE/'evolution.html').read_text()
    reader=(HERE/'evolution_reader.js').read_text()
    code=base64.b64encode(bundle.read_bytes()).decode('ascii')
    if template.count('/*READER*/')!=1 or template.count('/*EMBED*/')!=1:
        raise ValueError('Invalid viewer template')
    path.write_text(template.replace('/*READER*/',reader)
                    .replace('/*EMBED*/','const DEMO_BASE64="'+code+'";'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--initial',type=Path)
    parser.add_argument('--daily',action='store_true')
    parser.add_argument('--html',action='store_true')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    weekly=args.out/'weekly.gtv'
    if args.run:
        if not args.initial:
            parser.error('--initial is required for a run')
        pack(args.initial,args.run,weekly,WEEKLY,crop=True)
        if args.daily:
            pack(args.initial,args.run,args.out/'daily.gtv',range(57),crop=False)
    if args.html:
        embed(weekly,args.out/'GliomaEvolution.html')


if __name__=='__main__':
    main()
