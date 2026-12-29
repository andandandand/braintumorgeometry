"""Write a synthetic Zarr v3 archive and a browser-readable, independently indexed copy."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import struct
import tempfile

import numpy as np
import zarr

from .phantom import regions, coordinates

UNITS = dict(brain='normalized intensity', P='fraction', I='fraction', N='fraction',
             E='relative fluid index', O='normalized availability', V='normalized abundance',
             labels='categorical',coverage='fraction', marker='overlay',projectedE='relative fluid index')
HERE = Path(__file__).parent


def digest(b):
    return hashlib.sha256(b).hexdigest()


def encode(d):
    return json.dumps(d,sort_keys=True,allow_nan=False,separators=(',',':')).encode()


def verify_store(root):
    root=Path(root)
    inventory=json.loads((root/'inventory.json').read_text())
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()
            and p.name!='inventory.json'}
    if actual!=inventory.keys():
        raise ValueError('Missing or unlisted Zarr asset')
    for path in actual:
        if digest((root/path).read_bytes())!=inventory[path]:
            raise ValueError('Zarr checksum mismatch')
    return len(actual)


class Bundle:
    """A fixed-size header, UTF-8 manifest and individually gzipped spatial arrays."""
    def __init__(self,path,store=None):
        self.path,self.store=Path(path),store
        self.z=zarr.open_group(store=str(store),mode='w',zarr_format=3) if store else None
        self.buf=tempfile.TemporaryFile(dir=self.path.parent)
        self.doc={'schema':1,'register':1,'order':'ZYX','spacingMm':[1,1,1],
                  'space':'RAS','center':'voxel','byteOrder':'little','units':UNITS,
                  'sets':[],'blocks':[],'source':'Synthetic verification, no patient input'}
        self.known={}

    def block(self,a,field):
        dtype='|u1' if field in ('labels','marker') else ('<f8' if a.dtype.itemsize==8 else '<f4')
        a=np.ascontiguousarray(a,dtype=dtype)
        if not np.isfinite(a).all():
            raise ValueError('Nonfinite input')
        raw=a.tobytes()
        key=(digest(raw),a.shape,dtype)
        if key in self.known:
            return self.known[key]
        payload=gzip.compress(raw,compresslevel=3,mtime=0)
        blocks=self.doc['blocks']
        loc=len(blocks)
        blocks.append(dict(offset=self.buf.tell(), length=len(payload), decoded=len(raw),
                    sha256=digest(payload), sourceHash=key[0], dtype=dtype))
        self.known[key]=loc
        self.buf.write(payload)
        return loc

    def add(self,ident,title,kind,origin,days,arms,values):
        shape=values['brain'].shape
        if len(shape)!=3 or any(a.shape[-3:]!=shape for a in values.values()):
            raise ValueError('Conflicting spatial sizes')
        xyz=np.eye(4)
        xyz[:3,3]=origin
        desc=dict(id=ident,title=title,kind=kind,shape=list(shape),origin=origin,
              affine=xyz.tolist(),days=days,arms=arms,refs={},
              fields=[k for k in UNITS if k in values and k in ('brain','P','I','N','E','O','V')],
              model={'scripted':'Q84 display test', 'computed':'Q69 source-free fluid',
                     'benchmark':'Q89 synthetic display'}[kind],
              static=[k for k,a in values.items() if a.ndim==3],
              settings=({'clearancePerDay':10.8, 'diffusionMm2PerDay':66.528,
                         'steps':96, 'method':'backward Euler'} if kind=='computed'
                        else {'day7ShellE':[.75,.875], 'day0ShellE':1}),
              hasLabels='labels' in values, draw='individual', coverage='full domain' if
              ident!='crop' else 'crop of full', cropXYZ=[6,14,20] if ident=='crop' else [0]*3)
        if self.z is not None:
            group=self.z.create_group(ident)
        for key,a in values.items():
            if key not in UNITS or (a.ndim!=3 and (a.ndim!=5 or a.shape[:2]!=(len(arms),len(days)))):
                raise ValueError('Unexpected field dimensions')
            refs=[]
            for j,arm in enumerate(arms):
                data=a if a.ndim==3 else a[j]
                if a.ndim==3 and j:
                    refs.append(refs[0])
                    continue
                refs.append([self.block(a,key)]*len(days) if a.ndim==3 else
                            [self.block(frame,key) for frame in data])
                if self.z is not None:
                    name=key if a.ndim==3 else arm+'/'+key
                    chunks=((1,) if data.ndim==4 else ())+tuple(min(64,n) for n in shape)
                    item=group.create_array(name,data=np.ascontiguousarray(data),chunks=chunks,
                            compressors=None,config={'write_empty_chunks':True})
                    if not np.array_equal(item[:],data):
                        raise ArithmeticError('Store readback failed')
            desc['refs'][key]=refs
        self.doc['sets'].append(desc)
        if self.z is not None:
            group.attrs.update(desc)

    def finish(self):
        manifest=encode(self.doc)
        if self.z is not None:
            self.z.attrs.update(self.doc)
            inventory={p.relative_to(self.store).as_posix():digest(p.read_bytes())
                       for p in self.store.rglob('*') if p.is_file()}
            (self.store/'inventory.json').write_bytes(encode(inventory))
            verify_store(self.store)
        with self.path.open('wb') as out:
            out.write(struct.pack('<4sI',b'GTV1',len(manifest)))
            out.write(hashlib.sha256(manifest).digest())
            out.write(manifest)
            self.buf.seek(0)
            while b:=self.buf.read(1<<20):
                out.write(b)
        self.buf.close()


def stress(out):
    """Unrelated, purely synthetic display pattern for the larger timing test."""
    b=Bundle(out/'stress.gtv')
    z,y,x=coordinates(((-77.5,77.5),(-120,120),(-120,120)),1)
    labels=regions(z,y,x,scale=2.5)
    r=np.sqrt((x/88)**2+(y/104)**2+(z/72)**2)
    brain=np.where(r<=1,.35+.32*r+.07*np.cos(x*.25+y*.09)*np.sin(z*.2),0).astype('<f4')
    del r
    one=np.array([0,.1,1,.15],'<f4')[labels]
    E=np.stack((one,np.where(labels==2,.75,one),one,np.where(labels==2,.875,one)))
    values=dict(brain=brain,labels=labels, E=E.reshape(2,2,*brain.shape),
                P=np.array([0,.0125,.045,.6],'<f4')[labels],
                I=np.array([0,.0125,.135,.2],'<f4')[labels],
                N=np.array([0,.82875,0,.004],'<f4')[labels],
                O=np.array([1,.1,.8,.45],'<f4')[labels]*(brain>0),
                V=np.where(brain>0,np.float32(.4),np.float32(0)))
    b.add('stress','Full size benchmark','benchmark',[-119.5,-119.5,-77.0],
          [0,7],['M2','M4'],values)
    b.finish()


def build(out):
    b=Bundle(out/'phantom.gtv',out/'simulation.zarr')
    with np.load(out/'full.npz',allow_pickle=False) as d:
        static={k:d[k] for k in d.files if k not in ('E','E2','E4')}
        static['E']=np.stack([[d['E'],d['E2']],[d['E'],d['E4']]])
        b.add('full','Layered phantom','scripted',[-31.5]*3,[0,7],['M2','M4'],static)
        b.add('crop','Translated crop','scripted',[-25.5,-17.5,-11.5],[0,7],['M2','M4'],
              {k:np.ascontiguousarray(v[...,20:52,14:54,6:54]) for k,v in static.items()})
    with np.load(out/'computed.npz',allow_pickle=False) as d:
        for name,title in [('fluid','Uniform clearance'),('pulse','Diffusion and clearance')]:
            b.add(name,title,'computed',[-31.5]*3,d['days'].tolist(),['Reference'],
                  dict(brain=static['brain'],E=d[name][None]))
    b.finish()
    (out/'manifest.json').write_text(json.dumps(b.doc,indent=2,allow_nan=False)+'\n')
    (out/'broken.gtv').write_bytes((out/'phantom.gtv').read_bytes()[:128])


def html(out):
    template=(HERE/'viewer.html').read_text()
    reader=(HERE/'reader.js').read_text()
    embed=base64.b64encode((out/'phantom.gtv').read_bytes()).decode('ascii')
    assert template.count('/*READER*/')==template.count('/*EMBED*/')==1
    page=template.replace('/*READER*/',reader).replace('/*EMBED*/','const DEMO_BASE64="'+embed+'";')
    (out/'GliomaLab.html').write_text(page)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--stress',action='store_true')
    p.add_argument('--html',action='store_true')
    p.add_argument('--only-html',action='store_true')
    a=p.parse_args()
    if not a.only_html:
        build(a.out)
    if a.stress:
        stress(a.out)
    if a.html or a.only_html:
        html(a.out)
