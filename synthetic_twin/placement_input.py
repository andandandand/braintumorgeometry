"""Verify an independently reconstructed training placement and crop empty margins."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy import ndimage


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(pilot, replay, side=160):
    """Both inputs are in the final host frame. The recorded shift is provenance."""
    qc=json.loads(pilot.with_suffix('.qc.json').read_text())
    require(qc==json.loads(replay.with_suffix('.qc.json').read_text()),'Placement metadata changed')
    require(qc['private'] is True and qc['split']=='train' and qc['coverage']==1.,'Unverified training input')
    affine=np.asarray(qc['affine_xyz_to_ras_mm'],float)
    require(affine.shape==(4,4) and np.isfinite(affine).all() and
            np.array_equal(affine[3],[0,0,0,1]) and np.allclose(affine[:3,:3],np.eye(3),atol=1e-6,rtol=0),
            'Expected an axis-aligned 1 mm RAS host')
    shift=np.asarray(qc['translation_zyx_mm'])
    require(shift.shape==(3,) and np.all(shift==np.round(shift)),'Invalid translation')
    with np.load(pilot,allow_pickle=False) as a, np.load(replay,allow_pickle=False) as b:
        fields=('brain','mask','labels','c0','diffusion','spacing')
        data={k:a[k] for k in fields}
        for k,v in data.items():
            copy=b[k]
            require(copy.dtype==v.dtype and np.array_equal(copy,v),'Reconstruction mismatch in '+k)
    require(data.pop('spacing').item()==1.,'Unexpected spacing')
    mask=data['mask']
    labels=data['labels']
    require(mask.dtype==np.bool_ and list(mask.shape)==qc['shape_zyx'] and mask.ndim==3,'Invalid mask')
    require(ndimage.label(mask)[1]==1 and abs(mask.sum()/1000-qc['brain_ml'])<1e-8,'Invalid host volume')
    for key,v in data.items():
        require(v.shape==mask.shape and np.isfinite(v).all() and v.min()>=0 and
                (key=='labels' or v.max()<=1) and not v[~mask].any(),'Invalid field '+key)
    require(labels.dtype==np.uint8 and np.array_equal(np.unique(labels),np.arange(4))
            and np.bincount(labels.ravel())[1:].tolist()==qc['label_voxels_123'],'Invalid label counts')
    require(np.all(data['diffusion'][mask]>0),'Missing tissue mobility')
    box=ndimage.find_objects(mask,max_label=1)[0]
    start=np.array([max(0,min((s.start+s.stop-side)//2,n-side)) for s,n in zip(box,mask.shape)])
    window=tuple(slice(k,k+side) for k in start)
    require(mask[window].shape==(side,)*3 and mask[window].sum()==mask.sum() and side%4==0,
            'Cropping would lose tissue or a partial patch')
    data={k:np.ascontiguousarray(v[window]) for k,v in data.items()}
    m,l,c=data['mask'],data['labels'],data.pop('c0')
    frac=np.array([.50,.50,.75,.25],'f4')[l]
    # The legacy smoothed C0, including its viable tail, is the common initial state.
    i=frac*c
    data.update(P=c-i,I=i,N=(1-c)*np.array([0,.85,0,.02],'f4')[l],
                E=np.array([0,.10,1.,.15],'f4')[l],V=m.astype('f4')*.4,
                origin_xyz=affine[:3,3]+start[::-1],start_zyx=start)
    require(np.allclose(data['P']+data['I'],c,rtol=1e-7,atol=0),'Viable field changed')
    require(np.all(data['P']+data['I']+data['N']<=1.000001),'Overfilled voxel')
    return data


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('pilot','replay','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    state=verify(args.pilot,args.replay)
    with args.out.open('xb') as f:
        np.savez_compressed(f,**state)
    print('Training placement, host, annotation, density, crop and RAS transform verified.')
