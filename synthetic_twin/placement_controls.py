"""Reproducible, tissue-weighted patch controls on a cropped brain support."""
import numpy as np
import torch

from .scale_controls import _means, _random
from .scale_ops import cue, project


def adjacent(values):
    z=np.pad(values.astype(float),1)
    return (z[:-2,1:-1,1:-1]+z[2:,1:-1,1:-1]+z[1:-1,:-2,1:-1]+
            z[1:-1,2:,1:-1]+z[1:-1,1:-1,:-2]+z[1:-1,1:-1,2:])


class PatchControls:
    """A fixed permutation within each patch tissue-count class preserves global means."""
    def __init__(self,groups,lesion,days,seed,contrast=.5):
        n=groups.shape[0]
        if n%4 or groups.shape!=(n,n,n) or not 0<=contrast<1:
            raise ValueError('Require a cubic lattice of 4 mm patches and valid contrast')
        t=self.side=n//4
        self.device=groups.device
        self.n,self.contrast=n,contrast
        self.groups=groups.cpu().numpy().astype('u1')
        self.mask=groups>0
        self.ids=(groups-1).clamp_min(0).long()
        blocks=self.groups.reshape((t,4)*3).transpose(0,2,4,1,3,5).reshape(t**3,64)
        self.counts=np.stack([(blocks==g).sum(1) for g in range(1,9)])
        self.sizes=self.counts.sum(1)
        self.volume=self.counts.sum(0)
        self.inside=project(lesion.float(),t).flatten().cpu().numpy()*64
        self.present=self.volume>0
        if not self.inside.sum() or self.volume.sum()!=int(self.mask.sum()):
            raise ValueError('Invalid lesion or group IDs')
        self.degree=adjacent(self.present.reshape((t,)*3)).ravel()
        self.initial=(_random(seed,0,0).random(t**3)<.5)&self.present
        rng=_random(seed,1,0)
        self.permutation=np.arange(t**3)
        for size in range(1,65):
            indices=np.flatnonzero(self.volume==size)
            self.permutation[indices]=rng.permutation(indices)
        self.uniforms=np.stack([_random(seed,2,day).random(t**3) for day in range(days)])
        self.history=np.zeros((days,t**3),bool)
        self.factors=np.ones((days,8,2))

    def rates(self,day,arm,*,neighbors=True,patch_oxygen=True):
        p,i,n,_,o,_=arm
        previous=self.initial if not day else self.history[day-1]
        cues=torch.stack([p+i,(self.mask.float()-p-i-n),cue(o.float())*self.mask])
        c,h,z=project(cues,self.side).reshape(3,-1).cpu().numpy()*64/np.maximum(self.volume,1)
        plus=adjacent(previous.reshape((self.side,)*3)).ravel()
        hazard=.035+.1*np.where(previous,h,c)
        if patch_oxygen:
            hazard+=.1*np.where(previous,1-z,z)
        if neighbors:
            hazard+=.1*np.where(previous,self.degree-plus,plus)/np.maximum(self.degree,1)
        state=(previous^(self.uniforms[day]<-np.expm1(-hazard)))&self.present
        self.history[day]=state
        moved=state[self.permutation]
        pos,raw=self.counts@state,self.counts@moved
        if pos.sum()!=raw.sum():
            raise ArithmeticError('Permutation changed global tissue-weighted input')
        active=self.sizes>0
        wanted=_means(self.sizes,pos,self.contrast)
        coef=self.factors[day]
        coef[active]=(wanted/_means(self.sizes,raw,self.contrast))[active]
        bound=(1+self.contrast)/(1-self.contrast)
        if coef.min()<1/bound-1e-6 or coef.max()>bound+1e-6:
            raise ArithmeticError('Rate correction outside theoretical bounds')
        low,high=.1*(1-self.contrast),.1*(1+self.contrast)
        levels=np.array([[low,high],[high,low]],'f4')
        corrected=levels[None]*coef.astype('f4')[:,None,:]
        counts=np.stack([self.sizes-raw,raw],1)
        observed=(counts[:,:,None]*corrected).sum(1)/np.maximum(self.sizes[:,None],1)
        error=np.abs(observed[active]-wanted[active])
        if np.any(error>1.e-8+1.e-6*np.abs(wanted[active])):
            raise ArithmeticError('M4 regional match failed')
        def maps(states):
            pairs=torch.as_tensor(levels[states.astype('i1')],device=self.device)
            return project(pairs.T.reshape(2,self.side,self.side,self.side),self.n)
        local,shuffled=maps(state),maps(moved)
        regional=shuffled*torch.as_tensor(coef,device=self.device,dtype=torch.float32)[self.ids].movedim(-1,0)
        rates=torch.stack([torch.full_like(local,.1),local,shuffled,regional])*self.mask
        disruption=float(self.inside@(state!=moved)/self.inside.sum())
        rev=(corrected[:,:,0]-corrected[:,:,1])*(levels[:,0]-levels[:,1])<0
        outside=(corrected<levels.min()-1e-7)|(corrected>levels.max()+1e-7)
        info=dict(max_error=float(error.max()),global_factors=[1.,1.],disruption=disruption,
            switch_fraction=float((previous!=state).sum()/self.present.sum()),
            warning_low_disruption=disruption<.05,warning_extreme_factor=bool(((coef<.5)|(coef>2)).any()),
            factors=[f.tolist() if ok else None for f,ok in zip(coef,active)],
            preference_reversals=int((counts*rev).sum()),outside_range_count=int((counts[:,:,None]*outside).sum()),
            imposed_means=(rates.sum((-1,-2,-3),dtype=torch.float64)/int(self.volume.sum())).cpu().tolist())
        return rates,info

    def save(self,path,completed):
        with path.open('wb') as f:
            np.savez(f,initial=self.initial,permutation=self.permutation,uniforms=self.uniforms,
                     history=self.history[:completed],factors=self.factors[:completed],groups=self.groups,
                     completed=completed,patch_mm=4.,contrast=self.contrast)
