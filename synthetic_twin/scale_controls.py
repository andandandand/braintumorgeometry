"""One physical 4 mm lattice, two transition directions, three paired arms."""
import numpy as np
import torch

from .scale_ops import cue, project

PATCHES = 16  # 64 mm host / 4 mm patch
M = PATCHES**3


def _random(seed,purpose,day):
    return np.random.default_rng(np.random.SeedSequence([seed,purpose,day]))


def _means(counts,positive,contrast):
    fractions = positive/np.maximum(counts,1)
    delta = (2*fractions-1)*contrast
    return .1*np.stack([1+delta,1-delta],1)


class Controls:
    """Match pre-feedback rates on the source grid then project if prescribed."""
    def __init__(self,groups,coverage,days,seed,device,history=None,contrast=.5):
        self.target = groups.shape[-1]
        self.device = device
        self.frozen = history is not None
        self.contrast = contrast
        self.groups = groups.cpu().numpy().astype(np.uint8)
        self.initial = _random(seed,0,0).random(M)<.5
        self.permutation = _random(seed,1,0).permutation(M)
        self.uniforms = np.stack([_random(seed,2,day).random(M) for day in range(days)])
        self.history = np.zeros((days,M),bool)
        self.factors = np.ones((days,8,2))
        if self.frozen:
            self.restore(history,days,True)
        self.prepare(coverage)

    def prepare(self,coverage):
        n = self.groups.shape[-1]
        width = n//PATCHES
        if n not in (32,64,128) or self.groups.shape != (n,)*3 or not (self.groups.min() >= 1 and self.groups.max() <= 8):
            raise ValueError('Invalid replay group map')
        blocks = self.groups.reshape((PATCHES,width)*3).transpose(0,2,4,1,3,5).reshape(M,-1)
        self.counts = np.array([(blocks==g).sum(1) for g in range(1,9)],dtype=np.int64)
        self.sizes = self.counts.sum(1)
        self.ids = torch.as_tensor(self.groups.astype(np.int64)-1, device=self.device)
        self.was_inside = project(coverage.double(),PATCHES).flatten().cpu().numpy()
        if self.was_inside.sum() <= 0:
            raise ValueError('Empty annotation')
        corners = np.indices((PATCHES,)*3)
        self.degree = (6-((corners==0)|(corners==PATCHES-1)).sum(0)).ravel()

    def save(self,path,completed):
        with path.open('wb') as stream:
            np.savez(stream,groups=self.groups,initial=self.initial,permutation=self.permutation,
                     uniforms=self.uniforms,history=self.history[:completed],factors=self.factors[:completed],
                     completed=completed,contrast=self.contrast,lower_ras=[-32.]*3,patch_mm=4.)

    def restore(self,path,completed,frozen=False):
        with np.load(path,allow_pickle=False) as src:
            if (float(src['contrast']) != self.contrast or int(src['completed']) < completed or
                float(src['patch_mm']) != 4 or not np.all(src['lower_ras']==-32.)):
                raise ValueError('Incompatible replay history length or settings')
            if frozen:
                self.groups = src['groups']
            elif not np.array_equal(self.groups,src['groups']):
                raise ValueError('Incompatible replay group map')
            self.initial = src['initial']
            self.permutation = src['permutation']
            if not np.array_equal(np.sort(self.permutation),np.arange(M)):
                raise ValueError('Invalid replay permutation')
            self.uniforms[:completed] = src['uniforms'][:completed]
            self.history[:completed] = src['history'][:completed]
            self.factors[:completed] = src['factors'][:completed]

    def _switch(self,previous,arm,day,neighbors,patch_oxygen):
        p,i,n,_,o,_ = arm
        c,h,z = torch.stack([project(x,PATCHES).flatten() for x in
                            [p+i,1-p-i-n,cue(o.float())]]).cpu().numpy()
        x = previous.reshape((PATCHES,)*3)
        v = np.pad(x.astype(float),1)
        plus = (v[2:,1:-1,1:-1]+v[:-2,1:-1,1:-1]+v[1:-1,2:,1:-1]+v[1:-1,:-2,1:-1]+
                v[1:-1,1:-1,2:]+v[1:-1,1:-1,:-2]).ravel()/self.degree
        hazard = .035+.1*np.where(previous,h,c)
        if patch_oxygen:
            hazard += .1*np.where(previous,1-z,z)
        if neighbors:
            hazard += .1*np.where(previous,1-plus,plus)
        return previous ^ (self.uniforms[day] < -np.expm1(-hazard))

    def rates(self,day,arm,*,neighbors=True,patch_oxygen=True):
        previous = self.initial if day==0 else self.history[day-1]
        if not self.frozen:
            self.history[day] = self._switch(previous,arm,day,neighbors,patch_oxygen)
        state = self.history[day]
        moved = state[self.permutation]
        pos,raw_pos = self.counts @ state, self.counts @ moved
        if pos.sum() != raw_pos.sum():
            raise ArithmeticError('M3 global imposed means changed')
        wanted = _means(self.sizes,pos,self.contrast)
        raw = _means(self.sizes,raw_pos,self.contrast)
        active = self.sizes>0
        if not self.frozen:
            self.factors[day,active] = (wanted/raw)[active]
        coef = self.factors[day]
        limit = (1+self.contrast)/(1-self.contrast)
        if not np.all((coef >= 1/limit-1e-6)&(coef <= limit+1e-6)):
            raise ArithmeticError('Matched coefficient factor outside bounds')
        # Audit actual rounded coefficient levels using independent integer
        # counts of each state in each stratum, including sparse strata.
        levels = np.array([[.1*(1-self.contrast),.1*(1+self.contrast)],
                           [.1*(1+self.contrast),.1*(1-self.contrast)]],dtype='f4')
        corrected = levels[None]*coef.astype('f4')[:,None,:]
        count = np.stack([self.sizes-raw_pos,raw_pos],1)
        means = (count[:,:,None]*corrected).sum(1)/np.maximum(self.sizes[:,None],1)
        errors = abs(means[active]-wanted[active])
        if not np.all(errors<=1e-8+1e-6*abs(wanted[active])):
            raise ArithmeticError('Regional rate mismatch')
        reversals = ((corrected[:,:,0]-corrected[:,:,1])*(levels[:,0]-levels[:,1]) < 0)
        extrema = ((corrected<levels.min()-1e-7)|(corrected>levels.max()+1e-7))
        def maps(states,n):
            x = torch.as_tensor(levels[states.astype(np.int8)],device=self.device)
            return project(x.T.reshape(2,PATCHES,PATCHES,PATCHES),n)
        local,shuffled = maps(state,self.target),maps(moved,self.target)
        # Reconstruct the frozen source coefficients before projection so that
        # mixed stratum cells receive the original volume-weighted coefficients.
        source = shuffled if self.groups.shape[-1]==self.target else maps(moved,self.groups.shape[-1])
        table = torch.as_tensor(coef,device=self.device,dtype=torch.float32)
        regional = project(source*table[self.ids].movedim(-1,0),self.target)
        rates = torch.stack([torch.full_like(local,.1),local,shuffled,regional])
        disruption = float(self.was_inside @ (state!=moved)/self.was_inside.sum())
        info = dict(max_error=float(errors.max()),global_factors=[1.,1.],disruption=disruption,
                    switch_fraction=float(np.mean(previous!=state)),source_size=int(self.groups.shape[-1]),
                    warning_low_disruption=disruption<.05,warning_extreme_factor=bool(((coef<.5)|(coef>2)).any()),
                    factors=[row.tolist() if ok else None for row,ok in zip(coef,active)],
                    preference_reversals=int((count*reversals).sum()),
                    outside_range_count=int((count[:,:,None]*extrema).sum()),
                    imposed_means=rates.mean((-1,-2,-3),dtype=torch.float64).cpu().tolist())
        return rates,info
