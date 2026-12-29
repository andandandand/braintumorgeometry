"""Small coupled regression problem. This is separate from the viewer phantom.

The cube is deliberately only 8 mm across to allow a dense, independently
checked oxygen operator. It does not estimate a day-56 research endpoint.
"""
from copy import deepcopy

import numpy as np
import torch

from . import num_fields as f

SPACING = 2.
ML = SPACING**3/1000


def _initial(device, dtype):
    axis = torch.arange(-3,4,2,device=device,dtype=dtype)
    z,y,x = torch.meshgrid(axis,axis,axis,indexing='ij')
    radius2 = (z-.5)**2+y**2+(x+.5)**2
    c = 0.8*torch.exp(-radius2/8.)
    core = radius2 < 2
    c = torch.where(core, .025, c)
    r = torch.where(core,.50,torch.where(radius2 < 6,.25,.75)).to(dtype)
    n = torch.where(core,.85,torch.where(radius2 < 6,.02,0.)).to(dtype)*(1-c)
    p,i = c*(1-r),c*r
    v = torch.full_like(c,.4)
    e = 0.2*c
    o,_ = f.oxygen(p,i,n,v,SPACING)
    mobility = torch.where(x < 0, x.new_tensor(.05), x.new_tensor(.15))
    groups = 1+(mobility >= .075).long()
    for cut in (.02,.2,.5):
        groups += 2*(c >= cut)
    # A deliberately fractional exterior mask checks the weighted ledger.
    w = ((radius2-6)/5).clamp(0,1)
    return (p,i,n,e,o,v), mobility, groups, w


def _random(seed, purpose, day):
    # A fixed placement/draw and physical lattice for this regression only.
    # Row-major tuples correspond to patch Z,Y,X from the lower cube corner.
    return np.random.default_rng(np.random.SeedSequence([seed, purpose, day]))


def _cue(o):
    return .4**4/(.4**4+o**4)


def _switch(arm, states, uniforms, neighbors=True, oxygen_cue=True):
    p,i,n,_,o,_ = arm
    def avg(a):
        return a.reshape(2,2,2,2,2,2).mean((1,3,5))
    # Every corner of a 2^3 patch lattice has three valid neighbors.
    plus = sum(states.flip(d).to(o.dtype) for d in range(3))/3
    k = .035+.10*torch.where(states,avg(1-p-i-n),avg(p+i))
    if neighbors:
        k = k+.10*torch.where(states,1-plus,plus)
    if oxygen_cue:
        z = avg(_cue(o))
        k = k+.10*torch.where(states,1-z,z)
    return states ^ (uniforms < -torch.expm1(-k))


def _expand(state, dtype):
    return (2*state.to(dtype)-1).repeat_interleave(2,0).repeat_interleave(2,1).repeat_interleave(2,2)


def _advance(arm, coefficients, d, w, dt, *, gamma=.5, leakage=.25):
    p,i,n,e,o,v = arm
    i,outward,inward = f.move(i,1-p-i-n,d,w,SPACING,dt)
    a,b = coefficients[0]*(1+gamma*_cue(o)),coefficients[1]*(1-gamma*_cue(o))
    p,i,forward,back = f.exchange(p,i,a,b,dt)
    new_p = f.birth(p,i,n,.04*1.25*o/(.25+o),dt)
    born = new_p-p
    death = .1/(1+(o/.15)**4)
    p,i,n,died,cleared = f.death(new_p,i,n,death,death,dt)
    v = f.vascular(v,p+i,n,o,dt)
    source = leakage*v*(p+i)*(2-o)
    e = f.implicit(e+dt*source,dt,1.,.25,h=SPACING)
    o,residual = f.oxygen(p,i,n,v,SPACING)
    def total(x):
        return float(x.double().sum())*ML
    fields = (p,i,n,e,o,v)
    if not (torch.isfinite(torch.stack(fields)).all() and torch.stack(fields).amin() >= -1e-6
            and torch.stack((p+i+n,o,v)).amax() <= 1+1e-6):
        raise ArithmeticError('Invalid coupled state')
    increments = dict(division=total(born), clearance=total(cleared),
                      external_birth=total(born*w), external_death=total(died*w),
                      outward=float(outward), inward=float(inward),
                      transfer_PI=total(forward), transfer_IP=total(back))
    return fields, increments, residual


def _budgets(start, end, ledger, w):
    def volume(a):
        return float(a.double().sum())*ML
    def occupied(x):
        return sum(volume(field) for field in x[:3])
    def external(x):
        return volume((x[0].double()+x[1].double())*w)
    change = external(end)-external(start)
    first = ledger['division']-ledger['clearance']
    second = ledger['outward']-ledger['inward']+ledger['external_birth']-ledger['external_death']
    scale = max(ML,occupied(start),ledger['division']+ledger['clearance'])
    exterior_scale = max(ML,external(start),ledger['outward']+ledger['inward']
                         +ledger['external_birth']+ledger['external_death'])
    return dict(total_residual=abs(occupied(end)-occupied(start)-first)/scale,
                exterior_residual=abs(change-second)/exterior_scale, external_change_ml=change,
                cumulative_ml=ledger)


def _trial(device, dtype, *, force_retry=False, replay=None, seed=42, days=2, save=None, resume=None,
           neighbors=True, oxygen_cue=True, gamma=.5, contrast=.5, leakage=.25, identity=False):
    """Advance all four arms from the same fields, committing steps atomically."""
    initial,d,groups,w = _initial(device,dtype)
    arms = [initial]*4
    states = torch.as_tensor(_random(seed,0,0).random((2,2,2)) < .5,device=device)
    permutation = np.arange(8) if identity else _random(seed,1,0).permutation(8)
    index = torch.as_tensor(permutation,device=device)
    ledgers = [{} for _ in arms]
    history,accepted,matching = [],[],[]
    worst = rejected = changed = 0
    switches = 0
    settings = (seed,neighbors,oxygen_cue,gamma,contrast,leakage,identity,str(dtype))
    if resume is not None:
        if settings != resume['settings'] or not np.array_equal(permutation,resume['permutation']):
            raise ValueError('Checkpoint is inconsistent with this run')
        (arms,states,ledgers,history,accepted,matching,worst,rejected,changed,switches) = deepcopy(resume['state'])
    for day in range(len(accepted),days):
        uniforms = torch.as_tensor(_random(seed,2,day).random((2,2,2)),device=device)
        updated = _switch(arms[1],states,uniforms,neighbors,oxygen_cue)
        switches += int((updated != states).sum())
        states = updated
        history.append(states.flatten().tolist())
        local = _expand(states,dtype)
        shuffled = _expand(states.flatten()[index].reshape_as(states),dtype)
        changed += float(((1-w)*(local != shuffled)).double().sum()/(1-w).double().sum())
        target, raw = f.rates(local,contrast),f.rates(shuffled,contrast)
        regional,audit = f.match(target,raw,groups,contrast)
        global_rates,ga = f.match(target,raw,torch.ones_like(groups),contrast)
        if max(abs(x-1) for x in ga['factors'][0]) > 1e-6:
            raise ArithmeticError('Global shuffle changed imposed mean')
        reversal = (regional[0]-regional[1])*(raw[0]-raw[1]) < 0
        audit.update(global_factors=ga['factors'][0], preference_reversals=int(reversal.sum()),
                     factor_warning=any(factor < .5-1e-6 or factor > 2+1e-6
                                        for pair in audit['factors'] if pair for factor in pair),
                     corrected_outside_uncorrected_range=int(((regional < .1*(1-contrast)-1e-7)
                                                         | (regional > .1*(1+contrast)+1e-7)).sum()))
        matching.append(audit)
        coefficients = [f.rates(local,0),target,global_rates,regional]
        # All candidate fields and ledgers remain local until the whole step
        # succeeds. Halving never revisits the daily biological event.
        pending = list(replay[day]) if replay is not None else [.25]*4
        accepted.append([])
        while pending:
            dt = pending.pop(0)
            try:
                trial = [_advance(a,c,d,w,dt,gamma=gamma,leakage=leakage)
                         for a,c in zip(arms,coefficients)]
                if force_retry and day == 1 and not rejected:
                    raise ArithmeticError('Injected failure at a daily boundary')
            except ArithmeticError:
                if dt <= .25/64 or replay is not None:
                    raise
                pending[:0] = [dt/2,dt/2]
                rejected += 1
                continue
            accepted[-1].append(dt)
            for k,(state,delta,residual) in enumerate(trial):
                arms[k] = state
                worst = max(worst,residual)
                for key,value in delta.items():
                    ledgers[k][key] = ledgers[k].get(key,0.)+value
    if save is not None:
        # Restart point after the last daily output, before the next switch.
        save.update(settings=settings,permutation=permutation.copy(),
                    state=deepcopy((arms,states,ledgers,history,accepted,matching,worst,rejected,changed,switches)))
    balances = [_budgets(initial,arm,ledger,w) for arm,ledger in zip(arms,ledgers)]
    tolerance = 1e-8 if dtype == torch.float64 else 1e-5
    worst_mass = max(max(b['total_residual'],b['exterior_residual']) for b in balances)
    return torch.stack([torch.stack(arm) for arm in arms]),dict(
        passed=worst_mass <= tolerance and worst <= 1e-6,
        shape_zyx=[4,4,4], spacing_mm=SPACING, days=days, seed=seed, rejected=rejected,
        accepted_dt=accepted, permutation=permutation.tolist(), patch_history=history,
        fixed_groups_zyx=groups.tolist(), matched=matching, shuffle_disruption=changed/days,
        disruption_warning=changed/days < .05, switch_fraction=switches/(days*8), oxygen_max_residual=worst,
        worst_balance=worst_mass, balance_limit=tolerance, arms=dict(zip(('M1','M2','M3','M4'),balances)))


def integration_checks(device):
    double,reference = _trial(torch.device('cpu'),torch.float64,force_retry=True)
    state,info = _trial(device,torch.float32,force_retry=True)
    checkpoint = {}
    _trial(device,torch.float32,days=1,save=checkpoint)
    repeated,clean = _trial(device,torch.float32,replay=info['accepted_dt'],resume=checkpoint)
    replay_error = float((state-repeated).abs().max())
    ledger_error = max(abs(value-clean['arms'][m]['cumulative_ml'][k])
                       for m,data in info['arms'].items() for k,value in data['cumulative_ml'].items())
    discrepancy = float((state.double().cpu()-double).abs().max())
    retry = dict(rejected=info['rejected'], restart_before_update_day=1, replay_field_max_error=replay_error,
                 ledger_error_ml=ledger_error, max_error_vs_cpu_f64=discrepancy,
                 passed=bool(info['rejected']==1 and clean['passed'] and replay_error <= 2e-6
                             and ledger_error <= 1e-8 and discrepancy <= 1e-5
                             and info['patch_history']==clean['patch_history']==reference['patch_history']))
    baseline,_ = _trial(device,torch.float32,days=1)
    passive,_ = _trial(device,torch.float32,days=1,leakage=0.)
    neutral,_ = _trial(device,torch.float32,days=1,contrast=0.)
    identity,_ = _trial(device,torch.float32,days=1,identity=True)
    no_leak_error = float((baseline-passive)[:,[0,1,2,4,5]].abs().max())
    fluid_change = float((baseline-passive)[:,3].abs().max())
    no_contrast = float((neutral-neutral[0]).abs().max())
    identity_error = float((identity[1:]-identity[1]).abs().max())
    nulls = dict(passed=max(no_leak_error,no_contrast,identity_error) < 2e-6 and fluid_change > 0,
                 zero_contrast_error=no_contrast, identity_error=identity_error,
                 leakage_off_nonfluid_error=no_leak_error, fluid_change=fluid_change)
    def paired_contrast(report):
        return report['arms']['M2']['external_change_ml']-report['arms']['M4']['external_change_ml']
    # Reuse the accepted substeps and random inputs, but regenerate the local
    # history and both matched controls for every mechanism-off condition.
    ablations = dict(passed=True,effects_ml={},switch_fraction={'baseline':info['switch_fraction']})
    for name,setting in [('patch_oxygen_off',{'oxygen_cue':False}),('direct_oxygen_off',{'gamma':0.}),
                         ('neighbors_off',{'neighbors':False})]:
        _,alt = _trial(device,torch.float32,replay=info['accepted_dt'],**setting)
        ablations['passed'] &= alt['passed'] and alt['permutation'] == info['permutation']
        ablations['effects_ml'][name] = paired_contrast(info)-paired_contrast(alt)
        ablations['switch_fraction'][name] = alt['switch_fraction']
    return dict(coupled_cpu_float64=reference,coupled_float32=info,retry=retry,
                null_controls=nulls,isolated_ablations=ablations)
