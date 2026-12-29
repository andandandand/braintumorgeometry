"""Verification for the batched synthetic cube solver."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch

from synthetic_twin import scale
from synthetic_twin import scale_ops as ops
from synthetic_twin import num_fields as small


def test_preconditioned_oxygen_against_dense_reference():
    state = torch.rand((4,5,5,5), generator=torch.Generator().manual_seed(7))*.35
    for h in (.5,1.,2.):
        solver = ops.Grid(5,h,'cpu')
        v = torch.full_like(state,.4)
        result,res = solver.oxygen(state,state*.5,state*.25,v)
        assert result.dtype == torch.float64 and res['residual_max'] <= 1e-6
        for arm,c in enumerate(state):
            ref,_ = small.oxygen(c.double(),c.double()*.5,c.double()*.25,v[arm].double(),h)
            assert float((ref-result[arm]).abs().max()) < 2e-6
        with pytest.raises(ValueError,match='supply'):
            solver.oxygen(state,state,state,v*0)


def test_batch_diffusion_and_transport_do_not_cross_arms():
    x = torch.rand((4,6,6,6), generator=torch.Generator().manual_seed(4))
    x[0] = 0
    grid = ops.Grid(6,1.,'cpu')
    w = x[3]
    d = torch.full_like(w,.15)
    ed = grid.fluid(x, .25)
    reference = torch.stack([small.implicit(v.double(),.25,1.,.25) for v in x])
    assert float((ed-reference).abs().max()) < 2.e-6
    new,a,b = ops.transport(x,1-x,d,w,1.,.25)
    for k in range(4):
        r,aa,bb = small.move(x[k],1-x[k],d,w,1.,.25)
        assert torch.allclose(new[k],r,atol=2e-7)
        assert abs(float(a[k]-aa)) < 1e-8 and abs(float(b[k]-bb)) < 1e-8


def test_replay_projection_keeps_physical_average_and_patch_lattice():
    a = torch.arange(64,dtype=torch.float32).reshape(4,4,4)
    fine = ops.project(a,8)
    assert torch.equal(ops.project(fine,4),a)
    assert torch.equal(fine[::2,::2,::2],a)
    with pytest.raises(ValueError):
        ops.project(a,7)


def inputs(path,h):
    n = round(64/h)
    axis = np.arange(n)*h-32+h/2
    z,y,x = np.ix_(axis,axis,axis)
    r = ((x-6)/8)**2+((y+4)/6)**2+((z-2)/4)**2
    c = (.7*np.exp(-r)).astype('f4')
    np.savez(path,P=.7*c,I=.3*c,N=.1*c,V=c*0+.4,projectedE=.5*c,E=c*0+1,
             coverage=np.clip(2-r,0,1).astype('f4'))


def run(root, source, *extra):
    scale.main(['--input',str(source),'--out',str(root),'--device','cpu','--spacing','2',
                '--dt','.25','--days','2',*map(str,extra)])
    return [json.loads(row) for row in (root/'daily.jsonl').read_text().splitlines()]


def test_daily_outputs_and_prescribed_replay(tmp_path):
    source = tmp_path/'input.npz'
    inputs(source,2)
    root = tmp_path/'run'
    rows = run(root, source)
    assert [r['day'] for r in rows] == [0,1,2]
    with np.load(root/'M2/day000.npz') as data:
        assert data['O'].dtype == np.float64 and data['P'].dtype == np.float32
        assert np.allclose(data['E'], np.load(source)['projectedE'])
    assert rows[-1]['step']['residual_max'] < 1e-6
    assert rows[-1]['match']['max_error'] < 2e-7
    assert all(v['balance_residual'] < 1e-5 for v in rows[-1]['arms'].values())
    assert (root/'M1/day002.npz').exists()
    replayed = run(tmp_path/'replayed', source, '--history',root/'replay.npz','--save-every','0')
    assert replayed[-1]['arms'] == rows[-1]['arms']
    assert not list((tmp_path/'replayed').glob('M*/day*.npz'))
    assert json.loads((root/'report.json').read_text())['passed']
    resumed = run(root,source,'--resume')
    assert resumed[-1]['arms'] == rows[-1]['arms']


def test_bad_scripted_only_input(tmp_path):
    source = tmp_path/'input.npz'
    inputs(source,2)
    with np.load(source) as d:
        data = {k:v for k,v in d.items() if k != 'projectedE'}
    np.savez(source,**data,E2=data['E'])
    with pytest.raises(ValueError,match='projectedE'):
        run(tmp_path/'fail',source)


def test_threshold_units_follow_exact_integer_counts():
    p = torch.full((4,27,27,27),.25)
    z = torch.zeros_like(p)
    m = scale._metrics((p,z,z,z,z,z),z[0],1.,{},None)
    assert m['M2']['count_020'] == 27**3
    assert m['M2']['volume_020_ml'] == m['M2']['count_020']/1000.


def test_four_arm_step_matches_reference():
    from synthetic_twin.num_coupled import _initial, _advance
    initial,d,groups,w = _initial(torch.device('cpu'),torch.float32)
    rates = small.rates((groups%2)*2.-1)
    target,_,_ = _advance(initial,rates,d,w,.25)
    state = tuple(x[None].repeat(4,1,1,1) for x in initial)
    result,_,_ = ops.advance(state,rates[None].repeat(4,1,1,1,1),ops.Grid(4,2.,'cpu'),d,w,.25)
    assert all(float((y[0]-x).abs().max()) < 2e-6 for x,y in zip(target,result))
