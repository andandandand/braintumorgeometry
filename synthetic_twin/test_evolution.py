"""Contracts for the full, time-varying phantom. No external data required."""
import numpy as np
import pytest

from synthetic_twin.phantom import generate


def test_projected_states_have_one_physical_origin(tmp_path):
    audit = generate(tmp_path, evolution=True)
    for h in (2,1,.5):
        with np.load(tmp_path/f'initial-{h:g}.npz') as arrays:
            assert arrays['P'].shape == (round(64/h),)*3
            assert not {'E2','E4','marker'} & set(arrays.files)
            assert np.all(arrays['V']==np.float32(.4))
            assert np.array_equal(arrays['E'],arrays['projectedE'])
            assert np.any((arrays['labels']==2) & (arrays['E']<1))
            assert np.isclose(arrays['coverage'].sum(dtype=float)*h**3/1000, audit['fine_ml'],atol=1e-8,rtol=0)
            mass=(arrays['P'].astype(float)+arrays['I']).sum()*h**3/1000
            assert abs(mass-audit['initial_viable_ml'])<1e-7
            cut=round(38/h)
            assert np.all(arrays['brain'][...,:cut]==np.float32(.4))
            assert np.all(arrays['brain'][...,cut:]==np.float32(.8))
    with np.load(tmp_path/'initial-1.npz') as run, np.load(tmp_path/'full.npz') as old:
        for field in ('P','I','N','V','brain','coverage'):
            np.testing.assert_array_equal(run[field],old[field])
        np.testing.assert_array_equal(run['E'],old['projectedE'])


def test_time_bundle(tmp_path):
    import json
    from synthetic_twin.evolution import pack, read_fields
    data = np.zeros((64,)*3, '<f4')
    initial = tmp_path/'initial.npz'
    np.savez(initial, brain=data, labels=data.astype('u1'))
    rows = []
    for day in [0,1,2]:
        row = dict(day=day, arms={})
        for i,arm in enumerate(('M2','M4')):
            (tmp_path/arm).mkdir(exist_ok=True)
            values = {k:np.full_like(data,day*(i+1)*.01) for k in 'PINEV'}
            values['O'] = np.full_like(data,1-day*.001,dtype='<f8')
            np.savez(tmp_path/arm/f'day{day:03}.npz',**values)
            row['arms'][arm] = dict(viable_ml=day+1,N_ml=2.,E_integral=3.,external_ml=4.)
        rows.append(row)
    (tmp_path/'daily.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    dst=tmp_path/'tiny.gtv'
    pack(initial,tmp_path,dst,[0,2],crop=True)
    metadata, arrays=read_fields(dst,'M4',2)
    assert metadata['metricDays']==[0,1,2] and metadata['days']==[0,2]
    assert arrays['P'].shape==(36,40,44) and arrays['O'].dtype==np.float64
    assert arrays['P'][18,19,22]==np.float32(.04)
    assert np.all(arrays['O']==.998)
    assert metadata['metrics'][0][1]['viable']==2
    with pytest.raises(ValueError):
        read_fields(dst,'M4',1)
    dst.write_bytes(dst.read_bytes()[:-2])
    with pytest.raises(ValueError):
        read_fields(dst,'M4',2)


def test_study_checks_and_signs():
    from synthetic_twin.evolution_audit import compare_levels, measurements
    shape=(4,)*3
    a=np.full(shape,.03125,'f4')
    fields=dict(P=a,I=a,N=2*a,V=3*a,E=4*a,O=a.astype('f8'))
    m=measurements(fields, np.full_like(a,.25), 2.)
    assert m['viable_ml']==.032 and m['external_ml']==.024
    assert m['E_integral']==.064 and m['N_ml']==.032
    with pytest.raises(ValueError):
        measurements(dict(fields,N=a*31),a,2.)
    assert compare_levels(.2,.195)['resolved']
    assert not compare_levels(.003,-.002)['resolved']
    assert not compare_levels(.002,.0008)['resolved']
    assert not compare_levels(.15,.1)['resolved']


def test_reversal_requires_opposite_nonzero_signs():
    from synthetic_twin.evolution_report import direction
    assert direction(.02,-.1)=='positive-to-negative'
    assert direction(-.02,.1)=='negative-to-positive'
    assert direction(.02,0.)=='tie'
    assert direction(.02,.01)=='same sign'


def test_profile_cannot_skip_a_date(tmp_path):
    from synthetic_twin.evolution_report import load
    (tmp_path/'daily.jsonl').write_text('{"day":0}\n{"day":2}\n')
    with pytest.raises(ValueError):
        load(tmp_path)
