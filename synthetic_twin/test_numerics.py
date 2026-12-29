"""Small independent checks for the Q90 development checkpoint."""
import json
import math

import numpy as np
import pytest
import torch

from synthetic_twin import numerics as n
from synthetic_twin import num_fields as f


def test_exchange_and_directional_integrals():
    p, i, a, b = torch.tensor([0.6, 0.1, 0.2, 0.1], dtype=torch.float64)
    new_p, new_i, out, back = f.exchange(p, i, a, b, 7.)
    equilibrium = 0.7/3
    assert float(new_p) == pytest.approx(equilibrium + (0.6-equilibrium)*math.exp(-2.1))
    assert float(new_i) == pytest.approx(0.7 - new_p)
    assert float(new_p-p) == pytest.approx(back-out)
    assert float(back) > 0
    assert list(map(float, f.exchange(p, i, a*0, b*0, 7.))) == [0.6, 0.1, 0., 0.]


def test_transport_into_full_cell_and_weighted_boundary():
    i = torch.tensor([[[0.25, 0.]]], dtype=torch.float64)
    d, w = 0.1+0*i, torch.tensor([[[0.25, 0.75]]])
    out, outward, inward = f.move(i, 1-i, d, w, 1., 0.5)
    assert float(outward) == pytest.approx(0.5*0.25*0.1*0.5/1000)
    assert float(inward) == 0.
    assert out.sum() == pytest.approx(i.sum())
    blocked, *_ = f.move(i, torch.zeros_like(i), d, w, 1., 0.5)
    assert torch.equal(blocked, i)


def test_oxygen_checks_each_connected_component():
    p = torch.full((1, 1, 4), 0.2, dtype=torch.float64)
    mask = torch.tensor([[[True, True, False, True]]])
    v = torch.full_like(p, 0.4)
    o, residual = f.oxygen(p, p*0, p*0, v, 1., mask)
    assert torch.allclose(o[mask], torch.full_like(o[mask], 0.5), atol=1e-10)
    assert residual <= 1e-6
    v[..., -1] = 0
    with pytest.raises(ValueError, match='supply'):
        f.oxygen(p, p*0, p*0, v, 1., mask)


def test_group_matching_reverses_preference_without_changing_means():
    state = torch.tensor([1] + [-1]*9, dtype=torch.float64)
    imposed = f.rates(state)
    raw = f.rates(-state)
    matched, audit = f.match(imposed, raw, torch.ones_like(state, dtype=torch.long))
    assert matched[0, 1] < matched[1, 1]
    assert matched[0, 1].item() == pytest.approx(0.15*3/7)
    assert torch.allclose(matched.mean(1), imposed.mean(1))
    assert audit['factors'][0] == pytest.approx([3/7, 7/3])
    assert audit['factors'][1] is None
    with pytest.raises(ValueError, match='infeasible'):
        f.match(imposed, 0*raw, torch.ones_like(state, dtype=torch.long))


def test_implicit_mode_on_rectangular_grid():
    mode = torch.cos((torch.arange(9, dtype=torch.float64)+0.5)*math.pi/9)
    field = (1 + mode*0.25).expand(4, 5, 9)
    result = f.implicit(field, 0.25, 1., 0.25)
    lam = 4*math.sin(math.pi/18)**2 + 0.25
    expected = 1/(1+0.25*0.25) + 0.25*mode/(1+0.25*lam)
    assert torch.max(torch.abs(result-expected)) < 1e-10


def test_cli_evidence(tmp_path):
    n.main(['--out', str(tmp_path), '--device', 'cpu'])
    report = json.loads((tmp_path/'numerics.json').read_text())
    assert report['passed'] and report['checks']
    assert all(c['passed'] for c in report['checks'].values())
    assert report['checks']['retry']['rejected'] == 1
    assert report['checks']['oxygen']['unsupported_rejected']
    assert report['checks']['matching']['impossible_rejected']
    with np.load(tmp_path/'computed.npz', allow_pickle=False) as arrays:
        assert arrays['days'].tolist() == [0, 0.125]
        assert arrays['days'].dtype == np.float64
        for key in ('fluid', 'pulse'):
            x = arrays[key]
            assert x.shape == (2, 64, 64, 64) and x.dtype == np.float32
            assert np.isfinite(x).all() and (x >= 0).all()
        assert np.all(arrays['fluid'][0] == 1)
        ratio = (1 + 10.8*0.125/96)**-96
        assert np.allclose(arrays['fluid'][1], ratio, atol=1e-7, rtol=0)
        assert np.allclose(arrays['fluid'][1], math.exp(-1.35), rtol=0.01)
        assert np.std(arrays['pulse'][0]) > np.std(arrays['pulse'][1]) > 0
        assert arrays['pulse'][1].sum(dtype='f8') == pytest.approx(
            arrays['pulse'][0].sum(dtype='f8') * ratio, rel=1e-6)


def test_patch_ablation_disables_both_oxygen_routes():
    from synthetic_twin.num_coupled import _switch
    zeros = torch.zeros((4,4,4))
    # C=0, H=0. Without neighbors or oxygen both hazards equal the intercept.
    # A misplaced replacement z=0 still drives the reverse switch at 0.135/day.
    arm = (zeros, zeros, torch.ones_like(zeros), zeros, torch.ones_like(zeros), zeros)
    states = torch.tensor([True,False]*4).reshape(2,2,2)
    draws = torch.full((2,2,2), 0.075)
    assert torch.equal(_switch(arm, states, draws, False, False), states)
    assert not torch.equal(_switch(arm, states, draws, False, True), states)


def test_one_complete_day_restart_preserves_budgets_and_clocks():
    from synthetic_twin.num_coupled import _trial
    device = torch.device('cpu')
    direct, original = _trial(device, torch.float64)
    checkpoint = {}
    _trial(device, torch.float64, days=1, save=checkpoint)
    resumed, details = _trial(device, torch.float64, resume=checkpoint)
    assert torch.equal(direct, resumed)
    for name in ('arms','patch_history','accepted_dt','matched','switch_fraction'):
        assert details[name] == original[name]


def test_daily_ablation_report_uses_same_permutation(tmp_path):
    from synthetic_twin.num_coupled import integration_checks
    report = integration_checks(torch.device('cpu'))
    ablations = report['isolated_ablations']
    assert ablations['passed']
    assert set(ablations['effects_ml']) == {'patch_oxygen_off','direct_oxygen_off','neighbors_off'}
    assert np.isfinite(list(ablations['effects_ml'].values())).all()
