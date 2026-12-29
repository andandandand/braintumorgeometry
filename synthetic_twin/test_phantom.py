from pathlib import Path
import numpy as np
from synthetic_twin.phantom import generate, weighted_transfer, crop, solve_oxygen

def test_boundaries():
    assert np.isclose(weighted_transfer(.25,.75,.2),.1)
    assert np.isclose(weighted_transfer(.75,.25,.2),-.1)
    assert np.isclose(weighted_transfer(0,1,.2),.2)

def test_oxygen():
    p = np.full((8,8,8), .2)
    result, info = solve_oxygen(p, 0*p, 0*p, 1)
    np.testing.assert_allclose(result,.5,atol=2e-6)
    assert info['relative_residual'] < 1e-6

def test_landmarks_and_projection(tmp_path: Path):
    result=generate(tmp_path)
    assert result['fine_ml']==4.691515625
    assert result['coarse_ml']==4.691625
    assert max(g['relative_mass_error'] for g in result['grids'])<1e-6
    with np.load(tmp_path/'full.npz') as data:
        assert data['O'].dtype == np.float64 and result['oxygen']['relative_residual'] < 1e-6
        assert data['P'].shape==(64,64,64)
        assert np.max(data['P']+data['I']+data['N']) <= 1+1e-6
        labels=crop(data['labels'])
        assert labels.shape==(32,40,48)
        assert [labels[p] for p in [(26,28,2),(14,13,32),(14,13,38),(14,13,43)]]==[0,1,3,2]
        pt=(34,27,49)
        assert [data[f][pt] for f in ('E','E2','E4')]==[1,.75,.875]
        shell=data['labels']==2
        for key,value in [('E',1.),('E2',.75),('E4',.875)]:
            assert np.all(data[key][shell]==value)
            np.testing.assert_array_equal(data[key][~shell],data['E'][~shell])
        assert (data['projectedE'][shell]<1).sum()==1312
        assert np.all(data['labels']<4)
        assert np.count_nonzero(data['marker'])==64
