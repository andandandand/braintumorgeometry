import numpy as np

from cases import designs, samples
from simulate import initial_field
from spark_fno import score
from spark_replay import width


def test_geometry_split_and_inputs():
    cases = designs()
    assert len(cases) == 28
    assert len({tuple(row[:3]) for row in cases}) == 28
    assert tuple(cases[24]) == (7, 9, 11, 0.22, 0.25)
    np.testing.assert_array_equal(designs(), cases)
    x, y = samples(cases[24], 0.35, h=2)
    assert x.shape == (3, 5, 12, 24, 24)
    assert y.shape == (3, 1, 12, 24, 24)
    np.testing.assert_allclose(x[:, 0], np.stack([initial_field(2)] * 3), atol=1e-7)
    np.testing.assert_allclose(x[:, 4, 0, 0, 0], [1/3, 2/3, 1])
    assert np.all(x[:, 3] == 1)
    assert np.all(np.diff(y.sum(axis=(1, 2, 3, 4))) > 0)


def test_score_reports_field_shape_and_volume_errors_separately():
    c = initial_field()
    exact = score(c, c)
    assert exact["relative_l2"] == exact["volume_error_pct"] == 0
    assert exact["dice"] == 1
    scaled = score(0.75 * c, c)
    np.testing.assert_allclose(scaled["relative_l2"], 0.25)
    np.testing.assert_allclose(scaled["volume_error_pct"], 25)
    assert 0 < scaled["dice"] < 1


def test_edge_width_rejects_repeated_crossings():
    line = np.linspace(1.0, 0, 11)
    np.testing.assert_allclose(width(line[:, None, None], 0.5), 4.0)
    line[5] = 0.0
    assert width(line[:, None, None], 0.5) is None
