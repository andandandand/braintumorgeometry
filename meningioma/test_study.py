import numpy as np
import pytest

from study import metrics, run


def test_linear_edge_and_physical_units():
    c = np.broadcast_to(np.linspace(1, 0, 11)[:, None, None], (11, 6, 8))
    stats = metrics(c, 0.5)
    assert stats["edge_mm"] == pytest.approx(4.0)
    assert stats["integral_ml"] == pytest.approx(0.5 * c.size * 0.5**3 / 1000)
    assert stats["mask_ml"] == pytest.approx(6 * 6 * 8 * 0.5**3 / 1000)


def test_small_run_produces_paired_trajectories():
    fields, rows = run(h=2, steps=12)
    assert set(fields) == {"advection", "combined", "diffusion"}
    assert len(rows) == 12
    for array in fields.values():
        assert array.shape == (4, 12, 24, 24)
        np.testing.assert_array_equal(array[0], fields["advection"][0])
    assert fields["combined"][-1].sum() == pytest.approx(
        fields["advection"][-1].sum(), rel=1e-4)
