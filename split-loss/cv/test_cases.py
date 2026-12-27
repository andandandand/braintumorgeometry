import numpy as np
import pytest
import torch

from cv.cases import decompose, classify, remove_islands, landmarks, compare_maps


def test_exact_dice_decomposition():
    ref = 100
    def scores(detached, attached, missed):
        return dict(ref_ml=ref, detached_fp_ml=detached, attached_fp_ml=attached,
                    fn_ml=missed, dice=2*(ref-missed)/(2*ref-missed+attached+detached))
    a = scores(5, 6, 9)
    b = scores(2, 4, 17)
    phi = decompose(a, b)
    assert sum(phi.values()) == pytest.approx((a["dice"]-b["dice"])*100)
    assert phi["fn_ml"] > 0 and phi["detached_fp_ml"] < 0 and phi["attached_fp_ml"] < 0
    assert decompose(b, a) == pytest.approx({k: -v for k, v in phi.items()})


def test_cohort_categories():
    assert [classify(*d) for d in [(1, 1), (-1, -1), (-1, 1), (0, 0)]] == [
        "Higher than both", "Lower than both", "Mixed", "Tie"]


def test_island_control_and_views():
    g = np.zeros((40, 40, 40), bool)
    g[10:20, 10:20, 10:20] = True
    p = g.copy()
    p[20, 20, 20] = True
    p[33:36, 33:35, 33:35] = True
    clean = remove_islands(p, g)
    assert clean.sum() == g.sum()+1
    pos = landmarks(g, [g, g, p])
    assert pos["core"] in range(10, 20) and pos["remote"] in range(33, 36)
    assert pos["change"] in range(33, 36)


def test_native_split_grid():
    g = np.zeros((32, 32, 32), bool)
    g[9:18, 12:20, 6:20] = True
    levels, grid = compare_maps(g, [g, np.roll(g, 3, 0)], side=32, device="cpu")
    assert np.max(levels[0]) < 1e-10
    assert np.sum(levels[1]) > 0
    assert grid.shape == (2, 4, 4, 4)
    np.testing.assert_allclose(grid.sum(axis=(1, 2, 3)), levels[:, -1], atol=1e-10)
