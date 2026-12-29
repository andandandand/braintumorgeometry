import numpy as np
import pytest


def test_keep_native_site_or_nearest_lattice_translation():
    from glioma_twin.prepare_anatomy import place
    a = np.zeros((23, 24, 25), dtype="u1")
    a[6:10, 7:12, 4:8] = 2
    a[6, 8, 6] = 3
    a[7, 9, 6] = 1
    mask = np.ones_like(a, bool)
    b, shift = place(a, mask)
    assert np.array_equal(a,b) and shift == [0,0,0]
    mask[:8] = False
    b, shift = place(a, mask)
    assert shift == [4,0,0] and np.array_equal(b[10:14], a[6:10])
    assert np.array_equal(np.bincount(a.ravel()), np.bincount(b.ravel()))
    assert not b[~mask].any()
    density = np.array(a > 0, dtype='f4')
    density[3,9,6] = 1e-8
    b, shift = place(a, mask, density)
    assert shift == [8,0,0]
    np.testing.assert_array_equal(b[14:18], a[6:10])
    with pytest.raises(ValueError, match="intact"):
        place(a, np.zeros_like(mask))


def test_reject_grid_change_and_missing_labels():
    from glioma_twin.prepare_anatomy import place
    a = np.zeros((4,4,4), dtype="u1")
    with pytest.raises(ValueError):
        place(a, np.ones((5,5,5),bool))
    with pytest.raises(ValueError):
        place(a, np.ones_like(a,bool))
